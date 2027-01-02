"""Classify the changes between two contracts for review.

Every change gets a *direction*:

- ``tightens``: the new contract rejects some data the old one accepted, so
  existing data and producers may start failing (for example a new required
  field, a narrower type, a removed enum value, a smaller ``maxLength``).
- ``loosens``: the new contract accepts some data the old one rejected, so
  consumers written against the old contract may receive data they do not
  expect (for example a nullable field, a new enum value, a larger range).
- ``both``: the change can do either (for example a changed ``pattern``, or a
  change inside ``anyOf`` that is not analysed further).
- ``annotation``: no effect on validity (``description``, ``title``,
  ``examples``, ``format`` and so on).

The compatibility *mode* decides which directions are breaking, using the
schema-registry vocabulary:

- ``backward`` (default): the new contract must accept everything the old one
  accepted; ``tightens`` and ``both`` are breaking.
- ``forward``: the old contract must accept everything the new one accepts;
  ``loosens`` and ``both`` are breaking.
- ``full``: both; every non-annotation change is breaking.

The analysis is structural and conservative: it compares keyword by keyword
and never reports a validity-changing edit as an annotation.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .contract import load_contract
from .schema import _SCHEMA_KEYWORDS, JSON_TYPES, SchemaError, resolve_ref

MODES = ("backward", "forward", "full")
_BREAKING = {
    "backward": {"tightens", "both"},
    "forward": {"loosens", "both"},
    "full": {"tightens", "loosens", "both"},
}
_ANNOTATIONS = {
    "$schema",
    "$id",
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "format",
    "contentMediaType",
    "contentEncoding",
}
_DEFINITIONS = {"$defs", "definitions"}
# Their values are data, in which a "$ref" key is not a reference.
_LITERALS = {"const", "enum"} | _ANNOTATIONS
_SCHEMA_MAPS = {"properties", "patternProperties", "dependentSchemas"} | _DEFINITIONS
_LOWER = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties", "minContains")
_UPPER = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties", "maxContains")
_STRUCTURAL = {
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "pattern",
    "uniqueItems",
    "multipleOf",
    "$ref",
    "$defs",
    "definitions",
    *_LOWER,
    *_UPPER,
}
# Keywords whose meaning depends on their neighbours in the same schema object.
_INTERACTING = {
    "properties",
    "patternProperties",
    "additionalProperties",
    "prefixItems",
    "items",
    "additionalItems",
    "contains",
    "minContains",
    "maxContains",
    "if",
    "then",
    "else",
}
_MAX_DEPTH = 64
_MAX_REF_VISITS = 16
"""One pair of ``$ref`` nodes is expanded at most this many times, so a change in
a definition is listed at each place that uses it without the work growing
exponentially when definitions refer to each other."""


@dataclass(frozen=True)
class Change:
    path: str
    change: str
    direction: str
    old: Any = None
    new: Any = None

    def to_json(self, mode: str) -> dict[str, Any]:
        return {
            "path": self.path,
            "change": self.change,
            "direction": self.direction,
            "breaking": self.direction in _BREAKING[mode],
            "old": self.old,
            "new": self.new,
        }


def _child(path: str, key: str) -> str:
    return key if path == "$" else f"{path}.{key}"


def _deref(node: Any, root: Any) -> Any:
    """Inline a ``$ref``. Keywords next to it apply as well as the target, so those
    that the target also has (or that depend on their neighbours) go into ``allOf``."""
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 32:
        target = resolve_ref(root, node["$ref"])
        extra = {k: v for k, v in node.items() if k != "$ref"}
        if not isinstance(target, dict):
            if target is False:
                return False
            target = {}
        rules = {k: v for k, v in extra.items() if k not in _ANNOTATIONS | _DEFINITIONS}
        if any(k in target or k in _INTERACTING for k in rules):
            notes = {k: v for k, v in extra.items() if k not in rules}
            node = {**target, **notes, "allOf": [*(target.get("allOf") or []), rules]}
        else:
            node = {**target, **extra}
        seen += 1
    return node


def _without_definitions(s: Any) -> Any:
    return {k: v for k, v in s.items() if k not in _DEFINITIONS} if isinstance(s, dict) else s


def _rules(s: Any) -> Any:
    """``s`` without annotations and definitions, at schema positions only (a
    property that happens to be named ``title`` stays)."""
    if not isinstance(s, dict):
        return s
    out: dict[str, Any] = {}
    for k, v in s.items():
        if k in _ANNOTATIONS or k in _DEFINITIONS:
            continue
        if k in _SCHEMA_MAPS and isinstance(v, dict):
            out[k] = {name: _rules(sub) for name, sub in v.items()}
        elif k in ("allOf", "anyOf", "oneOf", "prefixItems", "items") and isinstance(v, list):
            out[k] = [_rules(sub) for sub in v]
        elif k in (*_SCHEMA_KEYWORDS, "items"):
            out[k] = _rules(v)
        else:
            out[k] = v
    return out


def _refs(node: Any, keyword: str | None = None) -> set[str]:
    """Every reference inside ``node``: a schema, or the value of ``keyword`` in one."""
    found: set[str] = set()
    stack: list[tuple[str | None, Any]] = [(keyword, node)]
    while stack:
        k, v = stack.pop()
        if k in _LITERALS:
            continue
        if isinstance(v, list):
            stack.extend((None, sub) for sub in v)
        elif isinstance(v, dict) and k in _SCHEMA_MAPS:  # its keys are names, not keywords
            stack.extend((None, sub) for sub in v.values())
        elif isinstance(v, dict):
            if isinstance(v.get("$ref"), str):
                found.add(v["$ref"])
            stack.extend(v.items())
    return found


def _types(s: dict[str, Any]) -> set[str] | None:
    t = s.get("type")
    if t is None:
        return None
    return {t} if isinstance(t, str) else set(t)


def _covers(types: set[str] | None, t: str) -> bool:
    if types is None:
        return True
    return t in types or (t == "integer" and "number" in types)


def _enum(s: dict[str, Any]) -> list[Any] | None:
    if "const" in s:
        return [s["const"]]
    e = s.get("enum")
    return list(e) if isinstance(e, list) else None


def _key(v: Any) -> str:
    return json.dumps(v, sort_keys=True)


def _trivial(s: Any) -> bool:
    """True for a schema that accepts anything (``true``, ``{}`` or annotations only)."""
    if s is True:
        return True
    return isinstance(s, dict) and all(k in _ANNOTATIONS for k in s)


def _exempts(keyword: str, o: dict[str, Any], n: dict[str, Any]) -> bool:
    """True when adding or removing ``keyword`` also changes which keys or items a
    neighbour rejects: ``patternProperties`` takes keys out of reach of
    ``additionalProperties``, and ``prefixItems`` does the same for ``items``."""
    fallback = {"patternProperties": "additionalProperties", "prefixItems": "items"}.get(keyword)
    return fallback is not None and not all(_trivial(s.get(fallback, True)) for s in (o, n))


def _matches_pattern(s: dict[str, Any], name: str) -> bool:
    return any(re.search(p, name) for p in s.get("patternProperties") or {})


class _Differ:
    def __init__(self, old_root: Any, new_root: Any) -> None:
        self.old_root = old_root
        self.new_root = new_root
        self.changes: list[Change] = []
        self._ref_same: dict[tuple[str, bool], bool] = {}
        self._ref_visits: Counter[tuple[str, str]] = Counter()
        self._active: set[tuple[str, str]] = set()

    def same(self, o: Any, n: Any, *, keyword: str | None = None, notes: bool = True) -> bool:
        """True when both are written the same and so is every definition they reach.

        ``o`` and ``n`` are schemas, or the values of ``keyword``. ``notes=False``
        ignores annotations (``description`` ...) in those definitions.
        """
        if _key(o) != _key(n):
            return False
        return all(self._same_ref(r, notes) for r in sorted(_refs(o, keyword)))

    def _same_ref(self, ref: str, notes: bool) -> bool:
        if (ref, notes) not in self._ref_same:
            seen, queue, same = {ref}, [ref], True
            while queue and same:
                r = queue.pop()
                try:
                    o, n = resolve_ref(self.old_root, r), resolve_ref(self.new_root, r)
                except SchemaError:  # under a keyword that the contract reader does not check
                    continue
                if not notes:
                    o, n = _rules(o), _rules(n)
                same = _key(o) == _key(n)
                new = _refs(o) - seen
                seen |= new
                queue.extend(new)
            self._ref_same[ref, notes] = same
        return self._ref_same[ref, notes]

    def add(self, path: str, change: str, direction: str, old: Any = None, new: Any = None) -> None:
        self.changes.append(Change(path, change, direction, old, new))

    def node(self, o: Any, n: Any, path: str, depth: int = 0) -> None:
        if self.same(o, n):
            return
        if depth > _MAX_DEPTH:
            self.add(path, "nested too deep (not analysed)", "both")
            return
        if any(isinstance(s, dict) and "$ref" in s for s in (o, n)):
            pair = (_key(_without_definitions(o)), _key(_without_definitions(n)))
            # A recursive definition is already being compared further up this path.
            if pair in self._active or self._ref_visits[pair] >= _MAX_REF_VISITS:
                return
            self._ref_visits[pair] += 1
            self._active.add(pair)
            self._compare(_deref(o, self.old_root), _deref(n, self.new_root), path, depth)
            self._active.discard(pair)
        else:
            self._compare(o, n, path, depth)

    def _compare(self, o: Any, n: Any, path: str, depth: int) -> None:
        if self.same(o, n):
            return
        if isinstance(o, bool) or isinstance(n, bool):
            if _trivial(o) and _trivial(n):
                return
            direction = "loosens" if _trivial(n) else "tightens" if _trivial(o) else "both"
            self.add(path, "schema replaced", direction, o, n)
            return
        if not isinstance(o, dict) or not isinstance(n, dict):
            self.add(path, "schema replaced", "both", o, n)
            return
        self._types(o, n, path)
        self._enum(o, n, path)
        self._bounds(o, n, path)
        self._simple(o, n, path)
        self._object(o, n, path, depth)
        if "items" in o or "items" in n:
            oi, ni = o.get("items", True), n.get("items", True)
            if isinstance(oi, list) or isinstance(ni, list):
                if not self.same(oi, ni, notes=False):
                    self.add(path, "tuple items changed (not analysed)", "both", oi, ni)
            else:
                self.node(oi, ni, f"{path}[]", depth + 1)
        for k in sorted(set(o) | set(n)):
            if k in _STRUCTURAL or k in ("$schema", "$id", "$comment"):
                continue
            ov, nv = o.get(k), n.get(k)
            if self.same(ov, nv, keyword=k, notes=False):
                continue
            if k in _ANNOTATIONS:
                self.add(path, f"{k} changed", "annotation", ov, nv)
            elif k not in o:
                direction = "both" if _exempts(k, o, n) else "tightens"
                self.add(path, f"{k} added (not analysed)", direction, None, nv)
            elif k not in n:
                direction = "both" if _exempts(k, o, n) else "loosens"
                self.add(path, f"{k} removed (not analysed)", direction, ov, None)
            elif _key(ov) == _key(nv):
                self.add(path, f"{k} changed through $ref (not analysed)", "both", ov, nv)
            else:
                self.add(path, f"{k} changed (not analysed)", "both", ov, nv)

    def _types(self, o: dict[str, Any], n: dict[str, Any], path: str) -> None:
        ot, nt = _types(o), _types(n)
        if ot == nt:
            return
        lost = [t for t in JSON_TYPES if (ot is None or t in ot) and not _covers(nt, t)]
        gained = [t for t in JSON_TYPES if (nt is None or t in nt) and not _covers(ot, t)]
        if not lost and not gained:
            return
        direction = "both" if lost and gained else "tightens" if lost else "loosens"
        label = "type changed"
        if gained == ["null"] and not lost:
            label = "became nullable"
        elif lost == ["null"] and not gained:
            label = "no longer nullable"
        self.add(path, label, direction, o.get("type"), n.get("type"))

    def _enum(self, o: dict[str, Any], n: dict[str, Any], path: str) -> None:
        oe, ne = _enum(o), _enum(n)
        if oe is None and ne is None:
            return
        if oe is None:
            self.add(path, "enum added", "tightens", None, ne)
            return
        if ne is None:
            self.add(path, "enum removed", "loosens", oe, None)
            return
        okeys, nkeys = {_key(v) for v in oe}, {_key(v) for v in ne}
        removed = [v for v in oe if _key(v) not in nkeys]
        added = [v for v in ne if _key(v) not in okeys]
        if removed:
            self.add(path, "enum values removed", "tightens", removed, None)
        if added:
            self.add(path, "enum values added", "loosens", None, added)

    def _bounds(self, o: dict[str, Any], n: dict[str, Any], path: str) -> None:
        for kw, lower in [(k, True) for k in _LOWER] + [(k, False) for k in _UPPER]:
            ov, nv = o.get(kw), n.get(kw)
            if kw == "minContains" and "contains" in o and "contains" in n:
                ov, nv = o.get(kw, 1), n.get(kw, 1)  # "contains" alone means at least one
            if ov == nv:
                continue
            if ov is None:
                direction = "tightens"
            elif nv is None:
                direction = "loosens"
            else:
                raised = nv > ov
                direction = "tightens" if raised == lower else "loosens"
            self.add(path, f"{kw} changed", direction, ov, nv)
        ov, nv = o.get("multipleOf"), n.get("multipleOf")
        if ov != nv:
            if ov is None:
                direction = "tightens"
            elif nv is None:
                direction = "loosens"
            elif isinstance(ov, int) and isinstance(nv, int) and nv % ov == 0:
                direction = "tightens"
            elif isinstance(ov, int) and isinstance(nv, int) and ov % nv == 0:
                direction = "loosens"
            else:
                direction = "both"
            self.add(path, "multipleOf changed", direction, ov, nv)

    def _simple(self, o: dict[str, Any], n: dict[str, Any], path: str) -> None:
        op, np_ = o.get("pattern"), n.get("pattern")
        if op != np_:
            direction = "tightens" if op is None else "loosens" if np_ is None else "both"
            self.add(path, "pattern changed", direction, op, np_)
        ou, nu = bool(o.get("uniqueItems")), bool(n.get("uniqueItems"))
        if ou != nu:
            self.add(path, "uniqueItems changed", "tightens" if nu else "loosens", ou, nu)

    def _object(self, o: dict[str, Any], n: dict[str, Any], path: str, depth: int) -> None:
        oreq, nreq = set(o.get("required") or []), set(n.get("required") or [])
        for k in sorted(nreq - oreq):
            self.add(_child(path, k), "became required", "tightens")
        for k in sorted(oreq - nreq):
            self.add(_child(path, k), "no longer required", "loosens")
        oprops: dict[str, Any] = o.get("properties") or {}
        nprops: dict[str, Any] = n.get("properties") or {}
        oextra, nextra = o.get("additionalProperties", True), n.get("additionalProperties", True)
        for k in sorted(set(oprops) | set(nprops)):
            cp = _child(path, k)
            if k in oprops and k in nprops:
                self.node(oprops[k], nprops[k], cp, depth + 1)
            elif k in nprops:
                # Before: the key fell under additionalProperties of the old object.
                self._added_field(oextra, nprops[k], cp, _matches_pattern(o, k))
            else:
                self._removed_field(oprops[k], nextra, cp, _matches_pattern(n, k))
        if not self.same(oextra, nextra):
            if isinstance(oextra, bool) and isinstance(nextra, bool):
                self.add(
                    path,
                    "additionalProperties changed",
                    "tightens" if not nextra else "loosens",
                    oextra,
                    nextra,
                )
            else:
                self.node(oextra, nextra, f"{path}.*", depth + 1)

    # ``patterned``: a patternProperties entry, not additionalProperties, decides the key
    # in the contract that does not declare it.
    def _added_field(self, old_extra: Any, new_schema: Any, path: str, patterned: bool) -> None:
        if patterned and not _trivial(old_extra):
            self.add(path, "field added", "both", None, new_schema)
        elif old_extra is False:
            self.add(path, "field added", "loosens", None, new_schema)
        elif _trivial(old_extra):
            if _trivial(new_schema):
                self.add(path, "field added", "annotation", None, new_schema)
            else:
                self.add(path, "field added", "tightens", None, new_schema)
        else:
            self.add(path, "field added", "both", old_extra, new_schema)

    def _removed_field(self, old_schema: Any, new_extra: Any, path: str, patterned: bool) -> None:
        if patterned and not _trivial(new_extra):
            self.add(path, "field removed", "both", old_schema, None)
        elif new_extra is False:
            self.add(path, "field removed", "tightens", old_schema, None)
        elif _trivial(new_extra):
            direction = "annotation" if _trivial(old_schema) else "loosens"
            self.add(path, "field removed", direction, old_schema, None)
        else:
            self.add(path, "field removed", "both", old_schema, new_extra)


def diff_contracts(old: Any, new: Any) -> list[Change]:
    """Changes from ``old`` to ``new`` (contracts, v1 contracts or bare schemas)."""
    o = load_contract(old)["schema"]
    n = load_contract(new)["schema"]
    d = _Differ(o, n)
    d.node(o, n, "$")
    return d.changes


def summarize(changes: list[Change], mode: str) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    breaking = sum(1 for c in changes if c.direction in _BREAKING[mode])
    return {
        "mode": mode,
        "changes": len(changes),
        "breaking": breaking,
        "non_breaking": len(changes) - breaking,
        "ok": breaking == 0,
    }
