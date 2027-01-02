"""Runs the shell step of ``action.yml`` in real git repositories."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash") or not shutil.which("git"),
    reason="needs bash and git",
)

OLD = {"type": "object", "properties": {"a": {"type": "string"}}}
BREAKING = {**OLD, "required": ["a"]}


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    out = subprocess.run(
        ["git", *identity, *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    """A repository whose second commit makes a breaking change; returns (path, base sha)."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    for schema in (OLD, BREAKING):
        (path / "c.json").write_text(json.dumps(schema), encoding="utf-8")
        _git(path, "add", ".")
        _git(path, "commit", "-q", "-m", "change")
    return path, _git(path, "rev-parse", "HEAD~1")


def _run(tmp_path: Path, repo: Path, contract: str, base_ref: str) -> tuple[int, str, str]:
    """(exit code, output, job summary) of the action's diff step."""
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    script = next(s["run"] for s in action["runs"]["steps"] if s.get("id") == "diff")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "toolkit-contracts"
    cli.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -m toolkit_data_contracts_drift "$@"\n',
        encoding="utf-8",
    )
    cli.chmod(0o755)
    summary = tmp_path / "summary.md"
    summary.touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(ROOT / "src"),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(summary),
        "INPUT_CONTRACT": contract,
        "INPUT_BASE_REF": base_ref,
        "INPUT_OLD": "",
        "INPUT_NEW": "",
        "INPUT_MODE": "backward",
    }
    # The flags GitHub uses for ``shell: bash``.
    cmd = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script]
    r = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout, summary.read_text(encoding="utf-8")


def test_breaking_change_against_the_base_fails(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    code, out, summary = _run(tmp_path, path, "c.json", base)
    assert code == 4
    assert "::error file=c.json" in out and "BREAKING" in summary


def test_absolute_contract_path_is_compared(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    assert _run(tmp_path, path, str(path / "c.json"), base)[0] == 4


@pytest.mark.parametrize("name", ["contrat-é.json", 'a "b".json', "back\\slash.json"])
def test_unusual_file_name_is_compared(tmp_path: Path, repo: tuple[Path, str], name: str):
    path, _ = repo
    for schema in (OLD, BREAKING):
        (path / name).write_text(json.dumps(schema), encoding="utf-8")
        _git(path, "add", ".")
        _git(path, "commit", "-q", "-m", "change")
    assert _run(tmp_path, path, name, _git(path, "rev-parse", "HEAD~1"))[0] == 4


def test_contract_outside_the_repository_is_an_error(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    (tmp_path / "out.json").write_text(json.dumps(OLD), encoding="utf-8")
    assert _run(tmp_path, path, str(tmp_path / "out.json"), base)[0] != 0


def test_shallow_checkout_is_an_error(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    _git(tmp_path, "clone", "-q", "--depth", "1", path.as_uri(), "shallow")
    code, out, _ = _run(tmp_path, tmp_path / "shallow", "c.json", base)
    assert code == 2
    assert "fetch-depth: 0" in out


def test_mistyped_contract_path_is_an_error(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    code, out, _ = _run(tmp_path, path, "contract.json", base)
    assert code == 2
    assert "'contract.json' not found" in out


def test_new_contract_has_nothing_to_compare(tmp_path: Path, repo: tuple[Path, str]):
    path, base = repo
    (path / "new.json").write_text(json.dumps(OLD), encoding="utf-8")
    code, _, summary = _run(tmp_path, path, "new.json", base)
    assert code == 0
    assert "No base version of new.json" in summary
