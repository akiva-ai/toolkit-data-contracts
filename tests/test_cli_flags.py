"""Tests for the --version and --format CLI flags."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolkit_data_contracts_drift import __version__
from toolkit_data_contracts_drift.cli import main


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestVersionFlag:
    """Test --version CLI flag."""

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        """--version prints version string and exits."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--version"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert __version__ in captured.out

    def test_version_contains_semver(self) -> None:
        """Version string looks like semver."""
        parts = __version__.split(".")
        assert len(parts) == 3
        for p in parts:
            assert p.isdigit()


class TestFormatFlag:
    """Test --format flag on check command."""

    @pytest.fixture()
    def setup_files(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        """Create input JSONL, contract, and baseline files."""
        data_path = tmp_path / "data.jsonl"
        _write_jsonl(
            data_path,
            [
                {"name": "Alice", "score": 90},
                {"name": "Bob", "score": 85},
            ],
        )
        contract_path = tmp_path / "contract.json"
        assert main(["infer", "--input", str(data_path), "--out", str(contract_path)]) == 0

        profile_path = tmp_path / "baseline.json"
        assert (
            main(
                [
                    "profile",
                    "--input",
                    str(data_path),
                    "--contract",
                    str(contract_path),
                    "--out",
                    str(profile_path),
                ]
            )
            == 0
        )
        return data_path, contract_path, profile_path

    def test_format_json_default(
        self,
        tmp_path: Path,
        setup_files: tuple[Path, Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Default format is JSON."""
        data_path, contract_path, profile_path = setup_files
        code = main(
            [
                "check",
                "--input",
                str(data_path),
                "--contract",
                str(contract_path),
                "--baseline",
                str(profile_path),
                "--max-missing",
                "0.5",
                "--max-mean-shift-sigma",
                "10.0",
            ]
        )
        assert code == 0
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed["predicate"]["verdict"] == "pass"
        assert parsed["predicate"]["summary"]["ok"] is True

    def test_format_json_explicit(
        self,
        tmp_path: Path,
        setup_files: tuple[Path, Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """--format json produces valid JSON output."""
        data_path, contract_path, profile_path = setup_files
        code = main(
            [
                "check",
                "--input",
                str(data_path),
                "--contract",
                str(contract_path),
                "--baseline",
                str(profile_path),
                "--max-missing",
                "0.5",
                "--max-mean-shift-sigma",
                "10.0",
                "--format",
                "json",
            ]
        )
        assert code == 0
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed["predicate"]["verdict"] == "pass"
        assert parsed["predicate"]["summary"]["ok"] is True

    def test_format_table(
        self,
        tmp_path: Path,
        setup_files: tuple[Path, Path, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """--format table produces human-readable table."""
        data_path, contract_path, profile_path = setup_files
        code = main(
            [
                "check",
                "--input",
                str(data_path),
                "--contract",
                str(contract_path),
                "--baseline",
                str(profile_path),
                "--max-missing",
                "0.5",
                "--max-mean-shift-sigma",
                "10.0",
                "--format",
                "table",
            ]
        )
        assert code == 0
        captured = capsys.readouterr()
        assert "Status: PASS" in captured.out
        assert "Validation: OK" in captured.out
        assert "Drift: OK" in captured.out

    def test_format_table_with_failures(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--format table shows issues when check fails."""
        data_path = tmp_path / "data.jsonl"
        _write_jsonl(data_path, [{"name": "Alice", "score": 90}])
        contract_path = tmp_path / "contract.json"
        assert main(["infer", "--input", str(data_path), "--out", str(contract_path)]) == 0

        bad_path = tmp_path / "bad.jsonl"
        _write_jsonl(bad_path, [{"name": 123, "score": 90}])

        code = main(
            [
                "check",
                "--input",
                str(bad_path),
                "--contract",
                str(contract_path),
                "--format",
                "table",
            ]
        )
        assert code == 4
        captured = capsys.readouterr()
        assert "Status: FAIL" in captured.out
        assert "Validation Issues:" in captured.out
        assert "type_mismatch" in captured.out

    def test_format_table_to_file(
        self, tmp_path: Path, setup_files: tuple[Path, Path, Path]
    ) -> None:
        """--format table writes table to file with --out."""
        data_path, contract_path, profile_path = setup_files
        out_path = tmp_path / "report.txt"
        code = main(
            [
                "check",
                "--input",
                str(data_path),
                "--contract",
                str(contract_path),
                "--baseline",
                str(profile_path),
                "--max-missing",
                "0.5",
                "--max-mean-shift-sigma",
                "10.0",
                "--format",
                "table",
                "--out",
                str(out_path),
            ]
        )
        assert code == 0
        content = out_path.read_text(encoding="utf-8")
        assert "Status: PASS" in content


class TestMinRecords:
    def _check(self, tmp_path: Path, lines: int, *extra: str) -> tuple[int, dict]:
        contract, data = tmp_path / "c.json", tmp_path / "d.jsonl"
        contract.write_text('{"type": "object"}', encoding="utf-8")
        data.write_text('{"a": 1}\n' * lines, encoding="utf-8")
        out = tmp_path / "report.json"
        args = ["check", "--input", str(data), "--contract", str(contract), "--out", str(out)]
        code = main([*args, *extra])
        return code, json.loads(out.read_text(encoding="utf-8"))["predicate"]

    def test_empty_input_passes_with_a_warning(self, tmp_path: Path, caplog):
        assert self._check(tmp_path, 0)[0] == 0
        assert "no records" in caplog.text

    def test_fewer_records_than_required_fail(self, tmp_path: Path):
        assert self._check(tmp_path, 2, "--min-records", "2")[0] == 0
        code, pred = self._check(tmp_path, 1, "--min-records", "2")
        assert code == 4
        assert [i["kind"] for i in pred["details"]["validation_issues"]] == ["too_few_records"]
        assert pred["summary"]["invalid_records"] == pred["summary"]["invalid_occurrences"] == 0


def test_mean_change_of_a_constant_baseline_is_listed(tmp_path: Path, caplog):
    files = {n: tmp_path / n for n in ("base.jsonl", "new.jsonl", "c.json", "p.json", "r.json")}
    files["base.jsonl"].write_text('{"temperature": 0.7}\n' * 5, encoding="utf-8")
    files["c.json"].write_text(
        '{"type": "object", "properties": {"temperature": {"type": "number"}}}', encoding="utf-8"
    )
    base, new, contract, profile, report = (str(p) for p in files.values())
    args = ["--contract", contract]
    assert main(["profile", "--input", base, *args, "--out", profile]) == 0
    for value, listed in (("0.7", []), ("1.9", ["temperature"])):
        files["new.jsonl"].write_text(f'{{"temperature": {value}}}\n' * 5, encoding="utf-8")
        check = ["check", "--input", new, *args, "--baseline", profile, "--out", report]
        assert main(check) == 0
        details = json.loads(files["r.json"].read_text(encoding="utf-8"))["predicate"]["details"]
        assert details["unchecked_mean_shifts"] == listed
    assert "every baseline value was the same: temperature" in caplog.text
