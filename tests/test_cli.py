"""Tests for CLI commands."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from sim2ml.cli import main


@pytest.fixture
def runner():
    return CliRunner()


class TestConvert:
    def test_convert_single_file(self, runner, simulation_dir, tmp_path):
        files = sorted(simulation_dir.glob("*.vtu"))
        output = tmp_path / "output"

        result = runner.invoke(
            main,
            ["convert", str(files[0]), "-o", str(output), "-r", "8"],
        )
        assert result.exit_code == 0, result.output
        assert (output / f"{files[0].stem}.pt").exists()

    def test_convert_directory(self, runner, simulation_dir, tmp_path):
        output = tmp_path / "output"

        result = runner.invoke(
            main,
            ["convert", str(simulation_dir), "-o", str(output), "-r", "8"],
        )
        assert result.exit_code == 0, result.output
        pt_files = list(output.glob("*.pt"))
        assert len(pt_files) == 10

    def test_convert_with_fields(self, runner, simulation_dir, tmp_path):
        files = sorted(simulation_dir.glob("*.vtu"))
        output = tmp_path / "output"

        result = runner.invoke(
            main,
            [
                "convert",
                str(files[0]),
                "-o",
                str(output),
                "-r",
                "8",
                "-f",
                "pressure",
            ],
        )
        assert result.exit_code == 0, result.output

    def test_convert_pointcloud(self, runner, simulation_dir, tmp_path):
        files = sorted(simulation_dir.glob("*.vtu"))
        output = tmp_path / "output"

        result = runner.invoke(
            main,
            [
                "convert",
                str(files[0]),
                "--target",
                "pointcloud",
                "-o",
                str(output),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (output / f"{files[0].stem}.pt").exists()


class TestValidate:
    def test_validate_single_file(self, runner, simulation_dir):
        files = sorted(simulation_dir.glob("*.vtu"))
        result = runner.invoke(main, ["validate", str(files[0])])
        assert result.exit_code == 0, result.output
        assert "PASS" in result.output or "FAIL" in result.output

    def test_validate_directory(self, runner, simulation_dir):
        result = runner.invoke(main, ["validate", str(simulation_dir)])
        assert result.exit_code == 0, result.output

    def test_validate_json_report(self, runner, simulation_dir, tmp_path):
        report_path = tmp_path / "report.json"
        result = runner.invoke(
            main,
            ["validate", str(simulation_dir), "-r", str(report_path)],
        )
        assert result.exit_code == 0, result.output
        assert report_path.exists()
        data = json.loads(report_path.read_text())
        assert isinstance(data, list)


class TestProfile:
    def test_profile_directory(self, runner, simulation_dir):
        result = runner.invoke(main, ["profile", str(simulation_dir)])
        assert result.exit_code == 0, result.output
        assert "pressure" in result.output

    def test_profile_json_output(self, runner, simulation_dir, tmp_path):
        output = tmp_path / "stats.json"
        result = runner.invoke(
            main, ["profile", str(simulation_dir), "-o", str(output)]
        )
        assert result.exit_code == 0, result.output
        assert output.exists()
        data = json.loads(output.read_text())
        assert "pressure" in data
        assert "min" in data["pressure"]

    def test_profile_with_fields(self, runner, simulation_dir):
        result = runner.invoke(
            main, ["profile", str(simulation_dir), "-f", "pressure"]
        )
        assert result.exit_code == 0, result.output
        assert "pressure" in result.output
