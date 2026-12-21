"""Regresiones de la CLI: salida, formato de umbrales, ayuda y estado global."""

import logging

import pytest
from click.testing import CliRunner

from pypex.cli import _format_threshold, main
from pypex.metrics.thresholds import get_threshold_config
from pypex.services.config_service import get_config


@pytest.fixture
def project(tmp_path):
    source = tmp_path / "proj"
    source.mkdir()
    (source / "mod.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    return source


def _write_config(tmp_path, text):
    path = tmp_path / ".pypex.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestOutputInheritance:
    def test_explicit_format_without_output_does_not_inherit_output_path(
        self, tmp_path, project, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        config = _write_config(tmp_path, "output_format: html\noutput_path: report.html\n")

        result = CliRunner().invoke(
            main, ["analyze", "--no-cache", "-c", str(config), "-f", "markdown", str(project)]
        )

        assert result.exit_code == 0, result.output
        assert not (tmp_path / "report.html").exists()
        assert "#" in result.output

    def test_without_explicit_format_output_path_is_used(self, tmp_path, project, monkeypatch):
        monkeypatch.chdir(tmp_path)
        config = _write_config(tmp_path, "output_format: json\noutput_path: report.json\n")

        result = CliRunner().invoke(
            main, ["analyze", "--no-cache", "-c", str(config), str(project)]
        )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "report.json").exists()

    def test_explicit_output_always_wins(self, tmp_path, project, monkeypatch):
        monkeypatch.chdir(tmp_path)
        config = _write_config(tmp_path, "output_path: report.html\n")
        target = tmp_path / "chosen.json"

        result = CliRunner().invoke(
            main,
            [
                "analyze",
                "--no-cache",
                "-c",
                str(config),
                "-f",
                "json",
                "-o",
                str(target),
                str(project),
            ],
        )

        assert result.exit_code == 0, result.output
        assert target.exists()
        assert not (tmp_path / "report.html").exists()


class TestThresholdFormatting:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (3 * 0.7, "2.1"),
            (2.0999999999999996, "2.1"),
            (10, "10.0"),
            (111.0, "111.0"),
            (0.333333, "0.33"),
            (None, "N/A"),
            (float("inf"), "inf"),
        ],
    )
    def test_format_threshold(self, value, expected):
        assert _format_threshold(value) == expected

    def test_strict_table_has_no_float_noise(self):
        result = CliRunner().invoke(
            main, ["thresholds", "--thresholds-profile", "strict"], env={"COLUMNS": "200"}
        )

        assert result.exit_code == 0, result.output
        assert "99999" not in result.output
        assert "00000" not in result.output


class TestHelpAndLinks:
    def test_help_lists_all_18_metrics(self):
        result = CliRunner().invoke(main, ["--help"])

        assert "MÉTRICAS DISPONIBLES (18)" in result.output
        assert "Métrica ABC" in result.output
        assert "Profundidad de Herencia" in result.output

    def test_thresholds_link_points_to_existing_anchor(self):
        result = CliRunner().invoke(main, ["thresholds"], env={"COLUMNS": "200"})

        assert "#threshold-profiles" in result.output
        assert "#perfiles" not in result.output


class TestGlobalStateReset:
    def test_profile_does_not_leak_between_invocations(self, project):
        runner = CliRunner()
        first = runner.invoke(main, ["analyze", "--no-cache", "-t", "strict", str(project)])
        assert first.exit_code == 0, first.output

        runner.invoke(main, ["thresholds"])

        assert get_threshold_config().active_profile == "normal"
        assert get_config().get("thresholds_profile") == "normal"

    def test_config_values_do_not_leak_between_invocations(self, tmp_path, project):
        config = _write_config(tmp_path, "max_file_size: 4096\n")
        runner = CliRunner()
        result = runner.invoke(main, ["analyze", "--no-cache", "-c", str(config), str(project)])
        assert result.exit_code == 0, result.output
        assert get_config().get("max_file_size") == 4096

        runner.invoke(main, ["thresholds"])

        assert get_config().get("max_file_size") != 4096

    def test_log_file_handler_is_closed_on_next_invocation(self, tmp_path, project):
        log_file = tmp_path / "run.log"
        runner = CliRunner()
        result = runner.invoke(
            main, ["--log-file", str(log_file), "analyze", "--no-cache", str(project)]
        )
        assert result.exit_code == 0, result.output

        runner.invoke(main, ["thresholds"])

        handlers = logging.getLogger("pypex").handlers
        assert not any(
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == str(log_file.resolve())
            for handler in handlers
        )


class TestThresholdsTableAndBrokenPyproject:
    def test_thresholds_table_does_not_truncate_halstead_numbers(self):
        for profile, expected_medium in (("strict", "1400.0"), ("normal", "2000.0")):
            result = CliRunner(env={"COLUMNS": "160"}).invoke(main, ["thresholds", "-t", profile])
            assert result.exit_code == 0, result.output
            assert expected_medium in result.output
            assert "1400…" not in result.output
            assert "2000…" not in result.output

    def test_broken_pypex_pyproject_fails_instead_of_dropping_gates(self, tmp_path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        (tmp_path / "pyproject.toml").write_bytes(b"[tool.pypex]\nmin_score = 99\n# \xff\xfe\n")

        result = CliRunner().invoke(main, ["analyze", "--no-cache", str(tmp_path)])
        assert result.exit_code != 0
        assert "pyproject.toml" in result.output

    def test_output_pointing_to_existing_directory_fails_fast(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        out_dir = tmp_path / "out_dir"
        out_dir.mkdir()

        result = CliRunner().invoke(
            main, ["analyze", "-f", "json", "-o", str(out_dir), "--no-cache", str(proj)]
        )
        assert result.exit_code != 0
        assert "directorio" in result.output

    def test_log_file_pointing_to_existing_directory_fails_cleanly(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        log_dir = tmp_path / "log_dir"
        log_dir.mkdir()

        result = CliRunner().invoke(
            main, ["--log-file", str(log_dir), "analyze", "--no-cache", str(proj)]
        )
        assert result.exit_code != 0
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "directorio" in result.output

    @pytest.mark.parametrize("bad_score", ["nan", "NaN", "inf", "-inf"])
    def test_min_score_rejects_non_finite_values(self, tmp_path, bad_score):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")

        result = CliRunner().invoke(
            main, ["analyze", "--min-score", bad_score, "--no-cache", str(proj)]
        )
        assert result.exit_code != 0

    def test_fail_on_qualifies_method_name_with_enclosing_class(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        branches = "\n".join(f"        if x == {i}: return {i}" for i in range(25))
        (proj / "mod.py").write_text(
            f"class Big:\n    def m(self, x):\n{branches}\n        return 0\n"
        )

        result = CliRunner().invoke(
            main, ["analyze", "--fail-on", "high", "--no-cache", "--no-config", str(proj)]
        )
        assert result.exit_code == 1
        assert "Big.m (" in result.output

    def test_log_file_same_as_output_file_fails_cleanly(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        shared = tmp_path / "report.json"

        result = CliRunner().invoke(
            main,
            [
                "--log-file",
                str(shared),
                "analyze",
                "-f",
                "json",
                "-o",
                str(shared),
                "--no-cache",
                str(proj),
            ],
        )
        assert result.exit_code != 0
        assert "coincidir" in result.output

    def test_min_score_failure_does_not_round_up_to_threshold(self, tmp_path, monkeypatch):
        from pypex.cli import _min_score_failure
        from pypex.core.results import ProjectAnalysisResult

        monkeypatch.setattr("pypex.cli._quality_score", lambda _r: 79.96)
        msg = _min_score_failure(ProjectAnalysisResult("p", tmp_path, "2026-01-01T00:00:00"), 80.0)
        assert msg is not None
        assert "(79.96)" in msg
        assert "(80.0)" not in msg
