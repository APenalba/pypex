"""Regresiones de la carga de configuración y del servicio de logging."""

import logging
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from pypex.metrics.thresholds import get_threshold_config
from pypex.services import logging_service
from pypex.services.config_service import (
    DEFAULT_IGNORE_PATTERNS,
    ConfigError,
    get_config,
    has_pypex_table,
    load_config_data,
    resolve_config_paths,
    unknown_config_keys,
    validate_config,
)
from pypex.services.logging_service import (
    RichPresentationService,
    configure_logging,
    escape_markup,
    get_logger,
    reset_logging,
)


class TestHasPypexTable:
    def test_non_utf8_unrelated_pyproject_is_skipped(self, tmp_path, caplog):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_bytes(b"[project]\nname = '\xff\xfe'\n")

        with caplog.at_level(logging.WARNING, logger="pypex.services.config_service"):
            assert has_pypex_table(pyproject) is False
        assert "Omitiendo" in caplog.text

    def test_non_utf8_pypex_pyproject_is_flagged_instead_of_silently_dropped(
        self, tmp_path, caplog
    ):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_bytes(b"[tool.pypex]\nmin_score = 99\n# \xff\xfe\n")

        with caplog.at_level(logging.WARNING, logger="pypex.services.config_service"):
            assert has_pypex_table(pyproject) is True
        assert "[tool.pypex]" in caplog.text

    @pytest.mark.parametrize(
        "content",
        [
            b"[ tool.pypex ]\nmin_score = 99\nfoo = = 1\n",
            b'[tool."pypex"]\nmin_score = 99\n= bad\n',
            b'["tool".pypex]\nmin_score = 99\n= bad\n',
            b"tool.pypex.min_score = 99\n= bad\n",
            b"tool = { pypex = { min_score = 99 }\n",
            b"[tool]\npypex.min_score = 99\n= bad\n",
            b"[tool.pypex.thresholds]\n= bad\n",
        ],
    )
    def test_broken_pyproject_toml_spellings_of_tool_pypex_are_flagged(self, tmp_path, content):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_bytes(content)
        assert has_pypex_table(pyproject) is True

    @pytest.mark.parametrize(
        "content",
        [
            b'[project]\nname = "pypex"\n= bad\n',
            b'[tool.ruff]\nexclude = ["pypex"\n',
            b"[tool.pypex-other]\n= bad\n",
            b"# [tool.pypex]\n[project\n",
        ],
    )
    def test_broken_unrelated_pyproject_mentioning_pypex_is_skipped(self, tmp_path, content):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_bytes(content)
        assert has_pypex_table(pyproject) is False


class TestStrictValidation:
    @pytest.mark.parametrize("value", ["false", "true", 0, 1, "no"])
    def test_non_bool_values_are_rejected_for_bool_keys(self, value):
        with pytest.raises(ConfigError, match="'strict_parse' debe ser un booleano"):
            validate_config({"strict_parse": value}, "cfg.yaml")

    @pytest.mark.parametrize("value", [True, False])
    def test_real_bools_are_accepted(self, value):
        validate_config({"strict_parse": value, "verbose": value}, "cfg.yaml")

    @pytest.mark.parametrize(
        ("levels", "message"),
        [
            ({"low": 1, "high": 5}, "'low', 'medium' y 'high'"),
            ({"low": 1, "medium": "x", "high": 5}, "numérico"),
            ({"low": 1, "medium": True, "high": 5}, "numérico"),
            ({"low": 1, "medium": float("nan"), "high": 5}, "finito"),
            ({"low": 10, "medium": 5, "high": 20}, "low <= medium <= high"),
            ("alto", "diccionario"),
        ],
    )
    def test_invalid_thresholds_are_rejected(self, levels, message):
        with pytest.raises(ConfigError, match=message):
            validate_config({"thresholds": {"cyclomatic_complexity": levels}}, "cfg.yaml")

    def test_load_from_file_validates_like_the_cli(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("strict_parse: 'false'\n", encoding="utf-8")

        with pytest.raises(ConfigError, match="booleano"):
            get_config().load_from_file(path)

    def test_load_from_file_rejects_non_mapping(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")

        with pytest.raises(ConfigError, match="diccionario de opciones"):
            get_config().load_from_file(path)


class TestUnknownKeys:
    def test_typo_is_reported_with_suggestion(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pypex.services.config_service"):
            unknown = unknown_config_keys({"threshold_profile": "strict", "jobs": 2}, "c.yaml")

        assert unknown == ["threshold_profile"]
        assert "¿Quisiste decir 'thresholds_profile'?" in caplog.text

    def test_typo_in_thresholds_metric_name_is_reported_with_suggestion(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pypex.services.config_service"):
            unknown = unknown_config_keys(
                {"thresholds": {"cyclomatic_complexty": {"low": 1, "medium": 2, "high": 3}}},
                "pyproject.toml",
            )

        assert unknown == ["thresholds.cyclomatic_complexty"]
        assert "¿Quisiste decir 'cyclomatic_complexity'?" in caplog.text

    def test_known_keys_do_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pypex.services.config_service"):
            unknown = unknown_config_keys({"jobs": 2, "verbose": True}, "c.yaml")

        assert unknown == []
        assert caplog.text == ""


class TestPathResolution:
    def test_relative_paths_resolve_from_the_config_directory(self, tmp_path):
        config_path = tmp_path / "conf" / ".pypex.yaml"
        resolved = resolve_config_paths(
            {"cache_dir": ".cache", "output_path": "out/report.html", "log_file": "a.log"},
            config_path,
        )

        assert resolved["cache_dir"] == str(tmp_path / "conf" / ".cache")
        assert resolved["output_path"] == str(tmp_path / "conf" / "out" / "report.html")
        assert resolved["log_file"] == str(tmp_path / "conf" / "a.log")

    def test_absolute_and_home_paths(self, tmp_path):
        resolved = resolve_config_paths(
            {"cache_dir": str(tmp_path / "abs"), "log_file": "~/x.log"}, tmp_path / "c.yaml"
        )

        assert resolved["cache_dir"] == str(tmp_path / "abs")
        assert resolved["log_file"] == str(Path("~/x.log").expanduser())

    def test_load_from_file_and_cli_produce_the_same_paths(self, tmp_path, monkeypatch):
        from pypex.cli import _load_analysis_config

        config_dir = tmp_path / "conf"
        config_dir.mkdir()
        path = config_dir / ".pypex.yaml"
        path.write_text("cache_dir: .cache\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        get_config().load_from_file(path)
        cli_config = _load_analysis_config(str(path))

        assert get_config().get("cache_dir") == str(config_dir / ".cache")
        assert cli_config["cache_dir"] == get_config().get("cache_dir")
        assert load_config_data(path)["cache_dir"] == str(config_dir / ".cache")


class TestProfileSync:
    def test_config_set_activates_threshold_profile(self):
        get_config().set("thresholds_profile", "strict")

        assert get_threshold_config().active_profile == "strict"

    def test_update_from_dict_activates_threshold_profile(self):
        get_config().update_from_dict({"thresholds_profile": "permissive"})

        assert get_threshold_config().active_profile == "permissive"

    def test_threshold_profile_is_written_back_to_config(self):
        get_threshold_config().set_active_profile("strict")

        assert get_config().get("thresholds_profile") == "strict"

    def test_invalid_profile_in_config_does_not_break_thresholds(self):
        get_config().set("thresholds_profile", "extreme")

        assert get_threshold_config().active_profile == "normal"

    def test_reset_restores_defaults_and_normal_profile(self):
        config = get_config()
        config.set("thresholds_profile", "strict")
        config.set("jobs", 8)

        config.reset()

        assert config.get("thresholds_profile") == "normal"
        assert config.get("jobs") != 8
        assert get_threshold_config().active_profile == "normal"

    def test_default_ignore_patterns_are_shared(self):
        from pypex.core.file_processor import FileProcessor

        assert get_config().get("ignore_patterns") == list(DEFAULT_IGNORE_PATTERNS)
        assert FileProcessor().ignore_patterns == list(DEFAULT_IGNORE_PATTERNS)


class TestEscapeMarkup:
    @pytest.mark.parametrize("text", ["out[/foo].html", "[bold]x[/bold]", "a[1]"])
    def test_escape_markup_renders_text_verbatim(self, text):
        buffer = StringIO()
        Console(file=buffer, width=200, color_system=None).print(f"[cyan]{escape_markup(text)}")

        assert buffer.getvalue().strip() == text

    @pytest.mark.parametrize("method", ["print_success", "print_info", "print_warning"])
    def test_presentation_messages_are_not_parsed_as_markup(self, method):
        buffer = StringIO()
        console = Console(file=buffer, width=200, color_system=None)
        service = RichPresentationService(console=console, error_console=console)

        getattr(service, method)("Reporte guardado en out[/foo].html")

        assert "out[/foo].html" in buffer.getvalue()

    def test_print_error_does_not_raise_markup_error(self):
        buffer = StringIO()
        console = Console(file=buffer, width=200, color_system=None)
        service = RichPresentationService(console=console, error_console=console)

        service.print_error("[/bad] closing tag")

        assert "[/bad] closing tag" in buffer.getvalue()


class TestLoggingState:
    def test_import_installs_no_handlers(self):
        code = (
            "import logging, pypex.core.analyzer, pypex.cli;"
            "parent = logging.getLogger('pypex');"
            "print(len(parent.handlers), len(logging.getLogger().handlers), parent.propagate)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )

        assert result.stdout.split() == ["0", "0", "False"]

    def test_reset_logging_closes_file_handlers_and_explicit_files(self, tmp_path):
        configure_logging(log_file=tmp_path / "main.log")
        get_logger("pypex.test.explicit", log_file=tmp_path / "explicit.log")

        reset_logging()

        parent = logging.getLogger("pypex")
        assert parent.handlers == []
        assert logging_service._explicit_log_files == {}
        assert logging_service._active_log_file is None
        explicit = logging.getLogger("pypex.test.explicit")
        assert explicit.handlers == []
        assert explicit.propagate is True

    def test_custom_format_is_honored_in_log_file(self, tmp_path):
        log_file = tmp_path / "fmt.log"
        configure_logging(
            console_level="CRITICAL",
            file_level="INFO",
            log_file=log_file,
            log_format="CUSTOM|%(levelname)s|%(message)s",
        )

        get_logger("pypex.test.format").info("hola")
        for handler in logging.getLogger("pypex").handlers:
            handler.flush()

        assert "CUSTOM|INFO|hola" in log_file.read_text(encoding="utf-8")

    def test_custom_format_is_honored_in_console(self):
        formatter = logging_service._console_formatter(
            {"format": "X %(levelname)s %(message)s", "date_format": "%H"}
        )
        record = logging.LogRecord("pypex.t", logging.WARNING, "f", 1, "msg", None, None)

        assert formatter.format(record) == "X WARNING msg"

    def test_default_format_only_shows_message_in_console(self):
        formatter = logging_service._console_formatter(
            {
                "format": logging_service.DEFAULT_LOG_FORMAT,
                "date_format": logging_service.DEFAULT_DATE_FORMAT,
            }
        )
        record = logging.LogRecord("pypex.t", logging.WARNING, "f", 1, "msg", None, None)

        assert formatter.format(record) == "msg"
