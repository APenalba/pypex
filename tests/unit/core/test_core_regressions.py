"""Regresiones del núcleo: contratos de resultados, archivos, caché y analizador."""

import json
import logging
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pypex.core import _file_analysis
from pypex.core import analyzer as analyzer_module
from pypex.core._cache import AnalysisCache, _read_project_file
from pypex.core._metric_values import extract_metric_scalar
from pypex.core.analyzer import Analyzer
from pypex.core.file_processor import FileProcessor, count_text_lines, glob_to_regex
from pypex.core.results import (
    AnalysisError,
    EntityAnalysisResult,
    ErrorSeverity,
    FileAnalysisResult,
    MetricsResult,
    ProjectAnalysisResult,
)
from pypex.metrics import MaintainabilityIndexMetric, get_registry
from pypex.metrics.thresholds import get_threshold_config
from pypex.parser.ast_parser import ASTParser
from pypex.services import logging_service
from pypex.services.config_service import get_config


def _entity(name, metrics, entity_type="function", children=None):
    return EntityAnalysisResult(
        name=name,
        entity_type=entity_type,
        metrics=MetricsResult(entity_name=name, entity_type=entity_type, metrics=metrics),
        children=children or [],
        source_info={"line_start": 1, "line_end": 2},
    )


def _project(*files, global_errors=None):
    return ProjectAnalysisResult(
        project_name="p",
        root_path="p",
        analysis_timestamp="2026-01-01T00:00:00",
        files={str(f.file_path): f for f in files},
        global_errors=global_errors or [],
    )


def _file(path, entities=(), errors=None):
    return FileAnalysisResult(
        file_path=path,
        module_name=Path(path).stem,
        file_size=10,
        line_count=10,
        entities=list(entities),
        errors=errors or [],
    )


# --- Contratos de valores y resultados ---------------------------------------------------


class TestExtractMetricScalar:
    def test_maintainability_risk_is_the_representative_component(self):
        entity = _entity("f", {"maintainability_index": {"mi": 80.0, "maintainability_risk": 2.0}})

        assert extract_metric_scalar(entity, "maintainability_index") == 2.0

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_scalars_are_none(self, value):
        assert extract_metric_scalar(_entity("f", {"m": value}), "m") is None

    def test_non_finite_components_are_skipped(self):
        entity = _entity("f", {"m": {"a": float("nan"), "b": 3.0}})

        assert extract_metric_scalar(entity, "m") == 3.0


class TestAnalysisErrorStr:
    def test_includes_file_without_line(self):
        error = AnalysisError("boom", ErrorSeverity.ERROR, "parser", file_path="a.py")

        assert str(error) == "[ERROR] parser: boom at a.py"

    def test_includes_file_and_line(self):
        error = AnalysisError("boom", ErrorSeverity.ERROR, "parser", "a.py", 3)

        assert str(error) == "[ERROR] parser: boom at a.py:3"

    def test_without_file(self):
        assert str(AnalysisError("boom", ErrorSeverity.WARNING, "x")) == "[WARNING] x: boom"


class TestProjectResultContracts:
    def test_summary_counts_file_level_critical_errors(self):
        critical = AnalysisError("x", ErrorSeverity.CRITICAL, "file_analyzer", "b.py")
        project = _project(
            _file("a.py"),
            _file("b.py", errors=[critical]),
            global_errors=[AnalysisError("g", ErrorSeverity.CRITICAL, "analyzer")],
        )

        assert project.get_summary_stats()["critical_errors"] == 2

    def test_hot_spots_reduce_composite_metrics_and_recurse(self):
        method = _entity("m", {"halstead": {"volume": 500.0, "difficulty": 3.0}}, "method")
        cls = _entity("C", {}, "class", children=[method])
        low = _entity("f", {"halstead": {"volume": 10.0}})
        nan = _entity("g", {"halstead": float("nan")})
        project = _project(_file("a.py", [cls, low, nan]))

        spots = project.get_hot_spots("halstead", threshold=0)

        assert [spot.name for spot in spots][0] == "m"
        assert "g" not in [spot.name for spot in spots]

    def test_hot_spots_are_sorted_descending(self):
        entities = [_entity(name, {"m": value}) for name, value in [("a", 1), ("b", 9), ("c", 5)]]

        spots = _project(_file("a.py", entities)).get_hot_spots("m", threshold=2)

        assert [spot.name for spot in spots] == ["b", "c"]


class TestModuleName:
    def test_init_takes_package_name(self, tmp_path):
        package = tmp_path / "pkg" / "sub"
        package.mkdir(parents=True)
        (tmp_path / "pkg" / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "mod.py").write_text("")

        assert _file_analysis.module_name(package / "__init__.py") == "pkg.sub"
        assert _file_analysis.module_name(package / "mod.py") == "pkg.sub.mod"

    def test_namespace_module_relative_to_root(self, tmp_path):
        (tmp_path / "ns").mkdir()
        (tmp_path / "ns" / "tools.py").write_text("")

        assert _file_analysis.module_name(tmp_path / "ns" / "tools.py", tmp_path) == "ns.tools"

    def test_analyzed_file_uses_real_module_name(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "__init__.py").write_text("X = 1\n")

        result = Analyzer(ASTParser(), FileProcessor()).analyze_file(tmp_path / "pkg/__init__.py")

        assert result.module_name == "pkg"


# --- Procesamiento de archivos -----------------------------------------------------------


class TestFileReading:
    def test_utf8_bom_is_stripped(self, tmp_path):
        path = tmp_path / "bom.py"
        path.write_bytes(b"\xef\xbb\xbfx = 1\n")

        assert FileProcessor().read_file(path) == "x = 1\n"

    def test_pep263_cookie_is_honored(self, tmp_path):
        path = tmp_path / "latin.py"
        path.write_bytes(b"# -*- coding: latin-1 -*-\ns = '\xe1\xe9'\n")

        assert "s = 'áé'" in FileProcessor().read_file(path)

    def test_invalid_cookie_falls_back_to_utf8(self, tmp_path):
        path = tmp_path / "bad.py"
        path.write_bytes("# coding: nope\ns = 'ñ'\n".encode())

        assert "s = 'ñ'" in FileProcessor().read_file(path)

    def test_crlf_is_normalized(self, tmp_path):
        path = tmp_path / "crlf.py"
        path.write_bytes(b"a = 1\r\nb = 2\r\n")

        assert FileProcessor().read_file(path) == "a = 1\nb = 2\n"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("", 0),
            ("a\n", 1),
            ("a\nb", 2),
            ("a\fb\n", 1),
            ("a\x0bb\x1cc\u2028d\n", 1),
            ("a\r\nb\rc\n", 3),
        ],
    )
    def test_line_count_only_splits_on_python_newlines(self, text, expected):
        assert count_text_lines(text) == expected

    def test_process_file_line_count_ignores_form_feed(self, tmp_path):
        path = tmp_path / "ff.py"
        path.write_text("x = 1\n\f\ny = 2\n", encoding="utf-8")

        assert FileProcessor().process_file(path)["lines"] == 3


class TestFileDiscovery:
    def test_walk_is_sorted(self, tmp_path):
        for relative in ["b/z.py", "b/a.py", "a/m.py", "c.py", "a.py"]:
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

        found = FileProcessor().find_python_files(tmp_path)
        relative = [path.relative_to(tmp_path).as_posix() for path in found]

        # Archivos de cada directorio ordenados, y después sus subdirectorios en orden
        assert relative == ["a.py", "c.py", "a/m.py", "b/a.py", "b/z.py"]

    def test_walk_order_does_not_depend_on_os_walk_order(self, tmp_path):
        for relative in ["b/z.py", "b/a.py", "a/m.py", "c.py", "a.py"]:
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        real_walk = os.walk

        def reversed_walk(top, *args, **kwargs):
            for root, dirs, files in real_walk(top, *args, **kwargs):
                dirs.reverse()
                files.reverse()
                yield root, dirs, files

        expected = FileProcessor().find_python_files(tmp_path)
        with patch("pypex.core.file_processor.os.walk", side_effect=reversed_walk):
            assert FileProcessor().find_python_files(tmp_path) == expected

    @pytest.mark.parametrize(
        ("pattern", "path", "matches"),
        [
            ("[!]a]x.py", "bx.py", True),
            ("[!]a]x.py", "]x.py", False),
            ("[!]a]x.py", "ax.py", False),
            ("[!]]", "a", True),
            ("[!]]", "]", False),
            ("[]]", "]", True),
            ("a/**/**/b", "a/b", True),
            ("a/**/**/b", "a/x/y/b", True),
            ("**/**/x.py", "x.py", True),
            ("**/**/x.py", "d/x.py", True),
        ],
    )
    def test_glob_translation(self, pattern, path, matches):
        import re

        regex = glob_to_regex(pattern)

        assert regex is not None
        assert bool(re.fullmatch(regex, path)) is matches


# --- Caché -------------------------------------------------------------------------------


class TestCacheJson:
    def _file_result(self, value):
        return _file("a.py", [_entity("f", {"m": value, "c": {"x": value, "y": 1.0}})])

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_values_roundtrip_as_strict_json(self, tmp_path, value):
        cache = AnalysisCache(tmp_path)

        assert cache.put_file("k", self._file_result(value))

        entry = next(tmp_path.rglob("*.json"))
        text = entry.read_text(encoding="utf-8")
        for token in ("NaN", "Infinity"):
            assert token not in text
        json.loads(text, parse_constant=lambda name: pytest.fail(f"no estricto: {name}"))
        restored = cache.get_file("k")
        stored = restored.entities[0].metrics.metrics["m"]
        assert repr(stored) == repr(value)

    def test_project_key_does_not_depend_on_file_order(self, tmp_path):
        files = []
        for name in ["a.py", "b.py", "c.py"]:
            path = tmp_path / name
            path.write_text("x = 1\n")
            files.append(path)
        result = ProjectAnalysisResult(
            project_name="p", root_path=tmp_path, analysis_timestamp="2026-01-01T00:00:00"
        )
        cache = AnalysisCache(tmp_path / ".cache")

        forward = cache.open_project("fp", result, files)
        backward = cache.open_project("fp", result, list(reversed(files)))

        assert forward._project_key == backward._project_key

    @pytest.mark.skipif(sys.platform == "win32", reason="enlaces simbólicos")
    def test_symlinked_file_keeps_logical_module_name(self, tmp_path):
        root = tmp_path / "proj"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "__init__.py").write_text("")
        outside = tmp_path / "elsewhere.py"
        outside.write_text("import os\n")
        link = root / "pkg" / "alias.py"
        os.symlink(outside, link)

        project_file = _read_project_file(root.resolve(), link)

        assert "pkg.alias" in project_file.names


class TestStoreProjectMetricsRefusals:
    def _session(self, tmp_path, result):
        return AnalysisCache(tmp_path / ".cache").open_project("fp", result, [])

    def _result(self, *files, global_errors=None):
        result = _project(*files, global_errors=global_errors)
        result.project_metrics = MetricsResult(entity_name="p", entity_type="project", metrics={})
        return result

    def test_reliable_result_is_stored(self, tmp_path):
        result = self._result(_file("a.py"))

        assert self._session(tmp_path, result).store_project_metrics(result) is True

    def test_incomplete_modules_are_not_stored(self, tmp_path):
        result = self._result(_file("a.py"))

        assert (
            self._session(tmp_path, result).store_project_metrics(result, complete=False) is False
        )

    def test_failed_file_is_not_stored(self, tmp_path):
        broken = _file("b.py", errors=[AnalysisError("x", ErrorSeverity.ERROR, "ast_parser")])
        result = self._result(_file("a.py"), broken)

        assert self._session(tmp_path, result).store_project_metrics(result) is False

    def test_global_critical_is_not_stored(self, tmp_path):
        critical = AnalysisError("x", ErrorSeverity.CRITICAL, "analyzer")
        result = self._result(_file("a.py"), global_errors=[critical])

        assert self._session(tmp_path, result).store_project_metrics(result) is False

    def test_project_metrics_error_is_not_stored(self, tmp_path):
        error = AnalysisError("x", ErrorSeverity.ERROR, "project_metrics")
        result = self._result(_file("a.py"), global_errors=[error])

        assert self._session(tmp_path, result).store_project_metrics(result) is False


# --- Analizador --------------------------------------------------------------------------


@pytest.fixture
def package_root(tmp_path):
    """Paquete analizado como raíz (``/repo/mypkg``) con herencia entre archivos."""
    root = tmp_path / "repo" / "mypkg"
    root.mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "base.py").write_text("class Base:\n    pass\n\n\nclass Local(Base):\n    pass\n")
    # DIT de Child = 2 solo si Astroid resuelve ``mypkg.base`` (si no, 1)
    (root / "child.py").write_text(
        "from mypkg.base import Local\n\n\nclass Child(Local):\n    pass\n"
    )
    return root


def _class_metric(file_result, class_name, metric):
    entity = next(e for e in file_result.iter_entities() if e.name == class_name)
    return extract_metric_scalar(entity, metric)


class TestImportRoots:
    def test_package_root_adds_only_parent(self, package_root):
        roots = analyzer_module._import_roots(package_root)

        assert roots == [str(package_root.parent.resolve())]

    def test_plain_root_adds_itself(self, tmp_path):
        assert analyzer_module._import_roots(tmp_path) == [str(tmp_path.resolve())]

    def test_sys_path_is_restored(self, package_root):
        before = list(sys.path)
        with analyzer_module._project_on_sys_path(package_root):
            assert str(package_root.parent.resolve()) in sys.path
        assert sys.path == before

    def test_package_root_resolves_cross_file_inheritance(self, package_root):
        result = Analyzer(ASTParser(), FileProcessor()).analyze_project(
            package_root, {"no_progress_bar": True}
        )

        child = result.files[str(package_root.resolve() / "child.py")]
        assert _class_metric(child, "Child", "inheritance_depth") == 2.0

    def test_parallel_package_with_stdlib_shadowing_modules_does_not_crash(self, tmp_path):
        pkg = tmp_path / "mypkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "typing.py").write_text(
            "import typing as t\nif t.TYPE_CHECKING:\n    X = int\n", encoding="utf-8"
        )
        (pkg / "logging.py").write_text("def log(x):\n    return x\n", encoding="utf-8")
        (pkg / "app.py").write_text(
            "from mypkg.logging import log\ndef run(v):\n    return log(v)\n", encoding="utf-8"
        )

        res = Analyzer(ASTParser(), FileProcessor(), max_workers=2).analyze_project(
            pkg, {"no_progress_bar": True}
        )
        assert res.failed_files == 0
        assert res.successful_files == 4


class TestSingleFileAnalysis:
    def test_single_file_uses_cache(self, tmp_path):
        source = tmp_path / "src"
        source.mkdir()
        target = source / "mod.py"
        target.write_text("def f(x):\n    return x\n")
        cache_dir = tmp_path / ".cache"

        first = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir)
        cold = first.analyze(target, {})
        second = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir)
        with patch.object(_file_analysis, "build_module_entity") as build:
            warm = second.analyze(target, {})

        build.assert_not_called()
        assert second.cache.hits == 1
        assert list(warm.files) == list(cold.files)
        assert warm.root_path == source.resolve()

    def test_single_file_in_package_resolves_imports(self, package_root):
        result = Analyzer(ASTParser(), FileProcessor()).analyze(package_root / "child.py", {})

        file_result = next(iter(result.files.values()))
        assert file_result.module_name == "mypkg.child"
        assert _class_metric(file_result, "Child", "inheritance_depth") == 2

    @pytest.mark.skipif(sys.platform == "win32", reason="enlaces simbólicos")
    def test_symlinked_single_file_keeps_its_name(self, tmp_path):
        target = tmp_path / "real_target.py"
        target.write_text("def f():\n    return 1\n")
        link = tmp_path / "alias.py"
        os.symlink(target, link)

        result = Analyzer(ASTParser(), FileProcessor()).analyze(link, {})

        assert list(result.files) == [str(tmp_path.resolve() / "alias.py")]


class TestAnalyzerConfig:
    def test_metrics_engine_failure_is_reported_as_such(self, tmp_path):
        path = tmp_path / "m.py"
        path.write_text("def f():\n    return 1\n")

        with patch.object(_file_analysis, "apply_module_metrics", side_effect=RuntimeError("x")):
            result = Analyzer(ASTParser(), FileProcessor()).analyze_file(path)

        components = {error.component for error in result.errors}
        assert "metrics_engine" in components
        assert "astroid_parser" not in components

    def test_config_profile_is_honored_without_mutating_active(self, tmp_path):
        path = tmp_path / "m.py"
        path.write_text("def f():\n    return 1\n")
        seen = []
        real = _file_analysis.apply_module_metrics

        def spy(*args, **kwargs):
            seen.append(get_threshold_config().effective_profile)
            return real(*args, **kwargs)

        with patch.object(_file_analysis, "apply_module_metrics", side_effect=spy):
            Analyzer(ASTParser(), FileProcessor()).analyze_file(
                path, {"thresholds_profile": "strict"}
            )

        assert seen == ["strict"]
        assert get_threshold_config().active_profile == "normal"

    def test_explicit_empty_config_is_not_replaced_by_global(self):
        analyzer = Analyzer(ASTParser(), FileProcessor())
        get_config().set("thresholds_profile", "strict")

        assert analyzer._effective_config({}) == {}
        assert analyzer._effective_config(None)["thresholds_profile"] == "strict"


# --- Procesos paralelos ------------------------------------------------------------------


@pytest.fixture
def small_project(tmp_path):
    root = tmp_path / "project"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "a.py").write_text(
        "def f(x):\n"
        "    if x > 1:\n"
        "        for i in range(x):\n"
        "            if i % 2 and i > 3 or i == 7:\n"
        "                x += i\n"
        "    return x\n"
    )
    (root / "pkg" / "b.py").write_text(
        "from pkg.a import f\n\n\nclass B:\n    def run(self, y):\n        return f(y) + 1\n"
    )
    return root


def _metrics_by_entity(result):
    return {
        (path, entity.name): dict(entity.metrics.metrics)
        for path, file_result in result.files.items()
        for entity in file_result.iter_entities()
    }


def _run(root, workers):
    analyzer = Analyzer(ASTParser(), FileProcessor(), max_workers=workers)
    return analyzer.analyze_project(root, {"no_progress_bar": True, **get_config().get_all()})


class TestParallelPropagation:
    def test_strict_profile_and_custom_thresholds_match_sequential(self, small_project):
        get_threshold_config().set_active_profile("strict")
        get_config().set(
            "thresholds.cyclomatic_complexity", {"low": 1.0, "medium": 2.0, "high": 3.0}
        )

        sequential = _run(small_project, 1)
        parallel = _run(small_project, 2)

        assert _metrics_by_entity(parallel) == _metrics_by_entity(sequential)

    def test_opt_in_metric_is_mirrored_in_workers(self, small_project):
        get_registry().register_metric(MaintainabilityIndexMetric())

        sequential = _run(small_project, 1)
        parallel = _run(small_project, 2)

        names = {name for metrics in _metrics_by_entity(parallel).values() for name in metrics}
        assert "maintainability_index" in names
        assert _metrics_by_entity(parallel) == _metrics_by_entity(sequential)

    def test_parallel_setup_carries_profile_and_registry(self, small_project):
        get_threshold_config().set_active_profile("permissive")
        get_registry().register_metric(MaintainabilityIndexMetric())
        analyzer = Analyzer(ASTParser(), FileProcessor(), max_workers=2)

        setup = analyzer._parallel_setup(
            [small_project / "pkg" / "a.py", small_project / "pkg" / "b.py"], {}, small_project
        )

        assert setup is not None
        assert setup.threshold_profile == "permissive"
        assert "maintainability_index" in [m.name for m in setup.registry_metrics]


class TestWorkerInitialization:
    def test_worker_never_opens_the_log_file(self, monkeypatch, tmp_path, small_project):
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(analyzer_module, "_worker_analyzer", None)
        monkeypatch.setattr(analyzer_module.atexit, "register", lambda *args: None)
        # Estado heredado del proceso principal: un --log-file activo
        logging_service._active_log_file = tmp_path / "main.log"
        setup = analyzer_module._WorkerSetup(
            workers=2,
            parser=ASTParser(),
            file_processor=FileProcessor(),
            specific_metrics=None,
            config={"log_file": str(tmp_path / "main.log")},
            project_root=small_project.resolve(),
            threshold_profile="strict",
            registry_metrics=[MaintainabilityIndexMetric()],
        )

        analyzer_module._init_worker(setup)

        handlers = logging.getLogger("pypex").handlers
        assert not any(isinstance(h, logging.FileHandler) for h in handlers)
        assert not (tmp_path / "main.log").exists()
        assert get_threshold_config().active_profile == "strict"
        assert get_registry().get_available_metrics() == ["maintainability_index"]


class TestBlindAuditCoreRegressions:
    """Regresiones de agregación sin doble conteo, caché externa y Ca por módulo."""

    def test_json_metrics_aggregation_does_not_double_count_classes_and_methods(self, tmp_path):
        from pypex.reporters.json_reporter import JSONReporter

        (tmp_path / "core.py").write_text(
            "class Svc:\n"
            "    def a(self, x):\n"
            "        if x:\n"
            "            return 1\n"
            "        return 0\n\n"
            "    def b(self):\n"
            "        return 2\n",
            encoding="utf-8",
        )
        results = Analyzer(ASTParser(), FileProcessor()).analyze(str(tmp_path))
        full_json = JSONReporter()._generate_full_report(results)
        agg = full_json["metrics_aggregation"]

        # Solo 2 métodos (CC 2 y CC 1 -> suma 3), nunca suma adicional de la clase
        assert agg["complexity"]["cyclomatic_complexity"]["project_total"] == 3.0
        # SLOC del módulo (7 líneas efectivas), nunca clase + métodos por separado
        assert agg["size"]["lines_of_code"]["project_total"] == 7.0
        # Parámetros: a(x) -> 1, b() -> 0 -> suma 1 (no duplicada por la clase)
        assert agg["size"]["parameter_count"]["project_total"] == 1.0

    def test_external_dependency_change_invalidates_cache(self, tmp_path, monkeypatch):
        import astroid

        ext = tmp_path / "ext"
        ext.mkdir()
        ext_mod = ext / "extlib_cache_reg.py"
        ext_mod.write_text("class Base:\n    pass\n", encoding="utf-8")

        app = tmp_path / "app"
        app.mkdir()
        (app / "main.py").write_text(
            "import extlib_cache_reg\n\nclass Mine(extlib_cache_reg.Base):\n    pass\n",
            encoding="utf-8",
        )
        cache_dir = tmp_path / "cache"
        monkeypatch.setattr(sys, "path", [str(ext), *sys.path])

        first = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(app))
        dit_first = (
            next(iter(first.files.values())).entities[0].metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit_first == 1.0

        ext_mod.write_text(
            "class A:\n    pass\n\nclass B(A):\n    pass\n\nclass Base(B):\n    pass\n",
            encoding="utf-8",
        )
        astroid.MANAGER.astroid_cache.pop("extlib_cache_reg", None)

        second = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(app))
        dit_second = (
            next(iter(second.files.values()))
            .entities[0]
            .metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit_second == 3.0

    def test_project_analysis_syncs_per_module_ca_cold_and_cached(self, tmp_path):
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "util.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
        (pkg / "a.py").write_text("from pkg.util import helper\n", encoding="utf-8")
        (pkg / "b.py").write_text("import pkg.util\n", encoding="utf-8")
        cache_dir = tmp_path / "cache"

        cold = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(pkg))
        warm = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(pkg))

        for run in (cold, warm):
            util = next(fr for fk, fr in run.files.items() if fk.endswith("util.py"))
            adv = util.module_metrics.metrics["advanced_coupling"]
            assert adv["ca"] == 2.0
            assert adv["instability"] == 0.0
            assert adv["distance_main_sequence"] == 1.0

    def test_transitive_indirect_external_dependency_change_invalidates_cache(
        self, tmp_path, monkeypatch
    ):
        import astroid

        ext = tmp_path / "ext"
        (ext / "extlib_t").mkdir(parents=True)
        (ext / "otherlib_t").mkdir(parents=True)
        other_init = ext / "otherlib_t" / "__init__.py"
        other_init.write_text("class Root:\n    pass\n", encoding="utf-8")
        (ext / "extlib_t" / "__init__.py").write_text(
            "from otherlib_t import Root\n\nclass Base(Root):\n    pass\n", encoding="utf-8"
        )
        app = tmp_path / "app"
        app.mkdir()
        (app / "m.py").write_text(
            "from extlib_t import Base\n\nclass C(Base):\n    pass\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "cache"
        monkeypatch.setattr(sys, "path", [str(ext), *sys.path])

        first = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(app))
        dit1 = (
            next(iter(first.files.values())).entities[0].metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit1 == 2.0

        other_init.write_text(
            "class A:\n    pass\n\nclass B(A):\n    pass\n\nclass Root(B):\n    pass\n",
            encoding="utf-8",
        )
        astroid.MANAGER.astroid_cache.pop("otherlib_t", None)
        astroid.MANAGER.astroid_cache.pop("extlib_t", None)

        second = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(str(app))
        dit2 = (
            next(iter(second.files.values()))
            .entities[0]
            .metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit2 == 4.0

    def test_single_file_cache_invalidates_when_sibling_changes(self, tmp_path):
        """Editar un módulo hermano importado por un archivo suelto invalida la caché."""
        (tmp_path / "y.py").write_text("class B:\n    pass\n", encoding="utf-8")
        (tmp_path / "x.py").write_text(
            "from y import B\n\nclass X(B):\n    pass\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "cache"

        first = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(
            tmp_path / "x.py"
        )
        dit1 = (
            next(iter(first.files.values())).entities[0].metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit1 == 1.0

        (tmp_path / "y.py").write_text(
            "class A:\n    pass\n\nclass B(A):\n    pass\n", encoding="utf-8"
        )
        second = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze(
            tmp_path / "x.py"
        )
        dit2 = (
            next(iter(second.files.values()))
            .entities[0]
            .metrics.metrics["inheritance_depth"]["dit"]
        )
        assert dit2 == 2.0

    def test_subpackage_cache_invalidates_when_parent_package_sibling_changes(self, tmp_path):
        """Analizar un subpaquete invalida la caché si cambia un módulo hermano del paquete padre."""
        pkg = tmp_path / "pkg"
        sub = pkg / "sub"
        sub.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (sub / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "lib.py").write_text("class Base:\n    pass\n", encoding="utf-8")
        (sub / "mod.py").write_text(
            "from pkg.lib import Base\n\nclass Child(Base):\n    pass\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "cache"

        first = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(sub)
        mod1 = first.files[str((sub / "mod.py").resolve())]
        assert _class_metric(mod1, "Child", "inheritance_depth") == 1.0

        (pkg / "lib.py").write_text(
            "class Root:\n    pass\n\nclass Base(Root):\n    pass\n", encoding="utf-8"
        )
        second = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(sub)
        mod2 = second.files[str((sub / "mod.py").resolve())]
        assert _class_metric(mod2, "Child", "inheritance_depth") == 2.0

    def test_stdlib_shadowing_package_is_deterministic_across_seq_parallel_and_cache(
        self, tmp_path
    ):
        """Un paquete con nombre de stdlib (email/) da igual resultado en seq, -j y caché."""
        pkg = tmp_path / "email"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "aa_base.py").write_text(
            "class Root:\n    pass\n\nclass B(Root):\n    pass\n", encoding="utf-8"
        )
        (pkg / "zz_child.py").write_text(
            "from . import aa_base\n\nclass C(aa_base.B):\n    pass\n", encoding="utf-8"
        )
        for i in range(4):
            (pkg / f"m{i}.py").write_text(f"x = {i}\n", encoding="utf-8")

        def dit_of_c(res):
            fr = res.files[str((pkg / "zz_child.py").resolve())]
            return _class_metric(fr, "C", "inheritance_depth")

        seq = dit_of_c(
            Analyzer(ASTParser(), FileProcessor(), max_workers=1).analyze_project(tmp_path)
        )
        par = dit_of_c(
            Analyzer(ASTParser(), FileProcessor(), max_workers=2).analyze_project(tmp_path)
        )
        cache_dir = tmp_path / "cache"
        Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(tmp_path)
        (pkg / "zz_child.py").write_text(
            "from . import aa_base\n\nclass C(aa_base.B):\n    y = 1\n", encoding="utf-8"
        )
        cached = dit_of_c(
            Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(tmp_path)
        )
        assert seq == par == cached == 2.0

    def test_syntax_error_records_single_error_with_exact_line_number(self, tmp_path):
        """Un error de sintaxis registra 1 solo error con su número de línea real para SARIF y JUnit."""
        bad = tmp_path / "syn.py"
        bad.write_text("a = 1\nb = 2\nc = 3\nd = 4\ndef broken(:\n    pass\n", encoding="utf-8")

        res = Analyzer(ASTParser(), FileProcessor()).analyze(bad)
        fr = next(iter(res.files.values()))
        assert fr.was_successful is False
        assert len(fr.errors) == 1
        assert fr.errors[0].line_number == 5

    def test_astroid_recursion_fallback_fails_file_instead_of_scoring_100(self, tmp_path):
        """Si Astroid falla por recursión, el archivo no pasa silenciosamente con 100/100."""
        from pypex.core.results_processor import ResultsProcessor

        ifs = "\n".join(f"    if x == {i}: y += {i}" for i in range(60))
        concat = " + ".join(['"a"'] * 1500)
        deep = tmp_path / "deep.py"
        deep.write_text(f"def f(x):\n    y = 0\n{ifs}\n    s = {concat}\n    return y, s\n")

        res = Analyzer(ASTParser(), FileProcessor()).analyze(deep)
        fr = next(iter(res.files.values()))
        assert fr.was_successful is False
        assert fr.basic_ast_data is not None
        report = ResultsProcessor().generate_quality_report(res)
        assert report is not None and report["overall_quality_score"] == 0.0

    def test_truncated_external_dependency_closure_never_serves_stale_cache(
        self, tmp_path, monkeypatch
    ):
        """Si la clausura de imports externos excede el límite, el archivo no se cachea."""
        import pypex.core._cache as cache_mod

        monkeypatch.setattr(cache_mod, "_MAX_EXTERNAL_FILES", 3)
        big = tmp_path / "big"
        sub = big / "app"
        sub.mkdir(parents=True)
        (big / "__init__.py").write_text(
            "from .a_base import Base\n" + "".join(f"from .m{i} import V{i}\n" for i in range(6)),
            encoding="utf-8",
        )
        (big / "a_base.py").write_text("class Base:\n    pass\n", encoding="utf-8")
        for i in range(6):
            (big / f"m{i}.py").write_text(f"V{i} = {i}\n", encoding="utf-8")
        (sub / "__init__.py").write_text("", encoding="utf-8")
        (sub / "x.py").write_text(
            "from big import Base\n\nclass C(Base):\n    pass\n", encoding="utf-8"
        )
        cache_dir = tmp_path / "cache"

        r1 = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(sub)
        x1 = r1.files[str((sub / "x.py").resolve())]
        assert _class_metric(x1, "C", "inheritance_depth") == 1.0

        (big / "a_base.py").write_text(
            "class R:\n    pass\n\nclass M(R):\n    pass\n\nclass Base(M):\n    pass\n",
            encoding="utf-8",
        )
        r2 = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(sub)
        x2 = r2.files[str((sub / "x.py").resolve())]
        assert _class_metric(x2, "C", "inheritance_depth") == 3.0

    def test_corrupted_typed_cache_entry_is_treated_as_cache_miss(self, tmp_path):
        """Una entrada JSON válida con tipos corruptos cuenta como fallo de caché sin abortar."""
        import json

        src = tmp_path / "src"
        src.mkdir()
        (src / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        cache_dir = tmp_path / "cache"

        Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(src)
        file_entries = list((cache_dir / "entries" / "files").rglob("*.json"))
        assert len(file_entries) == 1
        raw = json.loads(file_entries[0].read_text(encoding="utf-8"))
        raw["data"]["line_count"] = "many"
        file_entries[0].write_text(json.dumps(raw), encoding="utf-8")

        res = Analyzer(ASTParser(), FileProcessor(), cache_dir=cache_dir).analyze_project(src)
        assert res.successful_files == 1
        assert res.total_lines_of_code == 2
