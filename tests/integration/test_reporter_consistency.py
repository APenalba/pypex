"""Tests de integración de coherencia entre todos los reporters de PyPex.

Verifica que Console, JSON, HTML, SARIF, JUnit y Markdown reporten de forma coherente
los mismos hallazgos, puntuaciones y entidades anidadas (profundidad >= 2), así como
su robustez ante valores no finitos (NaN/Inf) y caracteres de control XML.
"""

from __future__ import annotations

import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from pypex.core.results import (
    AnalysisError,
    EntityAnalysisResult,
    ErrorSeverity,
    FileAnalysisResult,
    MetricsResult,
    ProjectAnalysisResult,
)
from pypex.core.results_processor import ResultsProcessor
from pypex.reporters import (
    ConsoleReporter,
    HTMLReporter,
    JSONReporter,
    JUnitReporter,
    MarkdownReporter,
    SARIFReporter,
)
from pypex.reporters._quality import resolve_quality_reports
from pypex.reporters.html import HTMLFormatter, ReportModelBuilder


def _entity(
    name: str,
    entity_type: str = "function",
    line: int = 1,
    children: list[EntityAnalysisResult] | None = None,
    **metrics: Any,
) -> EntityAnalysisResult:
    return EntityAnalysisResult(
        name=name,
        entity_type=entity_type,
        metrics=MetricsResult(name, entity_type, metrics),
        children=children or [],
        source_info={"line_start": line},
    )


def _nested_project(root: Path) -> ProjectAnalysisResult:
    """Proyecto con jerarquías de profundidad >= 2 (Outer -> Inner -> bad_method y outer -> inner)."""
    bad_method = _entity(
        "bad_method",
        "method",
        line=8,
        cyclomatic_complexity=55,
        lines_of_code=90,
    )
    inner_class = _entity(
        "Inner",
        "class",
        line=4,
        children=[bad_method],
        lines_of_code=120,
        lcom4=1,
    )
    outer_class = _entity(
        "Outer",
        "class",
        line=1,
        children=[inner_class],
        lines_of_code=140,
        lcom4=1,
    )
    inner_fn = _entity(
        "inner",
        "function",
        line=25,
        cyclomatic_complexity=24,
        lines_of_code=80,
    )
    outer_fn = _entity(
        "outer",
        "function",
        line=20,
        children=[inner_fn],
        cyclomatic_complexity=2,
        lines_of_code=10,
    )
    nested_file = FileAnalysisResult(
        file_path=root / "nested.py",
        module_name="nested",
        file_size=400,
        line_count=150,
        module_metrics=MetricsResult("nested", "module", {"lines_of_code": {"total_sloc": 140}}),
        entities=[outer_class, outer_fn],
    )
    clean_file = FileAnalysisResult(
        file_path=root / "clean.py",
        module_name="clean",
        file_size=50,
        line_count=10,
        module_metrics=MetricsResult("clean", "module", {"lines_of_code": {"total_sloc": 8}}),
        entities=[_entity("ok_fn", "function", line=1, cyclomatic_complexity=1, lines_of_code=4)],
    )
    return ProjectAnalysisResult(
        project_name="nested_demo",
        root_path=root,
        analysis_timestamp="2026-01-01T00:00:00",
        files={
            str(nested_file.file_path): nested_file,
            str(clean_file.file_path): clean_file,
        },
        total_files=2,
        successful_files=2,
        failed_files=0,
        total_lines_of_code=160,
        analysis_time_ms=250.0,
    )


class TestAllReportersNestedConsistency:
    """Los 6 reporters detectan y muestran de forma coherente entidades de profundidad >= 2."""

    def test_depth2_entities_reported_consistently_across_all_six_reporters(self, tmp_path):
        project = _nested_project(tmp_path)

        # 1. SARIF
        sarif = SARIFReporter(min_level="high", base_path=tmp_path).build_sarif(project)
        sarif_results = sarif["runs"][0]["results"]
        sarif_fqns = {
            r["locations"][0]["logicalLocations"][0]["fullyQualifiedName"] for r in sarif_results
        }
        assert sarif_fqns == {"nested.Outer.Inner.bad_method", "nested.outer.inner"}
        assert all(
            ".." not in r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
            for r in sarif_results
        )

        # 2. JUnit
        junit_xml = JUnitReporter(min_level="high", base_path=tmp_path).to_xml(project)
        junit_root = ET.fromstring(junit_xml)
        junit_cases = {case.get("name"): case for case in junit_root.iter("testcase")}
        assert set(junit_cases) == {
            "Outer",
            "Outer.Inner",
            "Outer.Inner.bad_method",
            "outer",
            "outer.inner",
            "ok_fn",
        }
        failing_cases = {
            name for name, case in junit_cases.items() if case.find("failure") is not None
        }
        assert failing_cases == {"Outer.Inner.bad_method", "outer.inner"}

        # 3. Console
        buf = io.StringIO()
        ConsoleReporter(output_stream=buf, use_colors=False).generate_report(
            project, verbosity="verbose"
        )
        console_out = buf.getvalue()
        assert "nested.py" in console_out
        assert "Complejidad ciclomática alta en 2 entidades" in console_out
        assert "Líneas de código alta en 2 entidades" in console_out
        # Breakdown must not duplicate metrics from basic and advanced reports
        breakdown = console_out.split("Desglose:", 1)[1].split("\n\n", 1)[0]
        assert breakdown.count("Complejidad ciclomática:") == 1
        assert "1 en nivel muy alto, 1 en nivel alto" in breakdown

        # 4. Markdown
        md = MarkdownReporter(base_path=tmp_path).build_markdown(project)
        assert "📁 Archivos con problemas (1)" in md
        assert "`nested.py`" in md
        assert "`clean.py`" not in md.split("Archivos con problemas", 1)[1]
        assert "Complejidad ciclomática alta en 2 entidades" in md

        # 5. HTML (view model + rendered HTML)
        processor = ResultsProcessor()
        quality, advanced = resolve_quality_reports(processor, project)
        model = ReportModelBuilder(processor, HTMLFormatter()).build(project, quality, advanced)
        nested_row = next(row for row in model.files if row.rel_path == "nested.py")
        assert [(e.name, e.depth) for e in nested_row.entities] == [
            ("Outer", 0),
            ("Outer.Inner", 1),
            ("Outer.Inner.bad_method", 2),
            ("outer", 0),
            ("outer.inner", 1),
        ]
        dist = model.level_distribution()
        assert sum(dist.values()) == model.score.total_entities == 6
        assert dist == {"low": 4, "medium": 0, "high": 1, "very_high": 1}
        html = HTMLReporter().build_html(project)
        assert 'title="Outer.Inner.bad_method"' in html
        assert 'title="outer.inner"' in html
        assert '<tr class="depth-2">' in html

        # 6. JSON (full report + pattern_analysis + extended_metrics)
        json_reporter = JSONReporter()
        full_json = json_reporter._generate_full_report(project)
        patterns = full_json["pattern_analysis"]
        assert [m["name"] for m in patterns["long_methods"]] == [
            "Outer.Inner.bad_method",
            "outer.inner",
        ]
        # Inner class (LOC 120) must not be classified as a long method or god class
        assert patterns["god_classes"] == []
        nested_ext = full_json["files"][str(tmp_path / "nested.py")]["extended_metrics"]
        assert nested_ext["entity_count"] == 5
        assert nested_ext["class_count"] == 2
        assert nested_ext["method_count"] == 1
        assert nested_ext["function_count"] == 2
        assert nested_ext["complexity_stats"]["max"] == 55

        # Score coherence across Console, JSON, HTML, and Markdown
        expected_score = f"{quality['overall_quality_score']:.1f}/100"
        assert expected_score in console_out
        assert expected_score in md
        assert (
            f"{full_json['quality_reports']['basic_quality']['overall_quality_score']:.1f}/100"
            == expected_score
        )
        assert f"{model.score.value:.1f}/100" == expected_score


class TestAllReportersEdgeCaseResilience:
    """Todos los reporters generan salida válida ante NaN/Inf y caracteres de control."""

    def test_non_finite_and_control_chars_stay_valid_in_all_reporters(self, tmp_path):
        weird_entity = _entity(
            "fn\x00weird",
            "function",
            line=1,
            cyclomatic_complexity=math.nan,
            lines_of_code=math.inf,
        )
        file_res = FileAnalysisResult(
            file_path=tmp_path / "weird.py",
            module_name="weird",
            file_size=10,
            line_count=5,
            module_metrics=MetricsResult("weird", "module", {"lines_of_code": math.nan}),
            entities=[weird_entity],
            analysis_time_ms=math.inf,
        )
        project = ProjectAnalysisResult(
            project_name="weird",
            root_path=tmp_path,
            analysis_timestamp="2026-01-01T00:00:00",
            files={str(file_res.file_path): file_res},
            total_files=1,
            successful_files=1,
            analysis_time_ms=math.nan,
            global_errors=[
                AnalysisError("err\x00msg", ErrorSeverity.ERROR, "comp\x00x"),
            ],
        )

        # Strict JSON (RFC 8259)
        def reject(token: str) -> None:
            raise AssertionError(f"Non-standard JSON token: {token}")

        sarif_text = SARIFReporter(base_path=tmp_path).to_json(project)
        json.loads(sarif_text, parse_constant=reject)

        json_out = tmp_path / "report.json"
        JSONReporter(json_out).generate_report(project, detail_level="full")
        json.loads(json_out.read_text(encoding="utf-8"), parse_constant=reject)

        metrics_only = JSONReporter.generate_metrics_only(project)
        json.dumps(metrics_only, allow_nan=False)

        # Valid XML 1.0
        junit_text = JUnitReporter(base_path=tmp_path).to_xml(project)
        ET.fromstring(junit_text)

        # HTML without nan/inf leaks
        html = HTMLReporter().build_html(project)
        assert not re.search(r">\s*(nan|inf)\s*<", html, re.IGNORECASE)

        # Markdown without nan/inf leaks
        md = MarkdownReporter(base_path=tmp_path).build_markdown(project)
        assert "| **Tiempo de análisis** | N/D |" in md

        # Console without crash
        buf = io.StringIO()
        console = ConsoleReporter(output_stream=buf, use_colors=False)
        console.generate_report(project, verbosity="debug")
        assert "weird" in console.quick_summary(project)


class TestOptInMaintainabilityIndexReporting:
    """MaintainabilityIndexMetric opt-in (sin registrar) se refleja en score y reporters."""

    def test_standalone_mi_is_scored_and_formatted_honestly(self, tmp_path):
        from pypex.cli import _entities_at_level
        from pypex.core.analyzer import Analyzer
        from pypex.core.file_processor import FileProcessor
        from pypex.metrics import MaintainabilityIndexMetric, get_registry
        from pypex.parser.ast_parser import ASTParser

        assert "maintainability_index" not in get_registry().get_available_metrics()

        branches = "\n".join(
            f"            if x == {i}:\n"
            f"                total += {i} * y + x\n"
            f"                acc.append(total + {i})"
            for i in range(1, 35)
        )
        src = (
            "class Outer:\n"
            "    class Inner:\n"
            "        def bad_method(self, x, y):\n"
            "            total = 0\n"
            "            acc = []\n"
            f"{branches}\n"
            "            return total, acc\n\n"
            "def clean():\n"
            "    return 1\n"
        )
        (tmp_path / "sample.py").write_text(src, encoding="utf-8")

        results = Analyzer(
            ASTParser(),
            FileProcessor(),
            specific_metrics=[MaintainabilityIndexMetric()],
        ).analyze(str(tmp_path))

        # 1. Score reflects MI even without registering MaintainabilityIndexMetric globally
        processor = ResultsProcessor()
        quality = processor.generate_quality_report(results)
        detailed = processor.generate_detailed_quality_report(results)
        assert quality is not None and detailed is not None
        assert quality["overall_quality_score"] < 100.0
        assert quality["overall_quality_score"] == detailed["overall_score"]
        assert "maintainability_index" in detailed["metrics_analysis"]

        # Extract real MI and risk from the analyzed entity
        file_res = next(iter(results.files.values()))
        bad_entity = next(e for e in file_res.iter_entities() if e.name == "bad_method")
        mi_val = bad_entity.metrics.metrics["maintainability_index"]["maintainability_index"]
        risk_val = bad_entity.metrics.metrics["maintainability_index"]["maintainability_risk"]
        assert mi_val < 38.0 and risk_val >= 62.0

        # 2. SARIF includes rule, emits finding, and prints actual MI alongside risk (never MI = risk)
        sarif = SARIFReporter(min_level="high", base_path=tmp_path).build_sarif(results)
        rule_ids = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
        assert "pypex/maintainability_index" in rule_ids
        sarif_results = sarif["runs"][0]["results"]
        assert len(sarif_results) == 1
        msg = sarif_results[0]["message"]["text"]
        assert f"Índice de mantenibilidad = {mi_val:g} (riesgo {risk_val:g})" in msg
        assert f"Índice de mantenibilidad = {risk_val:g}" not in msg

        # 3. JUnit includes the failure with honest MI + risk formatting
        junit_xml = JUnitReporter(min_level="high", base_path=tmp_path).to_xml(results)
        assert f"Índice de mantenibilidad = {mi_val:g} (riesgo {risk_val:g})" in junit_xml

        # 4. HTML and Console detect the issue and report it clearly
        html = HTMLReporter().build_html(results)
        assert f"Índice de mantenibilidad {mi_val:g} (riesgo {risk_val:g})" in html

        buf = io.StringIO()
        ConsoleReporter(output_stream=buf, use_colors=False).generate_report(
            results, verbosity="normal", show_files=True
        )
        assert "Índice de mantenibilidad bajo en 1 entidad" in buf.getvalue()

        # 5. CLI --fail-on catches the unregistered MI offender and displays MI + risk
        offenders = _entities_at_level(results, "high")
        assert len(offenders) == 1
        assert f"maintainability_index = {mi_val:g} (riesgo {risk_val:g})" in offenders[0]

        # 6. Recommendations describe low MI accurately & JSON thresholds_used includes MI
        assert any("bajo índice de mantenibilidad" in rec for rec in quality["recommendations"])
        assert not any("valores altos" in rec for rec in quality["recommendations"])
        full_json = JSONReporter()._generate_full_report(results)
        assert full_json["analysis_configuration"]["thresholds_used"]["maintainability_index"] == {
            "low": 50.0,
            "medium": 62.0,
            "high": 80.0,
        }
