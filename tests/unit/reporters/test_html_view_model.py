"""Tests del modelo de datos del reporte HTML."""

import pytest

from pypex.core.results import (
    EntityAnalysisResult,
    FileAnalysisResult,
    MetricsResult,
    ProjectAnalysisResult,
)
from pypex.core.results_processor import ResultsProcessor
from pypex.metrics.thresholds import get_threshold_config
from pypex.reporters._quality import resolve_quality_reports
from pypex.reporters.html import HTMLFormatter, ReportModelBuilder
from pypex.reporters.html.view_model import (
    EntityRow,
    FileRow,
    format_timestamp,
    group_recommendations,
    hot_spot_severity,
    parse_recommendation,
    strip_leading_icon,
)
from pypex.services.config_service import get_config
from tests.unit.core.test_results_processor import _project_with_entities
from tests.unit.reporters.test_html_renderer import complex_project, xss_project


def _build(results: ProjectAnalysisResult):
    processor = ResultsProcessor()
    quality, advanced = resolve_quality_reports(processor, results)
    return ReportModelBuilder(processor, HTMLFormatter()).build(results, quality, advanced)


def _entity(issues: dict) -> EntityRow:
    return EntityRow("f", "function", 1, 0, {}, issues)


class TestRecommendations:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "🔄 Prioridad Alta: Refactorizar 2 función(es)",
                ("Alta", "Refactorizar 2 función(es)"),
            ),
            ("⚠️ Prioridad Media: Revisar 9", ("Media", "Revisar 9")),
            ("Prioridad Baja: Algo", ("Baja", "Algo")),
            ("📋 Recomendación General: Con 12", ("General", "Con 12")),
            ("Texto sin prioridad", ("General", "Texto sin prioridad")),
            ("<script>x</script>", ("General", "<script>x</script>")),
        ],
    )
    def test_parse_strips_icon_and_extracts_priority(self, text, expected):
        assert parse_recommendation(text) == expected

    def test_strip_leading_icon_keeps_punctuation(self):
        assert strip_leading_icon("⚠️  ¿Seguro?") == "¿Seguro?"
        assert strip_leading_icon("<b>") == "<b>"

    def test_groups_follow_priority_order_and_drop_empty_groups(self):
        groups = group_recommendations(
            ["📋 Recomendación General: g", "⚠️ Prioridad Media: m", "🔄 Prioridad Alta: a", "  "]
        )

        assert list(groups) == ["Alta", "Media", "General"]
        assert groups["Alta"] == ["a"]

    def test_model_uses_only_the_report_behind_the_score(self, tmp_path):
        model = _build(complex_project(tmp_path))
        texts = [text for items in model.recommendations.values() for text in items]

        # Solo el reporte básico (perfil normal): una recomendación por métrica
        assert len(texts) == len(set(texts))
        assert sum("complejidad esencial" in text for text in texts) <= 1


class TestTimestamp:
    def test_iso_timestamps_are_shortened(self):
        assert format_timestamp("2026-12-07T09:13:11.463366") == "2026-12-07 09:13"

    def test_other_text_is_kept(self):
        assert format_timestamp("ayer") == "ayer"


class TestRows:
    def test_entity_level_is_the_worst_issue(self):
        assert _entity({}).level is None
        assert _entity({"a": (1.0, "high")}).level == "high"
        assert _entity({"a": (1.0, "high"), "b": (9.0, "very_high")}).level == "very_high"

    def test_file_status_and_max_values(self):
        entities = [
            EntityRow("f", "function", 1, 0, {"cyclomatic_complexity": 3.0}, {}),
            EntityRow("g", "function", 5, 0, {"cyclomatic_complexity": None}, {"x": (1.0, "high")}),
        ]
        row = FileRow("k", "a.py", "file-a", True, 10, entities, {}, [], None)

        assert row.issue_count == 1
        assert row.status == "issues"
        assert row.max_value("cyclomatic_complexity") == 3.0
        assert row.max_value("missing") == 0.0
        assert FileRow("k", "b.py", "file-b", False, 0, [], {}, [], None).status == "failed"


class TestBuilder:
    def test_files_are_relative_sorted_and_anchored(self, tmp_path):
        model = _build(xss_project(tmp_path))

        assert [row.rel_path.rsplit("/", 1)[-1] for row in model.files] == [
            "basic.py",
            "detailed.py",
        ]
        assert all(row.anchor.startswith("file-") for row in model.files)
        assert {row.status for row in model.files} == {"failed", "ok"}

    def test_class_rows_only_keep_class_level_values(self, tmp_path):
        model = _build(xss_project(tmp_path))
        detailed = next(row for row in model.files if row.entities)
        class_row, method_row = detailed.entities

        assert class_row.depth == 0 and method_row.depth == 1
        assert class_row.values["cyclomatic_complexity"] is None
        assert method_row.values["cyclomatic_complexity"] == 3.0
        assert method_row.name.endswith(".' onclick='alert(1)")

    def test_issues_match_the_basic_score(self):
        results = _project_with_entities()
        processor = ResultsProcessor()
        quality, advanced = resolve_quality_reports(processor, results)
        model = ReportModelBuilder(processor, HTMLFormatter()).build(results, quality, advanced)

        high, very_high = model.issue_counts()
        assert high + very_high == quality["unique_problematic_entities"]

    def test_hot_spots_point_to_file_rows(self):
        model = _build(_project_with_entities())
        anchors = {row.anchor for row in model.files}

        assert model.hot_spots
        assert all(spot.anchor in anchors for spot in model.hot_spots)

    def test_alerts_by_metric_counts_levels(self, tmp_path):
        model = _build(complex_project(tmp_path))

        alerts = dict((name, (high, very)) for name, high, very in model.alerts_by_metric())
        assert alerts["cyclomatic_complexity"] == (0, 1)

    def test_strict_profile_uses_advanced_score(self):
        get_config().set("thresholds_profile", "strict")
        get_threshold_config().set_active_profile("strict")

        model = _build(_project_with_entities())

        assert model.score.analysis == "advanced"
        assert model.score.profile == "strict"
        assert model.score.multiplier == pytest.approx(0.7)

    def test_project_sloc_falls_back_to_file_sum(self, tmp_path):
        model = _build(complex_project(tmp_path))

        assert model.sloc == sum(row.sloc for row in model.files)


class TestLevelDistribution:
    def test_overall_level_prefers_alerts_over_base_level(self):
        assert _entity({}).overall_level == "low"
        assert EntityRow("f", "function", 1, 0, {}, {}, "medium").overall_level == "medium"
        assert _entity({"a": (1.0, "very_high")}).overall_level == "very_high"

    def test_distribution_counts_every_entity_once(self, tmp_path):
        model = _build(complex_project(tmp_path))

        counts = model.level_distribution()
        assert list(counts) == ["low", "medium", "high", "very_high"]
        assert sum(counts.values()) == sum(len(row.entities) for row in model.files)
        assert counts["very_high"] == 1

    def test_distribution_matches_issue_counts(self):
        model = _build(_project_with_entities())

        counts = model.level_distribution()
        high, very_high = model.issue_counts()
        assert (counts["high"], counts["very_high"]) == (high, very_high)

    def test_medium_values_without_alerts_are_medium(self):
        thresholds = get_threshold_config().get_thresholds("cyclomatic_complexity")
        builder = ReportModelBuilder(ResultsProcessor(), HTMLFormatter())
        medium = (thresholds["low"] + thresholds["medium"]) / 2

        assert builder._base_level({"cyclomatic_complexity": medium}, "function") == "medium"
        assert builder._base_level({"cyclomatic_complexity": 1.0}, "function") == "low"
        assert builder._base_level({"cyclomatic_complexity": None}, "function") == "low"
        assert builder._base_level({}, "class") == "low"

    def test_base_level_evaluates_non_table_metrics_like_abc_and_halstead(self, tmp_path):
        # abc_metric low=15, medium=30 -> 20 is medium; halstead low=500, medium=2000 -> 800 is medium
        fn_abc = EntityAnalysisResult(
            name="fn_abc",
            entity_type="function",
            metrics=MetricsResult(
                "fn_abc",
                "function",
                {"cyclomatic_complexity": 1, "abc_metric": {"magnitude": 20.0}},
            ),
            source_info={"line_start": 1},
        )
        fn_halstead = EntityAnalysisResult(
            name="fn_halstead",
            entity_type="function",
            metrics=MetricsResult(
                "fn_halstead",
                "function",
                {"cyclomatic_complexity": 1, "halstead": {"volume": 800.0}},
            ),
            source_info={"line_start": 10},
        )
        cls_dit = EntityAnalysisResult(
            name="DeepClass",
            entity_type="class",
            metrics=MetricsResult(
                "DeepClass",
                "class",
                {"inheritance_depth": {"dit": 2.0}},  # low=2, medium=4 -> medium
            ),
            source_info={"line_start": 20},
        )
        cls_non_class_metric = EntityAnalysisResult(
            name="PlainClass",
            entity_type="class",
            metrics=MetricsResult(
                "PlainClass",
                "class",
                {"abc_metric": {"magnitude": 20.0}},  # not a CLASS_LEVEL_METRIC
            ),
            source_info={"line_start": 30},
        )
        file_res = FileAnalysisResult(
            file_path=tmp_path / "mod.py",
            module_name="mod",
            file_size=100,
            line_count=40,
            entities=[fn_abc, fn_halstead, cls_dit, cls_non_class_metric],
        )
        project = ProjectAnalysisResult(
            project_name="p",
            root_path=tmp_path,
            analysis_timestamp="2026-01-01T00:00:00",
            files={str(file_res.file_path): file_res},
            total_files=1,
            successful_files=1,
        )

        model = _build(project)
        by_name = {e.name: e for e in model.files[0].entities}

        assert by_name["fn_abc"].overall_level == "medium"
        assert by_name["fn_halstead"].overall_level == "medium"
        assert by_name["DeepClass"].overall_level == "medium"
        assert by_name["PlainClass"].overall_level == "low"
        assert model.level_distribution() == {"low": 1, "medium": 3, "high": 0, "very_high": 0}

    def test_recursive_depth2_entities_match_total_entities_and_distribution(self, tmp_path):
        bad_method = EntityAnalysisResult(
            name="bad_method",
            entity_type="method",
            metrics=MetricsResult("bad_method", "method", {"cyclomatic_complexity": 55}),
            source_info={"line_start": 6},
        )
        inner_cls = EntityAnalysisResult(
            name="Inner",
            entity_type="class",
            metrics=MetricsResult("Inner", "class", {}),
            children=[bad_method],
            source_info={"line_start": 3},
        )
        outer_cls = EntityAnalysisResult(
            name="Outer",
            entity_type="class",
            metrics=MetricsResult("Outer", "class", {}),
            children=[inner_cls],
            source_info={"line_start": 1},
        )
        inner_fn = EntityAnalysisResult(
            name="inner",
            entity_type="function",
            metrics=MetricsResult("inner", "function", {"cyclomatic_complexity": 25}),
            source_info={"line_start": 15},
        )
        outer_fn = EntityAnalysisResult(
            name="outer",
            entity_type="function",
            metrics=MetricsResult("outer", "function", {"cyclomatic_complexity": 2}),
            children=[inner_fn],
            source_info={"line_start": 10},
        )
        file_res = FileAnalysisResult(
            file_path=tmp_path / "nested.py",
            module_name="nested",
            file_size=100,
            line_count=20,
            entities=[outer_cls, outer_fn],
        )
        project = ProjectAnalysisResult(
            project_name="p",
            root_path=tmp_path,
            analysis_timestamp="2026-01-01T00:00:00",
            files={str(file_res.file_path): file_res},
            total_files=1,
            successful_files=1,
        )

        model = _build(project)
        rows = model.files[0].entities

        assert [(r.name, r.depth) for r in rows] == [
            ("Outer", 0),
            ("Outer.Inner", 1),
            ("Outer.Inner.bad_method", 2),
            ("outer", 0),
            ("outer.inner", 1),
        ]
        dist = model.level_distribution()
        assert sum(dist.values()) == model.score.total_entities == 5
        assert dist == {"low": 3, "medium": 0, "high": 1, "very_high": 1}

    def test_empty_project_has_all_zero_distribution(self, tmp_path):
        model = _build(ProjectAnalysisResult("p", tmp_path, "2026-01-01T00:00:00"))

        assert model.level_distribution() == dict.fromkeys(
            ("low", "medium", "high", "very_high"), 0
        )


class TestHotSpotSeverity:
    def test_severity_is_value_over_high_threshold(self):
        high = get_threshold_config().get_thresholds("cyclomatic_complexity")["high"]

        assert hot_spot_severity("cyclomatic_complexity", high) == pytest.approx(1.0)
        assert hot_spot_severity("cyclomatic_complexity", high * 2) == pytest.approx(2.0)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), None, "x", True])
    def test_invalid_values_have_zero_severity(self, value):
        assert hot_spot_severity("cyclomatic_complexity", value) == 0.0

    def test_threshold_errors_fall_back_to_default_high(self, monkeypatch):
        def broken():
            raise RuntimeError("sin configuración")

        monkeypatch.setattr("pypex.reporters.html.view_model.get_threshold_config", broken)

        assert hot_spot_severity("cyclomatic_complexity", 10) == pytest.approx(0.5)

    def test_model_hot_spots_carry_their_severity(self, tmp_path):
        model = _build(complex_project(tmp_path))

        (spot,) = model.hot_spots
        metric, value = next(iter(spot.metrics.items()))
        assert spot.severity == pytest.approx(hot_spot_severity(metric, value))
        assert spot.severity > 1.0
