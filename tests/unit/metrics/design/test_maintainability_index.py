"""Tests del Índice de Mantenibilidad (MI) normalizado de Visual Studio / SEI."""

import math
import textwrap

import astroid
import pytest

import pypex.metrics as metrics_package
from pypex.metrics import MaintainabilityIndexMetric, get_registry
from pypex.metrics.design import MaintainabilityIndexMetric as DesignExport
from pypex.metrics.design.maintainability_index import (
    comment_weight,
    maintainability_index,
    maintainability_index_with_comments,
)
from pypex.metrics.registry import _DEFAULT_METRICS
from pypex.metrics.thresholds import ComplexityLevel, get_threshold_config
from pypex.parser.astroid_visitor import AstroidNodeVisitor
from pypex.parser.code_entities import Class, Function, Module, Project

_SOURCE = '''
def documented(x):
    """Devuelve el doble si supera uno."""
    # Comentario explicativo
    if x > 1:
        return x * 2
    return 0


def plain(x):
    if x > 1:
        return x * 2
    return 0


def branchy(a, b, c):
    total = 0
    for item in a:
        if item > b and item < c:
            total += item
        elif item == b:
            total -= 1
        else:
            total = total * 2
    while total > 100:
        total //= 2
    return total


class Shape:
    def area(self):
        return 1

    def perimeter(self, factor):
        if factor:
            return factor * 4
        return 4


class Empty:
    pass
'''


def _reference_mi(volume: float, complexity: float, sloc: float) -> float:
    raw = 171 - 5.2 * math.log(max(volume, 1)) - 0.23 * complexity - 16.2 * math.log(max(sloc, 1))
    return max(0.0, raw * 100 / 171)


@pytest.fixture
def module() -> Module:
    source = textwrap.dedent(_SOURCE)
    tree = astroid.parse(source, module_name="sample")
    return AstroidNodeVisitor(tree, "", source.splitlines()).analyze()


@pytest.fixture
def metric() -> MaintainabilityIndexMetric:
    return MaintainabilityIndexMetric()


def _function(module: Module, name: str) -> Function:
    return next(function for function in module.functions if function.name == name)


def _class(module: Module, name: str) -> Class:
    return next(cls for cls in module.classes if cls.name == name)


class TestFormula:
    def test_matches_reference_formula(self):
        assert maintainability_index(30.0, 2.0, 4.0) == pytest.approx(
            _reference_mi(30.0, 2.0, 4.0), abs=0.01
        )

    def test_known_value(self):
        # 171 - 5.2·ln(30) - 0.23·2 - 16.2·ln(4) = 130.396 → · 100 / 171
        assert maintainability_index(30.0, 2.0, 4.0) == 76.25

    def test_empty_code_is_fully_maintainable(self):
        # ln(max(0, 1)) = 0 y CC 0: 171 · 100 / 171
        assert maintainability_index(0.0, 0.0, 0.0) == 100.0

    def test_volume_and_sloc_below_one_are_clamped(self):
        assert maintainability_index(0.5, 1.0, 0.2) == maintainability_index(1.0, 1.0, 1.0)

    def test_huge_code_is_clamped_to_zero(self):
        assert maintainability_index(1e12, 500.0, 1e6) == 0.0

    @pytest.mark.parametrize(
        ("smaller", "larger"),
        [
            ((10.0, 1.0, 5.0), (1000.0, 1.0, 5.0)),
            ((10.0, 1.0, 5.0), (10.0, 30.0, 5.0)),
            ((10.0, 1.0, 5.0), (10.0, 1.0, 500.0)),
        ],
    )
    def test_decreases_with_each_input(self, smaller, larger):
        assert maintainability_index(*larger) < maintainability_index(*smaller)

    def test_result_is_rounded_to_two_decimals(self):
        value = maintainability_index(123.4, 7.0, 33.0)
        assert value == round(value, 2)


class TestCommentWeight:
    def test_no_comments_adds_nothing(self):
        assert comment_weight(0.0) == 0.0

    def test_full_comments_is_about_fifty(self):
        # sin(√2.4) ≈ 0.9997
        assert comment_weight(1.0) == pytest.approx(50 * math.sin(math.sqrt(2.4)))
        assert 49.9 < comment_weight(1.0) <= 50.0

    @pytest.mark.parametrize(("ratio", "clamped"), [(-0.5, 0.0), (3.0, 1.0)])
    def test_ratio_is_clamped(self, ratio, clamped):
        assert comment_weight(ratio) == comment_weight(clamped)

    def test_is_monotonic_in_valid_range(self):
        weights = [comment_weight(ratio / 10) for ratio in range(11)]
        assert weights == sorted(weights)

    def test_variant_without_comments_equals_plain_mi(self):
        assert maintainability_index_with_comments(30.0, 2.0, 4.0, 0.0) == (
            maintainability_index(30.0, 2.0, 4.0)
        )

    def test_variant_is_capped_at_one_hundred(self):
        assert maintainability_index_with_comments(1.0, 0.0, 1.0, 1.0) == 100.0


class TestFunction:
    def test_components(self, metric, module):
        result = metric.calculate(_function(module, "plain"))
        assert set(result) == {
            "maintainability_index",
            "mi_with_comments",
            "maintainability_risk",
            "halstead_volume",
            "cyclomatic_complexity",
            "sloc",
        }

    def test_uses_halstead_cyclomatic_and_loc(self, metric, module):
        function = _function(module, "plain")
        result = metric.calculate_function(function)
        assert result["cyclomatic_complexity"] == 2.0
        assert result["sloc"] == float(function.source_lines_of_code)
        assert result["halstead_volume"] > 0
        assert result["maintainability_index"] == pytest.approx(
            _reference_mi(result["halstead_volume"], 2.0, result["sloc"]), abs=0.01
        )

    def test_risk_is_complement_of_mi(self, metric, module):
        result = metric.calculate_function(_function(module, "branchy"))
        assert result["maintainability_risk"] == round(100.0 - result["maintainability_index"], 2)

    def test_comments_raise_only_the_comment_variant(self, metric, module):
        documented = metric.calculate_function(_function(module, "documented"))
        plain = metric.calculate_function(_function(module, "plain"))
        assert documented["maintainability_index"] == plain["maintainability_index"]
        assert documented["mi_with_comments"] > documented["maintainability_index"]
        assert plain["mi_with_comments"] == plain["maintainability_index"]

    def test_more_complex_function_scores_lower(self, metric, module):
        simple = metric.calculate_function(_function(module, "plain"))
        complex_ = metric.calculate_function(_function(module, "branchy"))
        assert complex_["maintainability_index"] < simple["maintainability_index"]

    def test_function_without_ast_node(self, metric):
        result = metric.calculate_function(Function(name="ghost"))
        # V = 0, CC = 1 (camino base), SLOC = 0
        assert result["maintainability_index"] == maintainability_index(0.0, 1.0, 0.0)
        assert result["halstead_volume"] == 0.0
        assert result["mi_with_comments"] == result["maintainability_index"]

    def test_aggregated_value_is_the_risk(self, metric, module):
        function = _function(module, "branchy")
        expected = metric.calculate_function(function)["maintainability_risk"]
        assert metric.get_aggregated_value(function) == expected


class TestClassModuleProject:
    def test_class_averages_its_methods(self, metric, module):
        shape = _class(module, "Shape")
        per_method = [metric.calculate_function(m)["maintainability_index"] for m in shape.methods]
        result = metric.calculate(shape)
        assert result["method_count"] == 2.0
        assert result["maintainability_index"] == round(sum(per_method) / 2, 2)
        assert result["min_maintainability_index"] == min(per_method)
        assert result["maintainability_risk"] == round(100.0 - result["maintainability_index"], 2)
        assert result["low_mi_entities"] == 0.0

    def test_class_without_methods(self, metric, module):
        result = metric.calculate(_class(module, "Empty"))
        assert result["maintainability_index"] == 100.0
        assert result["min_maintainability_index"] == 100.0
        assert result["maintainability_risk"] == 0.0
        assert result["method_count"] == 0.0

    def test_module_includes_functions_and_methods(self, metric, module):
        result = metric.calculate(module)
        assert result["entity_count"] == 5.0
        worst = metric.calculate_function(_function(module, "branchy"))["maintainability_index"]
        assert result["min_maintainability_index"] == worst
        assert worst <= result["maintainability_index"] <= 100.0

    def test_empty_module(self, metric):
        result = metric.calculate_module(Module(name="empty"))
        assert result["maintainability_index"] == 100.0
        assert result["entity_count"] == 0.0

    def test_project_aggregates_all_modules(self, metric, module):
        project = Project(name="p", modules=[module, Module(name="empty")])
        result = metric.calculate_project(project)
        assert result["module_count"] == 2.0
        assert result["total_entities"] == 5.0
        assert result["maintainability_index"] == metric.calculate(module)["maintainability_index"]

    def test_empty_project(self, metric):
        result = metric.calculate_project(Project(name="p"))
        assert result["maintainability_index"] == 100.0
        assert result["total_entities"] == 0.0
        assert result["module_count"] == 0.0

    def test_low_mi_entities_counts_risky_functions(self, metric, module, monkeypatch):
        # Con un umbral de riesgo medium de 0, toda función cuenta como de riesgo
        monkeypatch.setattr(
            metric, "get_thresholds", lambda profile=None: {"low": 0.0, "medium": 0.0, "high": 0.0}
        )
        assert metric.calculate_module(module)["low_mi_entities"] == 5.0

    def test_class_excludes_overload_stubs(self, metric):
        source = textwrap.dedent(
            """
            from typing import overload

            class Service:
                @overload
                def compute(self, x: int) -> int: ...
                @overload
                def compute(self, x: str) -> str: ...
                def compute(self, x):
                    total = 0
                    for i in range(10):
                        if i > 3:
                            total += i
                    return total
            """
        )
        tree = astroid.parse(source, module_name="overloaded")
        mod = AstroidNodeVisitor(tree, "", source.splitlines(keepends=True)).analyze()
        cls = mod.classes[0]
        real_method = [m for m in cls.methods if not m.decorators][0]

        cls_result = metric.calculate_class(cls)
        method_result = metric.calculate_function(real_method)

        assert cls_result["method_count"] == 1.0
        assert cls_result["maintainability_index"] == method_result["maintainability_index"]

    def test_procedural_script_module_without_functions_computes_real_mi(self, metric):
        script = textwrap.dedent(
            """
            # Script procedural sin funciones
            total = 0
            items = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            for item in items:
                if item % 2 == 0 and item > 2:
                    total += item * 3
                elif item == 1:
                    total -= 1
                else:
                    total += item
            result = total * 2 if total > 10 else 0
            """
        )
        tree = astroid.parse(script, module_name="script")
        mod = AstroidNodeVisitor(tree, "", script.splitlines(keepends=True)).analyze()

        result = metric.calculate_module(mod)

        assert result["entity_count"] == 0.0
        assert result["maintainability_index"] < 100.0
        assert result["min_maintainability_index"] == result["maintainability_index"]
        assert result["maintainability_risk"] == round(100.0 - result["maintainability_index"], 2)
        assert result["mi_with_comments"] > result["maintainability_index"]

        project_result = metric.calculate_project(Project(name="scripts", modules=[mod]))
        assert project_result["maintainability_index"] == result["maintainability_index"]
        assert project_result["total_entities"] == 0.0
        assert project_result["module_count"] == 1.0

    def test_comment_only_module_remains_empty_summary(self, metric):
        comment_only = "# Solo comentarios\n# Nada ejecutable\n"
        tree = astroid.parse(comment_only, module_name="comments")
        mod = AstroidNodeVisitor(tree, "", comment_only.splitlines(keepends=True)).analyze()

        result = metric.calculate_module(mod)

        assert result["maintainability_index"] == 100.0
        assert result["entity_count"] == 0.0

    def test_memoization_reuses_registered_halstead_and_cyclomatic(self, module, monkeypatch):
        from pypex.metrics import MetricsEngine

        registry = get_registry()
        halstead = registry.get_metric("halstead")
        cyclomatic = registry.get_metric("cyclomatic_complexity")
        mi = MaintainabilityIndexMetric()

        halstead_walks = 0
        cc_walks = 0
        orig_halstead = halstead._extract_operators_and_operands_from_ast
        orig_cc = cyclomatic._calculate_decision_points_from_ast

        def spy_halstead(node):
            nonlocal halstead_walks
            halstead_walks += 1
            return orig_halstead(node)

        def spy_cc(node):
            nonlocal cc_walks
            cc_walks += 1
            return orig_cc(node)

        monkeypatch.setattr(halstead, "_extract_operators_and_operands_from_ast", spy_halstead)
        monkeypatch.setattr(cyclomatic, "_calculate_decision_points_from_ast", spy_cc)

        fn = _function(module, "branchy")
        engine = MetricsEngine(specific_metrics=[halstead, cyclomatic, mi])
        with engine.memoization_scope():
            res = engine.calculate_all(fn)

        assert "maintainability_index" in res.metrics
        assert halstead_walks == 1
        assert cc_walks == 1


class TestThresholdsAndInterpretation:
    def test_not_registered_by_default(self):
        from pypex.metrics.registry import MetricsRegistry

        assert MaintainabilityIndexMetric.REGISTER_BY_DEFAULT is False
        assert "maintainability_index" not in get_registry().get_available_metrics()
        assert all(cls != "MaintainabilityIndexMetric" for _, cls in _DEFAULT_METRICS)

        # discover_metrics() respeta REGISTER_BY_DEFAULT = False
        isolated = object.__new__(MetricsRegistry)
        isolated._metrics = {}
        isolated._initialized = True
        isolated.discover_metrics("pypex.metrics.design")
        assert "maintainability_index" not in isolated.get_available_metrics()
        assert "design_complexity" in isolated.get_available_metrics()

    def test_exported_from_packages(self):
        assert DesignExport is MaintainabilityIndexMetric
        assert "MaintainabilityIndexMetric" in metrics_package.__all__

    def test_unregistered_uses_its_defaults(self, metric):
        assert metric.get_thresholds() == {"low": 50.0, "medium": 62.0, "high": 80.0}

    def test_unregistered_applies_profile_multiplier(self, metric):
        get_threshold_config().set_active_profile("strict")
        multiplier = get_threshold_config().get_profile_multiplier()
        assert metric.get_thresholds()["medium"] == pytest.approx(62.0 * multiplier)

    def test_permissive_thresholds_are_capped_at_one_hundred(self, metric):
        # Sin registrar y sin mutar el perfil global
        config = get_threshold_config()
        assert config.active_profile == "normal"

        permissive = metric.get_thresholds(profile="permissive")
        assert permissive == {"low": 75.0, "medium": 93.0, "high": 100.0}
        assert config.active_profile == "normal"

        # También con perfil activo global y tras registrar: MI=0 (riesgo=100) alcanza Muy Alta
        config.set_active_profile("permissive")
        assert metric.get_thresholds()["high"] == 100.0
        assert metric.interpret(0.0, "maintainability_index") == ComplexityLevel.VERY_HIGH.value
        assert metric.interpret(100.0, "maintainability_risk") == ComplexityLevel.VERY_HIGH.value

        get_registry().register_metric(metric)
        assert metric.get_thresholds()["high"] == 100.0
        assert metric.get_thresholds_for_entity("function", profile="strict") == {
            "low": 35.0,
            "medium": 43.4,
            "high": 56.0,
        }

    def test_unregistered_honors_custom_config_thresholds(self, metric):
        get_threshold_config().set_thresholds(
            "maintainability_index", {"low": 15.0, "medium": 30.0, "high": 45.0}
        )
        assert "maintainability_index" not in get_registry().get_available_metrics()
        assert metric.get_thresholds() == {"low": 15.0, "medium": 30.0, "high": 45.0}

    def test_registered_uses_threshold_config(self, metric):
        get_registry().register_metric(metric)
        get_threshold_config().set_thresholds(
            "maintainability_index", {"low": 10.0, "medium": 20.0, "high": 30.0}
        )
        assert metric.get_thresholds() == {"low": 10.0, "medium": 20.0, "high": 30.0}

    @pytest.mark.parametrize(
        ("risk", "level"),
        [
            (10.0, ComplexityLevel.LOW),
            (55.0, ComplexityLevel.MEDIUM),
            (70.0, ComplexityLevel.HIGH),
            (90.0, ComplexityLevel.VERY_HIGH),
        ],
    )
    def test_interprets_risk(self, metric, risk, level):
        assert metric.interpret(risk) == level.value
        assert metric.interpret(risk, "maintainability_risk") == level.value

    @pytest.mark.parametrize(
        "component", ["maintainability_index", "mi_with_comments", "min_maintainability_index"]
    )
    def test_interprets_mi_components_as_higher_is_better(self, metric, component):
        assert metric.interpret(95.0, component) == ComplexityLevel.LOW.value
        assert metric.interpret(5.0, component) == ComplexityLevel.VERY_HIGH.value

    def test_aggregate_result(self):
        aggregate = MaintainabilityIndexMetric.aggregate_result
        assert aggregate({"maintainability_index": 70.0, "maintainability_risk": 30.0}) == 30.0
        assert aggregate(12.0) == 12.0
        assert aggregate(None) is None

    def test_default_thresholds_are_ordered(self, metric):
        thresholds = metric.get_default_thresholds()
        assert thresholds["low"] <= thresholds["medium"] <= thresholds["high"]
