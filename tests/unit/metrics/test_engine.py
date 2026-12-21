"""Tests para MetricsEngine."""

from pypex.metrics.base import BaseMetric
from pypex.metrics.engine import MetricsEngine
from pypex.metrics.registry import get_registry
from pypex.parser.code_entities import Class, Function, Module, Project


class ConstantMetric(BaseMetric):
    """Métrica de prueba que devuelve un valor fijo en funciones y proyectos."""

    def __init__(self, name: str = "constant_metric", value: float = 7.0):
        super().__init__(name, "Métrica constante")
        self._value = value

    def get_thresholds(self) -> dict[str, float]:
        return {"low": 1.0, "medium": 2.0, "high": 3.0}

    def calculate_function(self, function: Function) -> float | None:
        return self._value

    def calculate_project(self, project: Project) -> dict[str, float] | None:
        return {"total": self._value}


class ExplodingMetric(ConstantMetric):
    """Métrica que falla al calcular y al pedir umbrales."""

    def calculate_function(self, function: Function) -> float | None:
        raise RuntimeError("boom")

    def get_thresholds(self) -> dict[str, float]:
        raise RuntimeError("sin umbrales")


class TestSpecificMetrics:
    def test_specific_metrics_do_not_mutate_registry(self):
        registry = get_registry()
        before = dict(registry._metrics)

        MetricsEngine(specific_metrics=[ConstantMetric("only_in_engine")])

        assert dict(registry._metrics) == before
        assert "only_in_engine" not in registry.get_available_metrics()

    def test_specific_metrics_are_copied(self):
        metrics = [ConstantMetric("a")]
        engine = MetricsEngine(specific_metrics=metrics)

        metrics.append(ConstantMetric("b"))

        assert [m.name for m in engine.specific_metrics or []] == ["a"]

    def test_none_uses_all_registered_metrics(self):
        engine = MetricsEngine()

        assert engine.specific_metrics is None
        assert engine._get_metrics_to_apply() == get_registry().get_all_metrics_instances()

    def test_empty_list_applies_no_metrics(self):
        engine = MetricsEngine(specific_metrics=[])
        function = Function(name="f")

        result = engine.calculate_all(function)

        assert result.metrics == {}
        assert result.errors == []

    def test_empty_list_applies_no_project_metrics(self):
        engine = MetricsEngine(specific_metrics=[])

        result = engine.calculate_all_for_project(Project(name="p"))

        assert result.metrics == {}

    def test_calculate_all_uses_only_specific_metrics(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric("mine", 4.0)])

        result = engine.calculate_all(Function(name="f"))

        assert result.metrics == {"mine": 4.0}

    def test_calculate_all_for_project_uses_only_specific_metrics(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric("mine", 4.0)])

        result = engine.calculate_all_for_project(Project(name="p"))

        assert result.metrics == {"mine": {"total": 4.0}}

    def test_metric_errors_are_reported_without_stopping(self):
        engine = MetricsEngine(
            specific_metrics=[ExplodingMetric("bad"), ConstantMetric("good", 1.0)]
        )

        result = engine.calculate_all(Function(name="f"))

        assert result.metrics == {"good": 1.0}
        assert len(result.errors) == 1
        assert "bad" in result.errors[0].message

    def test_module_metrics_not_applicable_are_skipped(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric("mine")])

        result = engine.calculate_all(Module(name="m"))

        assert result.metrics == {}


class TestGetMetricsInfo:
    def test_returns_real_thresholds_for_registered_metrics(self):
        info = MetricsEngine().get_metrics_info()
        registry = get_registry()

        assert set(info) == set(registry.get_available_metrics())
        for name, entry in info.items():
            metric = registry.get_metric(name)
            assert entry["name"] == name
            assert entry["description"] == metric.description
            assert entry["thresholds"] == metric.get_thresholds()
            assert set(entry["thresholds"]) == {"low", "medium", "high"}

    def test_respects_specific_metrics(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric("mine")])

        info = engine.get_metrics_info()

        assert list(info) == ["mine"]
        assert info["mine"]["thresholds"] == {"low": 1.0, "medium": 2.0, "high": 3.0}
        assert info["mine"]["description"] == "Métrica constante"

    def test_empty_specific_metrics_returns_empty_info(self):
        assert MetricsEngine(specific_metrics=[]).get_metrics_info() == {}

    def test_failing_metric_is_skipped(self):
        engine = MetricsEngine(specific_metrics=[ExplodingMetric("bad"), ConstantMetric("good")])

        info = engine.get_metrics_info()

        assert list(info) == ["good"]


class TestNestedEntities:
    """``get_entities_from_module`` emite funciones anidadas y clases internas como hijos."""

    @staticmethod
    def _module() -> Module:
        helper = Function(name="helper")
        local_method = Function(name="local_method")
        local_cls = Class(name="LocalClass", methods=[local_method])
        outer = Function(name="outer", nested_functions=[helper], inner_classes=[local_cls])
        deep_helper = Function(name="deep_helper")
        method = Function(name="method", nested_functions=[deep_helper])
        inner_method = Function(name="inner_method")
        deepest = Class(name="Deepest")
        inner = Class(name="Inner", methods=[inner_method], inner_classes=[deepest])
        outer_cls = Class(name="Outer", methods=[method], inner_classes=[inner])
        return Module(name="m", functions=[outer], classes=[outer_cls])

    def test_tree_shape(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric()])

        outer, outer_cls = engine.get_entities_from_module(self._module())

        assert (outer.name, outer.entity_type) == ("outer", "function")
        assert [(c.name, c.entity_type) for c in outer.children] == [
            ("helper", "function"),
            ("LocalClass", "class"),
        ]
        assert [(c.name, c.entity_type) for c in outer.children[1].children] == [
            ("local_method", "method"),
        ]
        assert [(c.name, c.entity_type) for c in outer_cls.children] == [
            ("method", "method"),
            ("Inner", "class"),
        ]
        method, inner = outer_cls.children
        assert [(c.name, c.entity_type) for c in method.children] == [("deep_helper", "function")]
        assert [(c.name, c.entity_type) for c in inner.children] == [
            ("inner_method", "method"),
            ("Deepest", "class"),
        ]

    def test_every_nested_entity_gets_metrics(self):
        engine = MetricsEngine(specific_metrics=[ConstantMetric(value=3.0)])

        results = engine.get_entities_from_module(self._module())

        walked = [entity for result in results for entity in result.walk()]
        assert [entity.name for entity in walked] == [
            "outer",
            "helper",
            "LocalClass",
            "local_method",
            "Outer",
            "method",
            "deep_helper",
            "Inner",
            "inner_method",
            "Deepest",
        ]
        functions = [e for e in walked if e.entity_type in ("function", "method")]
        assert all(e.metrics.metrics == {"constant_metric": 3.0} for e in functions)
