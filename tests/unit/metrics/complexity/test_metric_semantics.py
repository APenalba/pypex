"""Regresiones de semántica y contrato de las métricas de complejidad.

Cada clase cubre un defecto concreto: comprensiones y patrones ``|`` en la
ciclomática, comprensiones, lambdas y recursión en la cognitiva, operadores que
faltaban en Halstead, generadores dentro de lambdas, profundidad de comprensiones
hermanas, guardas de ``case`` en el anidamiento y exclusión de stubs ``@overload``
en todas las estadísticas de clase.
"""

import textwrap

import astroid
import pytest

from pypex.metrics.complexity.abc_metric import ABCMetric
from pypex.metrics.complexity.cognitive import CognitiveComplexity
from pypex.metrics.complexity.comprehension_complexity import ComprehensionComplexityMetric
from pypex.metrics.complexity.cyclomatic import CyclomaticComplexity
from pypex.metrics.complexity.essential_complexity import EssentialComplexityMetric
from pypex.metrics.complexity.exception_handling_complexity import (
    ExceptionHandlingComplexityMetric,
)
from pypex.metrics.complexity.generator_complexity import GeneratorComplexityMetric
from pypex.metrics.complexity.halstead import HalsteadMetric
from pypex.metrics.complexity.logical_complexity import LogicalComplexityMetric
from pypex.metrics.complexity.nested_comprehension_depth import NestedComprehensionDepthMetric
from pypex.metrics.complexity.nesting_depth import NestingDepth
from pypex.parser.code_entities import Class, DecoratorEntity, Function, Module, Project


def _function(code: str, name: str | None = None) -> Function:
    """Función (o método) con el nodo de la definición ``name`` (o la última de nivel superior)."""
    module = astroid.parse(textwrap.dedent(code))
    if name is None:
        node = [n for n in module.body if isinstance(n, astroid.nodes.FunctionDef)][-1]
    else:
        node = next(n for n in module.nodes_of_class(astroid.nodes.FunctionDef) if n.name == name)
    return Function(name=node.name, astroid_node=node)


def _halstead_counts(code: str) -> tuple[dict[str, int], dict[str, int]]:
    node = _function(code).astroid_node
    return HalsteadMetric()._extract_operators_and_operands_from_ast(node)


def _overload_stub(name: str) -> Function:
    stub = _function(f"def {name}(self, x: int) -> int: ...\n")
    stub.decorators = [DecoratorEntity(name="overload", qualified_name="typing.overload")]
    return stub


# --------------------------------------------------------------------------- ciclomática
class TestCyclomaticComprehensions:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("[x for x in items]", 2.0),
            ("{x for x in items}", 2.0),
            ("{x: x for x in items}", 2.0),
            ("sum(x for x in items)", 2.0),
            ("[x async for x in items]", 2.0),
            ("[x for x in items if x]", 3.0),
            ("[y for x in items for y in x]", 3.0),
            ("[[y for y in x] for x in items]", 3.0),
        ],
    )
    def test_each_generator_is_a_loop(self, expression, expected):
        code = f"async def f(items):\n    return {expression}\n"
        assert CyclomaticComplexity().calculate_function(_function(code)) == expected

    def test_comprehension_equals_equivalent_loop(self):
        comprehension = "def f(items):\n    return [g(x) for x in items if x]\n"
        loop = (
            "def f(items):\n    out = []\n    for x in items:\n        if x:\n"
            "            out.append(g(x))\n    return out\n"
        )
        metric = CyclomaticComplexity()
        assert metric.calculate_function(_function(comprehension)) == metric.calculate_function(
            _function(loop)
        )


class TestCyclomaticMatchOr:
    @pytest.mark.parametrize(
        ("pattern", "expected"),
        [
            ("1", 2.0),
            ("1 | 2", 3.0),
            ("1 | 2 | 3", 4.0),
            ("[1 | 2, y]", 3.0),
            ("(1 | 2) as n", 3.0),
            ("_", 1.0),
            ("x", 1.0),
            ("1 | _", 1.0),
        ],
    )
    def test_alternatives(self, pattern, expected):
        code = f"def f(c):\n    match c:\n        case {pattern}:\n            pass\n"
        assert CyclomaticComplexity().calculate_function(_function(code)) == expected

    def test_guard_still_counts_on_irrefutable_pattern(self):
        code = "def f(c):\n    match c:\n        case x if x:\n            pass\n"
        assert CyclomaticComplexity().calculate_function(_function(code)) == 2.0

    def test_match_or_equals_boolean_or(self):
        match_code = "def f(c):\n    match c:\n        case 1 | 2 | 3:\n            g()\n"
        if_code = "def f(c):\n    if c == 1 or c == 2 or c == 3:\n        g()\n"
        metric = CyclomaticComplexity()
        assert metric.calculate_function(_function(match_code)) == metric.calculate_function(
            _function(if_code)
        )


class TestCyclomaticDocstring:
    def test_does_not_claim_module_or_project_support(self):
        doc = CyclomaticComplexity.__doc__ or ""
        assert "✅ MÓDULOS" not in doc
        assert "✅ PROYECTOS" not in doc
        metric = CyclomaticComplexity()
        assert metric.calculate_module(Module(name="m")) is None
        assert metric.calculate_project(Project(name="p")) is None

    def test_interpretation_matches_strict_thresholds(self):
        doc = CyclomaticComplexity.__doc__ or ""
        assert "1-9" in doc
        assert "1-10" not in doc
        metric = CyclomaticComplexity()
        assert metric.interpret(9.0) == "Baja"
        assert metric.interpret(10.0) == "Media"


# ---------------------------------------------------------------------------- cognitiva
def _cognitive(code: str, name: str | None = None) -> float:
    return CognitiveComplexity().calculate_function(_function(code, name))


class TestCognitiveComprehensions:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("[x for x in xs]", 1.0),
            ("[x for x in xs if x]", 3.0),  # for (1) + if anidado (1 + 1)
            ("[y for x in xs if x for y in x]", 6.0),  # 1 + 2 + 3
            ("[y for x in xs for y in x if y]", 6.0),
            ("{k: v for k, v in xs if k and v}", 4.0),  # for + if (2) + and (1)
            ("[[y for y in x] for x in xs]", 3.0),  # for (1) + comprensión del elemento (2)
            ("[x for x in [y for y in xs]]", 2.0),  # el iterable se evalúa a nivel 0
        ],
    )
    def test_values(self, expression, expected):
        assert _cognitive(f"def f(xs):\n    return {expression}\n") == expected

    def test_complex_comprehension_is_not_zero(self):
        code = "def f(m):\n    return [c for row in m if row for c in row if c > 0]\n"
        assert _cognitive(code) > 0.0

    def test_comprehension_equals_desugared_loops(self):
        comprehension = "def f(xs):\n    return [y for x in xs if x for y in x]\n"
        loops = (
            "def f(xs):\n    out = []\n    for x in xs:\n        if x:\n"
            "            for y in x:\n                out.append(y)\n    return out\n"
        )
        assert _cognitive(comprehension) == _cognitive(loops)

    def test_comprehension_inherits_nesting(self):
        code = "def f(a, xs):\n    if a:\n        return [x for x in xs if x]\n"
        # if (1) + for a nivel 1 (2) + filtro a nivel 2 (3)
        assert _cognitive(code) == 6.0


class TestCognitiveLambdaDefaults:
    def test_default_values_are_inspected(self):
        code = "def f(a, b, c):\n    g = lambda x=(a if b else c): x\n"
        assert _cognitive(code) == 1.0

    def test_keyword_only_defaults_are_inspected(self):
        code = "def f(a, b, c):\n    g = lambda *, k=(a and b or c): k\n"
        assert _cognitive(code) == 2.0

    def test_defaults_are_not_nested_but_body_is(self):
        code = "def f(a, b):\n    g = lambda x=(a if b else 0): (x if a else b)\n"
        # default a nivel 0 (1) + cuerpo a nivel 1 (2)
        assert _cognitive(code) == 3.0


class TestCognitiveRecursion:
    CODE = """
    import os

    class Walker:
        if os.name == "nt":
            def walk(self, n):
                return self.walk(n - 1)
        else:
            def walk(self, n):
                return Walker.walk(self, n - 1)
        try:
            def visit(cls, n):
                return cls.visit(n)
        except ImportError:
            pass

        if True:
            def not_recursive(self, n):
                return not_recursive(n)
    """

    def test_methods_in_if_blocks(self):
        module = astroid.parse(textwrap.dedent(self.CODE))
        walks = [n for n in module.nodes_of_class(astroid.nodes.FunctionDef) if n.name == "walk"]
        metric = CognitiveComplexity()
        for node in walks:
            assert metric.calculate_function(Function(name="walk", astroid_node=node)) == 1.0

    def test_method_in_try_block(self):
        assert _cognitive(self.CODE, "visit") == 1.0

    def test_bare_name_call_in_method_is_not_recursion(self):
        # El ámbito de clase no es visible desde el método
        assert _cognitive(self.CODE, "not_recursive") == 0.0

    def test_top_level_function_still_detected(self):
        assert _cognitive("def f(n):\n    return f(n - 1)\n") == 1.0


class TestCognitiveClass:
    def test_empty_class_returns_zeros(self):
        result = CognitiveComplexity().calculate_class(Class(name="Empty"))
        assert result == {
            "average": 0.0,
            "max": 0.0,
            "min": 0.0,
            "method_count": 0.0,
            "high_complexity_methods": 0.0,
        }

    def test_class_with_only_overloads_returns_zeros(self):
        cls = Class(name="C", methods=[_overload_stub("m"), _overload_stub("m")])
        result = CognitiveComplexity().calculate_class(cls)
        assert result is not None
        assert set(result.values()) == {0.0}


# ----------------------------------------------------------------------------- Halstead
class TestHalsteadOperators:
    @pytest.mark.parametrize(
        ("body", "operator", "count"),
        [
            ("pass", "pass", 1),
            ("import os", "import", 1),
            ("from os import path", "from", 1),
            ("import os as o", "as", 1),
            ("g = lambda: 0", "lambda", 1),
            ("type Alias = list[int]", "type", 1),
            ("x[1:2]", ":", 1),
            ("x[::2]", ":", 2),
            ("global g", "global", 1),
            ("f(*x)", "*", 1),
            ("a, *b = x", "*", 1),
            ("f(**x)", "**", 1),
            ("a = b = c = 1", "=", 3),
            ("f(k=1, j=2)", "=", 2),
            ("[q async for q in x]", "async for", 1),
            ("[q for q in x]", "for", 1),
        ],
    )
    def test_operator_counts(self, body, operator, count):
        operators, _ = _halstead_counts(f"async def f(x):\n    {body}\n")
        assert operators.get(operator) == count

    def test_nonlocal(self):
        code = "def outer():\n    n = 0\n    def f():\n        nonlocal n\n    return f\n"
        node = _function(code, "f").astroid_node
        operators, operands = HalsteadMetric()._extract_operators_and_operands_from_ast(node)
        assert operators == {"nonlocal": 1}
        assert operands == {"n": 1}

    def test_sync_and_async_comprehensions_are_distinct(self):
        operators, _ = _halstead_counts(
            "async def f(x):\n    a = [q for q in x]\n    b = [q async for q in x]\n"
        )
        assert operators["for"] == 1
        assert operators["async for"] == 1

    def test_import_operands(self):
        _, operands = _halstead_counts("def f():\n    from ..pkg import mod as alias\n")
        assert operands == {"..pkg": 1, "mod": 1, "alias": 1}

    def test_keyword_argument_name_is_an_operand(self):
        operators, operands = _halstead_counts("def f(g):\n    g(key=1)\n")
        assert operators["="] == 1
        assert operands["key"] == 1


# -------------------------------------------------------------------------- generadores
class TestGeneratorLambda:
    def test_yield_inside_lambda_belongs_to_the_lambda(self):
        code = "def f():\n    return lambda: (yield 1)\n"
        assert GeneratorComplexityMetric().calculate_function(_function(code)) == 0.0

    def test_own_yields_still_count(self):
        code = "def f():\n    yield 1\n    g = lambda: (yield 2)\n    yield from g()\n"
        assert GeneratorComplexityMetric().calculate_function(_function(code)) == 2.0

    def test_lambda_entity_itself_is_a_generator(self):
        node = astroid.extract_node("lambda: (yield 1)")
        function = Function(name="<lambda>", astroid_node=node)
        assert GeneratorComplexityMetric().calculate_function(function) == 1.0


# ----------------------------------------------------------------------- comprensiones
class TestNestedComprehensionDepth:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("[(x, y) for x in [a for a in data] for y in items]", 2.0),
            ("[(x, y) for x in data for y in items]", 1.0),
            ("[x for x in data if any(c for c in x)]", 2.0),
            ("[[[z for z in y] for y in x] for x in data]", 3.0),
        ],
    )
    def test_sibling_generators_share_depth(self, expression, expected):
        code = f"def f(data, items):\n    return {expression}\n"
        assert NestedComprehensionDepthMetric().calculate_function(_function(code)) == expected


class TestComprehensionClassPresence:
    def test_simple_comprehension_counts_as_present(self):
        simple = _function("def simple(self, items):\n    return [x for x in items]\n")
        plain = _function("def plain(self, items):\n    return list(items)\n")
        nested_only = _function(
            "def nested_only(self, items):\n    def g():\n        return [x for x in items]\n"
            "    return g\n"
        )
        cls = Class(name="C", methods=[simple, plain, nested_only])
        metric = ComprehensionComplexityMetric()

        result = metric.calculate_class(cls)

        assert metric.calculate_function(simple) == 0.0
        assert result["methods_with_comprehensions"] == 1.0
        assert result["method_count"] == 3.0


# ---------------------------------------------------------------------------- nesting
class TestNestingMatchGuard:
    def test_guard_is_part_of_case_header(self):
        guarded = (
            "def f(c):\n    match c:\n        case x if any(y for y in x):\n            pass\n"
        )
        equivalent_if = "def f(c):\n    if any(y for y in c):\n        pass\n"
        metric = NestingDepth()
        assert metric.calculate_function(_function(guarded)) == 1.0
        assert metric.calculate_function(_function(equivalent_if)) == 1.0

    def test_pattern_is_part_of_case_header(self):
        code = "def f(c):\n    match c:\n        case [x, y]:\n            pass\n"
        assert NestingDepth().calculate_function(_function(code)) == 1.0

    def test_case_body_is_nested(self):
        code = (
            "def f(c):\n    match c:\n        case x if x:\n            if x > 1:\n"
            "                pass\n"
        )
        assert NestingDepth().calculate_function(_function(code)) == 2.0


# ----------------------------------------------------------------- @overload en clases
_IMPLEMENTATION = """
def m(self, items):
    total = 0
    for item in items:
        try:
            if item and item > 0 or item is None:
                total += sum(x for x in [y for y in item] if x)
                for i in item:
                    if i:
                        return i
        except ValueError:
            yield total
    return total
"""

_CLASS_METRICS = [
    CyclomaticComplexity,
    CognitiveComplexity,
    EssentialComplexityMetric,
    HalsteadMetric,
    ABCMetric,
    GeneratorComplexityMetric,
    NestedComprehensionDepthMetric,
    ComprehensionComplexityMetric,
    NestingDepth,
    LogicalComplexityMetric,
    ExceptionHandlingComplexityMetric,
]


@pytest.mark.parametrize("metric_class", _CLASS_METRICS)
class TestOverloadStubsExcluded:
    def test_stubs_do_not_change_class_statistics(self, metric_class):
        metric = metric_class()
        implementation = _function(_IMPLEMENTATION)
        with_stubs = Class(
            name="C", methods=[_overload_stub("m"), _overload_stub("m"), implementation]
        )
        without_stubs = Class(name="C", methods=[implementation])

        assert metric.calculate_class(with_stubs) == metric.calculate_class(without_stubs)

    def test_only_stubs_equals_empty_class(self, metric_class):
        metric = metric_class()
        only_stubs = Class(name="C", methods=[_overload_stub("m")])

        assert metric.calculate_class(only_stubs) == metric.calculate_class(Class(name="C"))

    def test_class_result_is_never_none(self, metric_class):
        result = metric_class().calculate_class(Class(name="C"))
        assert isinstance(result, dict)
        assert all(value == 0.0 for value in result.values())


# ------------------------------------------------------------- umbrales en docstrings
@pytest.mark.parametrize(
    ("metric_class", "fragment"),
    [
        (CyclomaticComplexity, "**1-9** (``< low = 10``)"),
        (CognitiveComplexity, "**0-14** (``< low = 15``)"),
        (NestingDepth, "**0-2** (``< low = 3``)"),
        (EssentialComplexityMetric, "``< low = 2``"),
        (GeneratorComplexityMetric, "**1-2** (``< low = 3``)"),
        (NestedComprehensionDepthMetric, "**1** (``< low = 2``)"),
        (ComprehensionComplexityMetric, "**0-1** (``< low = 2``)"),
        (LogicalComplexityMetric, "**1** (``< low = 2``)"),
        (ExceptionHandlingComplexityMetric, "**1-2** (``< low = 3``)"),
    ],
)
def test_docstring_interpretation_matches_thresholds(metric_class, fragment):
    metric = metric_class()
    assert fragment in (metric_class.__doc__ or "")
    low = metric.get_default_thresholds()["low"]
    assert metric.interpret(low - 1) == "Baja"
    assert metric.interpret(low) == "Media"
