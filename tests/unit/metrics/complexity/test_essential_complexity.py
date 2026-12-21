"""Tests de la complejidad esencial ``ev(G)`` de McCabe (reducción del CFG).

Cubren la construcción del grafo de flujo de control (incluida la semántica de
``try``/``finally``), la reducción de estructuras propias, los invariantes
matemáticos (``1 <= ev(G) <= v(G)``, CFG isomorfos con el mismo valor) y la
agregación por clase.
"""

import textwrap
import time
from pathlib import Path

import astroid
import pytest

import pypex
from pypex.metrics.base import InvalidEntityError
from pypex.metrics.complexity.cyclomatic import CyclomaticComplexity
from pypex.metrics.complexity.essential_complexity import (
    ENTRY,
    EXIT,
    ControlFlowGraph,
    EssentialComplexityMetric,
    build_cfg,
    essential_complexity,
)
from pypex.parser.code_entities import Class, DecoratorEntity, Function
from tests.unit.metrics.test_utils import AssertionHelpers, TestEntityFactory


def _node(code: str) -> astroid.nodes.NodeNG:
    """Nodo de la última función (o lambda) de ``code``."""
    module = astroid.parse(textwrap.dedent(code))
    nodes = list(module.nodes_of_class((astroid.nodes.FunctionDef, astroid.nodes.Lambda)))
    return [n for n in nodes if n.parent is module or isinstance(n, astroid.nodes.Lambda)][-1]


def _function(code: str) -> Function:
    node = _node(code)
    return Function(name=getattr(node, "name", "<lambda>"), astroid_node=node)


def _ev(code: str) -> float:
    return EssentialComplexityMetric().calculate_function(_function(code))


def _v(code: str) -> float:
    return CyclomaticComplexity().calculate_function(_function(code))


def _loop_with_exits(exits: int, name: str = "f") -> Function:
    """Bucle con ``exits`` returns que salen desde una rama de su cuerpo (ev = exits + 2)."""
    body = "".join(f"        if x == {i}:\n            return {i}\n" for i in range(exits))
    code = f"def {name}(self, xs):\n    for x in xs:\n{body}        g(x)\n    return None\n"
    return TestEntityFactory.create_function_from_code(code, name)


def _class_with(exits_per_method: list[int]) -> Class:
    cls = Class(name="C")
    cls.methods = [
        _loop_with_exits(exits, f"m{index}") for index, exits in enumerate(exits_per_method)
    ]
    return cls


def _live_labels(graph: ControlFlowGraph) -> list[str]:
    return [graph.labels[node] for node in graph.successors]


def _path_labels(graph: ControlFlowGraph, start: int) -> list[str]:
    """Etiquetas del camino lineal que sale de ``start`` hasta EXIT o una bifurcación."""
    labels = []
    node = start
    while node != EXIT and len(graph.successors[node]) == 1:
        (node,) = graph.successors[node]
        labels.append(graph.labels[node])
    return labels


class TestMetricIdentity:
    def setup_method(self):
        self.metric = EssentialComplexityMetric()

    def test_name_and_description(self):
        assert self.metric.name == "essential_complexity"
        description = self.metric.description.lower()
        assert "irreducible" in description
        assert "complejidad" in description
        assert "flujo" in description

    def test_docstring_describes_cfg_reduction(self):
        doc = EssentialComplexityMetric.__doc__ or ""
        assert "ev(G) = v(G') = E' - N' + 2" in doc
        assert "finally" in doc
        assert "1 <= ev(G) <= v(G)" in doc

    def test_thresholds(self):
        thresholds = self.metric.get_thresholds()
        assert thresholds == {"low": 2.0, "medium": 4.0, "high": 7.0}

    def test_interpretation_uses_strict_thresholds(self):
        assert self.metric.interpret(1.0) == "Baja"
        assert self.metric.interpret(3.0) == "Media"
        assert self.metric.interpret(6.0) == "Alta"
        assert self.metric.interpret(7.0) == "Muy Alta"

    def test_module_and_project_are_not_supported(self):
        factory = TestEntityFactory()
        assert self.metric.calculate_module(factory.create_module_with_entities("m")) is None
        assert self.metric.calculate_project(factory.create_project_with_modules("p")) is None

    def test_generic_calculate_rejects_invalid_entities(self):
        with pytest.raises(InvalidEntityError):
            self.metric.calculate({"type": "unknown"})  # type: ignore[arg-type]


class TestRequiredInvariants:
    """Casos concretos exigidos por la definición de McCabe."""

    def test_lone_raise_is_structured(self):
        code = "def f():\n    raise ValueError('x')\n"
        assert _v(code) == 1.0
        assert _ev(code) == 1.0

    def test_isomorphic_if_else_and_early_return(self):
        with_else = "def f(x):\n    if x > 0:\n        return x * 2\n    else:\n        return 0\n"
        early = "def f(x):\n    if x > 0:\n        return x * 2\n    return 0\n"
        assert _ev(with_else) == _ev(early) == 1.0

    def test_return_in_try_finally(self):
        code = "def f(x):\n    try:\n        return x\n    finally:\n        pass\n"
        assert _v(code) == 1.0
        assert _ev(code) == 1.0

    @pytest.mark.parametrize(
        "code",
        [
            """
            def f(items):
                for x in items:
                    if x is None:
                        break
                    if x < 0:
                        continue
                    process(x)
                return items
            """,
            """
            def f(items):
                for x in items:
                    if x:
                        return x
                return None
            """,
            """
            def f(x):
                while x:
                    if x > 10:
                        break
                    x -= 1
                print(x)
            """,
        ],
    )
    def test_abnormal_loop_exits_are_unstructured(self, code):
        assert 1.0 < _ev(code) <= _v(code)

    def test_structured_code_has_minimum_value(self):
        code = """
        def f(items, limit):
            total = 0
            if limit > 0:
                for item in items:
                    total += item
            while total > limit:
                total -= 1
            with open("f") as handle:
                handle.write(str(total))
            try:
                g()
            except ValueError:
                h()
            else:
                k()
            finally:
                cleanup()
            match total:
                case 1:
                    pass
                case _:
                    pass
            return total
        """
        assert _ev(code) == 1.0
        assert _v(code) > 1.0


class TestCFGConstruction:
    def test_entry_and_exit_nodes(self):
        graph = build_cfg(_node("def f():\n    pass\n"))
        assert graph.labels[ENTRY] == "ENTRY"
        assert graph.labels[EXIT] == "EXIT"
        assert graph.successors[EXIT] == set()
        assert graph.cyclomatic_number() == 1

    def test_return_in_try_executes_finally_before_exit(self):
        graph = build_cfg(
            _node("def f(x):\n    try:\n        return x\n    finally:\n        log()\n")
        )
        (return_node,) = [n for n in graph.successors if graph.labels[n] == "return"]
        assert graph.successors[return_node] != {EXIT}
        assert _path_labels(graph, return_node)[0] == "finally-pass"

    def test_break_and_continue_in_try_execute_finally(self):
        code = """
        def f(xs):
            for x in xs:
                try:
                    if x:
                        break
                    continue
                finally:
                    log()
        """
        graph = build_cfg(_node(code))
        for label in ("break", "continue"):
            (jump,) = [n for n in graph.successors if graph.labels[n] == label]
            assert _path_labels(graph, jump)[0] == "finally-pass"

    def test_return_in_finally_overrides_pending_jumps(self):
        code = """
        def f(xs):
            for x in xs:
                try:
                    break
                finally:
                    return x
            empty()
        """
        graph = build_cfg(_node(code))
        # El return del finally sustituye al break: break → finally → return → EXIT
        (break_node,) = [n for n in graph.successors if graph.labels[n] == "break"]
        assert _path_labels(graph, break_node) == ["finally", "return", "EXIT"]
        assert "finally-pass" not in _live_labels(graph)
        assert _ev(code) == 1.0

    def test_break_in_finally_overrides_return(self):
        code = """
        def f(xs):
            for x in xs:
                try:
                    return x
                finally:
                    break
            after()
        """
        graph = build_cfg(_node(code))
        # El return nunca llega a EXIT sin pasar por el break del finally
        assert "Expr" in _live_labels(graph)
        assert _ev(code) == 1.0

    def test_raise_in_try_goes_to_its_handlers(self):
        code = """
        def f(x):
            try:
                if x:
                    raise ValueError
                g()
            except ValueError:
                pass
        """
        graph = build_cfg(_node(code))
        (raise_node,) = [n for n in graph.successors if graph.labels[n] == "raise"]
        (target,) = graph.successors[raise_node]
        assert graph.labels[target] == "dispatch"

    def test_raise_in_handler_propagates_outside(self):
        code = """
        def f():
            try:
                g()
            except ValueError:
                raise
        """
        graph = build_cfg(_node(code))
        (raise_node,) = [n for n in graph.successors if graph.labels[n] == "raise"]
        assert graph.successors[raise_node] == {EXIT}

    def test_dead_code_is_pruned(self):
        code = """
        def f(xs):
            return 1
            for x in xs:
                if x:
                    break
        """
        graph = build_cfg(_node(code))
        assert "for" not in _live_labels(graph)
        assert _ev(code) == 1.0

    def test_loop_else_runs_only_when_exhausted(self):
        code = """
        def f(xs):
            for x in xs:
                if x:
                    break
            else:
                not_found()
            return x
        """
        # for-else con break: salida del bucle desde una rama (búsqueda clásica)
        assert _ev(code) == 3.0
        assert _v(code) == 3.0

    def test_match_with_irrefutable_case_has_no_fallthrough(self):
        code = """
        def f(c):
            match c:
                case 1:
                    return 1
                case _:
                    return 0
        """
        graph = build_cfg(_node(code))
        assert graph.cyclomatic_number() == 2
        assert _ev(code) == 1.0

    def test_match_guard_is_a_decision(self):
        code = """
        def f(c):
            match c:
                case x if x > 0:
                    return 1
            return 0
        """
        assert build_cfg(_node(code)).cyclomatic_number() == 2
        assert _ev(code) == 1.0

    def test_nested_definitions_are_ignored(self):
        code = """
        def outer():
            def inner(xs):
                for x in xs:
                    if x:
                        break
                raise ValueError
            class Local:
                pass
            return inner
        """
        assert _ev(code) == 1.0

    def test_yield_does_not_break_structure(self):
        code = """
        def gen(items):
            for item in items:
                yield item
            yield from items
            x = yield
        """
        assert _ev(code) == 1.0

    def test_lambda(self):
        assert _ev("f = lambda x: x if x else -x") == 1.0

    def test_node_without_body(self):
        func = TestEntityFactory.create_simple_function("f")
        func.astroid_node = type("MockNode", (), {})()
        assert EssentialComplexityMetric().calculate_function(func) == 1.0

    def test_function_without_ast(self):
        assert EssentialComplexityMetric().calculate_function(Function(name="f")) == 1.0


class TestReduction:
    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            # Guardas que lanzan o retornan: cadena if/elif estructurada
            (
                "def f(x):\n"
                + "".join(f"    if x == {i}:\n        raise ValueError({i})\n" for i in range(5))
                + "    return x\n",
                1.0,
            ),
            # El cuerpo siempre retorna: no hay arista de vuelta, el bucle es una decisión
            ("def f(xs):\n    for x in xs:\n        return x\n", 1.0),
            # continue que equivale a un if-else dentro del bucle
            (
                "def f(xs):\n    for x in xs:\n        if x:\n            continue\n        g(x)\n",
                1.0,
            ),
            # return dentro de with: estructurado
            ("def f(p):\n    with open(p) as h:\n        return h.read()\n", 1.0),
            # try/except con returns: decisión entre dos salidas
            ("def f():\n    try:\n        return g()\n    except E:\n        return None\n", 1.0),
            # Salir del while desde una rama de su cuerpo
            ("def f(x):\n    while x:\n        if x:\n            return 1\n", 3.0),
            # raise capturado por su propio try: salto entre ramas
            (
                "def f(x):\n    try:\n        if x:\n            raise E\n        g()\n"
                "    except E:\n        pass\n",
                3.0,
            ),
        ],
    )
    def test_values(self, code, expected):
        assert _ev(code) == expected

    @pytest.mark.parametrize("exits", [1, 2, 3, 5, 8])
    def test_each_loop_exit_adds_one(self, exits):
        func = _loop_with_exits(exits)
        assert EssentialComplexityMetric().calculate_function(func) == exits + 2

    def test_nested_loops_with_breaks(self):
        code = """
        def f(matrix):
            found = False
            for row in matrix:
                for value in row:
                    if value < 0:
                        continue
                    if value == 42:
                        found = True
                        break
                if found:
                    break
            return found
        """
        assert 3.0 <= _ev(code) <= _v(code)

    def test_many_structured_branches_keep_minimum(self):
        branches = "".join(f"    if a == {i}:\n        b += {i}\n" for i in range(50))
        code = f"def f(a, b):\n{branches}    return b\n"
        assert _v(code) == 51.0
        assert _ev(code) == 1.0

    def test_performance_with_large_unstructured_function(self):
        func = _loop_with_exits(400)
        start = time.perf_counter()
        result = EssentialComplexityMetric().calculate_function(func)
        assert time.perf_counter() - start < 2.0
        assert result == 402.0


# Fragmentos variados para comprobar los invariantes sobre muchos CFG distintos
_SNIPPETS = [
    "def f():\n    pass\n",
    "def f():\n    raise ValueError('x')\n",
    "def f(x):\n    return x if x else -x\n",
    "def f(xs):\n    return [x for x in xs if x and x > 0]\n",
    "def f(x):\n    while True:\n        if x:\n            break\n        x += 1\n    return x\n",
    "def f(x):\n    while x:\n        x -= 1\n    else:\n        g()\n",
    "def f(xs):\n    for x in xs:\n        try:\n            g(x)\n        except E:\n            continue\n"
    "        finally:\n            h()\n",
    "def f(xs):\n    for x in xs:\n        try:\n            return x\n        finally:\n"
    "            if x:\n                break\n    return None\n",
    "def f(x):\n    try:\n        try:\n            return g(x)\n        finally:\n            a()\n"
    "    except E:\n        raise\n    finally:\n        b()\n",
    "def f(x):\n    try:\n        pass\n    finally:\n        return x\n",
    "def f(x):\n    try:\n        g()\n    except* E:\n        h()\n    except* F:\n        raise\n",
    "def f(c):\n    match c:\n        case 1 | 2:\n            return 1\n        case [a, *b] if a:\n"
    "            pass\n        case {'k': v}:\n            return v\n    return 0\n",
    "async def f(xs):\n    async for x in xs:\n        async with x as y:\n            if y:\n"
    "                continue\n            await y\n",
    "def f(xs):\n    for x in xs:\n        for y in x:\n            if y:\n                break\n"
    "        else:\n            continue\n        break\n",
    "def f(x):\n    if x:\n        return 1\n    elif x is None:\n        raise ValueError\n"
    "    else:\n        while x:\n            x -= 1\n            if x == 3:\n                return x\n",
]


class TestMathematicalInvariants:
    @pytest.mark.parametrize("code", _SNIPPETS)
    def test_bounds_on_snippets(self, code):
        ev, v = _ev(code), _v(code)
        assert 1.0 <= ev <= v

    @pytest.mark.parametrize("code", _SNIPPETS)
    def test_cfg_never_exceeds_cyclomatic(self, code):
        node = _node(code)
        assert build_cfg(node).cyclomatic_number() <= _v(code)
        assert essential_complexity(node) <= build_cfg(node).cyclomatic_number()

    def test_bounds_on_every_function_of_pypex(self):
        metric = EssentialComplexityMetric()
        cyclomatic = CyclomaticComplexity()
        checked = 0
        for path in Path(pypex.__file__).parent.rglob("*.py"):
            module = astroid.parse(path.read_text(encoding="utf-8"), path=str(path))
            for node in module.nodes_of_class((astroid.nodes.FunctionDef, astroid.nodes.Lambda)):
                function = Function(name=getattr(node, "name", "<lambda>"), astroid_node=node)
                ev = metric.calculate_function(function)
                v = cyclomatic.calculate_function(function)
                assert 1.0 <= ev <= v, f"{path}:{node.lineno} ev={ev} v={v}"
                checked += 1
        assert checked > 500


class TestClassAggregation:
    def setup_method(self):
        self.metric = EssentialComplexityMetric()
        self.assertions = AssertionHelpers()

    def test_empty_class(self):
        result = self.metric.calculate_class(Class(name="Empty"))
        self.assertions.assert_metric_result_structure(
            result, ["average", "max", "min", "method_count", "high_essential_methods"]
        )
        assert set(result.values()) == {0.0}

    def test_statistics(self):
        result = self.metric.calculate_class(_class_with([0, 1, 3]))  # ev 1, 3, 5
        assert result["average"] == 3.0
        assert result["max"] == 5.0
        assert result["min"] == 1.0
        assert result["method_count"] == 3.0
        assert result["high_essential_methods"] == 1.0  # >= medium (4)

    @pytest.mark.parametrize(
        ("exits", "expected_high"),
        [([0, 1, 1], 0), ([2, 3, 0], 2), ([5, 7, 9], 3)],
    )
    def test_high_essential_methods(self, exits, expected_high):
        assert self.metric.calculate_class(_class_with(exits))["high_essential_methods"] == (
            expected_high
        )

    def test_aggregated_value_is_worst_method(self):
        assert self.metric.get_aggregated_value(_class_with([0, 2, 4])) == 6.0

    def test_overload_stubs_are_excluded(self):
        cls = _class_with([3])
        stub = TestEntityFactory.create_function_from_code(
            "def m0(self, x: int) -> int: ...\n", "m0"
        )
        stub.decorators = [DecoratorEntity(name="overload", qualified_name="typing.overload")]
        cls.methods.insert(0, stub)
        result = self.metric.calculate_class(cls)
        assert result["method_count"] == 1.0
        assert result["min"] == 5.0

    def test_only_overload_stubs_gives_empty_statistics(self):
        cls = Class(name="C")
        stub = Function(name="m", decorators=[DecoratorEntity(name="overload")])
        cls.methods = [stub]
        assert set(self.metric.calculate_class(cls).values()) == {0.0}

    def test_methods_without_ast(self):
        cls = Class(name="C")
        cls.methods = [Function(name="a"), Function(name="b")]
        result = self.metric.calculate_class(cls)
        assert result["average"] == result["max"] == 1.0
        assert result["method_count"] == 2.0
