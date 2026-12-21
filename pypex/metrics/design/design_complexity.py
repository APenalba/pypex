"""Módulo para calcular la métrica de complejidad de diseño McCabe iv(G)."""

from collections.abc import Sequence
from dataclasses import dataclass

from astroid import nodes

from pypex.metrics._ast_utils import (
    _COMPREHENSION_NODES,
    _NESTED_DEF_NODES,
    is_irrefutable_pattern,
    non_overload_methods,
)
from pypex.metrics.base import BaseMetric
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

_TRY_NODES = (nodes.Try, nodes.TryStar)


@dataclass(frozen=True)
class _Flow:
    """Resumen de salidas posibles de una sentencia o bloque de sentencias."""

    falls_through: bool = True
    func_exit: bool = False  # return o raise
    brk: bool = False  # break (en el bucle más interno)
    cont: bool = False  # continue (en el bucle más interno)


_FALLTHROUGH = _Flow()
_FUNC_EXIT = _Flow(falls_through=False, func_exit=True)
_BREAK = _Flow(falls_through=False, brk=True)
_CONTINUE = _Flow(falls_through=False, cont=True)


@dataclass(frozen=True)
class _Continuation:
    """Llamadas alcanzables tras una sentencia según cómo termine su ejecución."""

    on_fallthrough: bool = False  # saltada por return/raise/break/continue
    on_no_break: bool = False  # saltada por return/raise/break (p. ej. else de bucle)
    on_no_func_exit: bool = False  # saltada solo por return/raise (p. ej. tras un bucle)

    @property
    def any_call(self) -> bool:
        return self.on_fallthrough or self.on_no_break or self.on_no_func_exit


def _seq_flow(first: _Flow, second: _Flow) -> _Flow:
    """Composición secuencial ``first; second``."""
    if not first.falls_through:
        return first
    return _Flow(
        falls_through=second.falls_through,
        func_exit=first.func_exit or second.func_exit,
        brk=first.brk or second.brk,
        cont=first.cont or second.cont,
    )


def _union_flow(left: _Flow, right: _Flow) -> _Flow:
    """Unión de dos ramas alternativas."""
    return _Flow(
        falls_through=left.falls_through or right.falls_through,
        func_exit=left.func_exit or right.func_exit,
        brk=left.brk or right.brk,
        cont=left.cont or right.cont,
    )


def _branches_govern_continuation(branches: tuple[_Flow, ...], cont: _Continuation) -> bool:
    """Indica si elegir entre ``branches`` decide si se ejecuta una llamada en ``cont``."""
    if cont.on_fallthrough and any(b.falls_through for b in branches):
        if any(b.func_exit or b.brk or b.cont for b in branches):
            return True
    if cont.on_no_break and any(b.falls_through or b.cont for b in branches):
        if any(b.func_exit or b.brk for b in branches):
            return True
    if cont.on_no_func_exit and any(b.falls_through or b.brk or b.cont for b in branches):
        if any(b.func_exit for b in branches):
            return True
    return False


def _prepend_to_continuation(
    stmt_flow: _Flow, stmt_has_call: bool, cont: _Continuation
) -> _Continuation:
    """Continuación efectiva justo antes de una sentencia."""
    return _Continuation(
        on_fallthrough=stmt_has_call or (stmt_flow.falls_through and cont.on_fallthrough),
        on_no_break=(stmt_flow.falls_through or stmt_flow.cont) and cont.on_no_break,
        on_no_func_exit=(
            (stmt_flow.falls_through or stmt_flow.brk or stmt_flow.cont) and cont.on_no_func_exit
        ),
    )


def _call_containment(roots: list[nodes.NodeNG]) -> dict[int, bool]:
    """Indica, para cada nodo (por ``id``), si su subárbol contiene una llamada.

    Un único recorrido en postorden (O(N)): cada nodo combina el resultado de sus hijos.
    No se entra en funciones ni clases anidadas (tienen su propio iv(G)); las lambdas
    en línea sí se recorren porque son parte de la expresión.
    """
    contains: dict[int, bool] = {}
    pending: list[tuple[nodes.NodeNG, bool]] = [(root, False) for root in roots]
    while pending:
        node, children_done = pending.pop()
        if isinstance(node, _NESTED_DEF_NODES):
            contains[id(node)] = False
            continue
        children = list(node.get_children())
        if not children_done:
            pending.append((node, True))
            pending.extend((child, False) for child in children)
            continue
        contains[id(node)] = isinstance(node, nodes.Call) or any(
            contains.get(id(child), False) for child in children
        )
    return contains


def _unwind_if_chain(node: nodes.If) -> tuple[list[nodes.If], list[nodes.NodeNG]]:
    """Aplana iterativamente una cadena ``if / elif / ... / else``."""
    branches: list[nodes.If] = []
    current: nodes.If = node
    while True:
        branches.append(current)
        if len(current.orelse) == 1 and isinstance(current.orelse[0], nodes.If):
            current = current.orelse[0]
            continue
        return branches, list(current.orelse)


class _DesignDecisionCounter:
    """Cuenta decisiones que gobiernan llamadas en el cuerpo de una función en O(N)."""

    def __init__(self, contains_call: dict[int, bool]) -> None:
        self._contains = contains_call
        self._flow_cache: dict[int, _Flow] = {}
        self.decisions = 0

    def _has_call(self, node: nodes.NodeNG | None) -> bool:
        return node is not None and self._contains.get(id(node), False)

    def _any_call(self, stmts: Sequence[nodes.NodeNG]) -> bool:
        return any(self._contains.get(id(stmt), False) for stmt in stmts)

    def _block_flow(self, stmts: Sequence[nodes.NodeNG]) -> _Flow:
        flow = _FALLTHROUGH
        for stmt in stmts:
            flow = _seq_flow(flow, self._stmt_flow(stmt))
            if not flow.falls_through:
                break
        return flow

    def _stmt_flow(self, stmt: nodes.NodeNG) -> _Flow:
        cached = self._flow_cache.get(id(stmt))
        if cached is not None:
            return cached
        flow = self._compute_stmt_flow(stmt)
        self._flow_cache[id(stmt)] = flow
        return flow

    def _compute_stmt_flow(self, stmt: nodes.NodeNG) -> _Flow:
        if isinstance(stmt, _NESTED_DEF_NODES):
            return _FALLTHROUGH
        match stmt:
            case nodes.Return() | nodes.Raise():
                return _FUNC_EXIT
            case nodes.Break():
                return _BREAK
            case nodes.Continue():
                return _CONTINUE
            case nodes.If():
                branches, final_orelse = _unwind_if_chain(stmt)
                tail_flow = self._block_flow(final_orelse)
                for branch in reversed(branches):
                    tail_flow = _union_flow(self._block_flow(branch.body), tail_flow)
                    self._flow_cache[id(branch)] = tail_flow
                return tail_flow
            case nodes.For() | nodes.While():  # For incluye AsyncFor
                body_flow = self._block_flow(stmt.body)
                orelse_flow = self._block_flow(stmt.orelse)
                return _Flow(
                    falls_through=body_flow.brk or orelse_flow.falls_through,
                    func_exit=body_flow.func_exit or orelse_flow.func_exit,
                    brk=orelse_flow.brk,
                    cont=orelse_flow.cont,
                )
            case nodes.With():  # With incluye AsyncWith
                return self._block_flow(stmt.body)
            case nodes.Match():
                return self._match_flow(stmt)
            case nodes.Try() | nodes.TryStar():
                return self._try_flow(stmt)
            case _:
                return _FALLTHROUGH

    def _match_flow(self, stmt: nodes.Match) -> _Flow:
        combined: _Flow | None = None
        exhaustive = False
        for case in stmt.cases:
            body_flow = self._block_flow(case.body)
            combined = body_flow if combined is None else _union_flow(combined, body_flow)
            if is_irrefutable_pattern(case.pattern) and case.guard is None:
                exhaustive = True
                break
        if not exhaustive:
            combined = _FALLTHROUGH if combined is None else _union_flow(combined, _FALLTHROUGH)
        return combined or _FALLTHROUGH

    def _try_flow(self, stmt: nodes.Try | nodes.TryStar) -> _Flow:
        normal_flow = _seq_flow(self._block_flow(stmt.body), self._block_flow(stmt.orelse))
        combined = normal_flow
        for handler in stmt.handlers:
            combined = _union_flow(combined, self._block_flow(handler.body))
        if stmt.finalbody:
            final_flow = self._block_flow(stmt.finalbody)
            if not final_flow.falls_through:
                return final_flow
            return _Flow(
                falls_through=combined.falls_through,
                func_exit=combined.func_exit or final_flow.func_exit,
                brk=combined.brk or final_flow.brk,
                cont=combined.cont or final_flow.cont,
            )
        return combined

    def walk_block(self, stmts: Sequence[nodes.NodeNG], cont: _Continuation) -> None:
        """Recorre un bloque de sentencias propagando la continuación hacia atrás."""
        current = cont
        for stmt in reversed(stmts):
            self.walk_stmt(stmt, current)
            current = _prepend_to_continuation(self._stmt_flow(stmt), self._has_call(stmt), current)

    def walk_stmt(self, stmt: nodes.NodeNG, cont: _Continuation) -> None:
        if isinstance(stmt, _NESTED_DEF_NODES):
            return
        match stmt:
            case nodes.If():
                self._walk_if(stmt, cont)
            case nodes.For():  # incluye AsyncFor
                self._walk_for(stmt, cont)
            case nodes.While():
                self._walk_while(stmt, cont)
            case nodes.Try() | nodes.TryStar():
                self._walk_try(stmt, cont)
            case nodes.Match():
                self._walk_match(stmt, cont)
            case nodes.With():  # incluye AsyncWith
                for ctx_expr, optional_vars in stmt.items:
                    self.walk_expr(ctx_expr, governed=False)
                    if optional_vars is not None:
                        self.walk_expr(optional_vars, governed=False)
                self.walk_block(stmt.body, cont)
            case _:
                for child in stmt.get_children():
                    self.walk_expr(child, governed=False)

    def _walk_if(self, node: nodes.If, cont: _Continuation) -> None:
        branches, final_orelse = _unwind_if_chain(node)
        tail_flow = self._block_flow(final_orelse)
        for branch in reversed(branches):
            tail_flow = _union_flow(self._block_flow(branch.body), tail_flow)
            self._flow_cache[id(branch)] = tail_flow

        for branch in branches:
            body_calls = self._any_call(branch.body)
            orelse_calls = self._any_call(branch.orelse)
            body_flow = self._block_flow(branch.body)
            orelse_flow = self._block_flow(branch.orelse)
            governs = (
                body_calls
                or orelse_calls
                or _branches_govern_continuation((body_flow, orelse_flow), cont)
            )
            if governs:
                self.decisions += 1
            self.walk_expr(branch.test, governed=governs)
            self.walk_block(branch.body, cont)
        self.walk_block(final_orelse, cont)

    def _walk_for(self, node: nodes.For, cont: _Continuation) -> None:
        # ``node.iter`` se evalúa una sola vez antes del bucle: una llamada en la cabecera
        # (p. ej. ``for i in range(n):``) no está gobernada por la decisión del bucle.
        body_calls = self._any_call(node.body)
        orelse_calls = self._any_call(node.orelse)
        body_flow = self._block_flow(node.body)
        skips_orelse = orelse_calls and (body_flow.brk or body_flow.func_exit)
        skips_cont = cont.any_call and body_flow.func_exit
        if body_calls or skips_orelse or skips_cont:
            self.decisions += 1

        self.walk_expr(node.iter, governed=False)
        self.walk_expr(node.target, governed=False)
        body_cont = _Continuation(
            on_fallthrough=False,
            on_no_break=orelse_calls,
            on_no_func_exit=cont.any_call,
        )
        self.walk_block(node.body, body_cont)
        self.walk_block(node.orelse, cont)

    def _walk_while(self, node: nodes.While, cont: _Continuation) -> None:
        # En ``while``, la condición se reevalúa en cada iteración: si contiene una llamada,
        # el bucle decide si esa llamada vuelve a ejecutarse.
        test_calls = self._has_call(node.test)
        body_calls = self._any_call(node.body)
        orelse_calls = self._any_call(node.orelse)
        body_flow = self._block_flow(node.body)
        skips_orelse = orelse_calls and (body_flow.brk or body_flow.func_exit)
        skips_cont = cont.any_call and body_flow.func_exit
        governs = test_calls or body_calls or skips_orelse or skips_cont
        if governs:
            self.decisions += 1

        self.walk_expr(node.test, governed=governs)
        body_cont = _Continuation(
            on_fallthrough=False,
            on_no_break=orelse_calls,
            on_no_func_exit=cont.any_call,
        )
        self.walk_block(node.body, body_cont)
        self.walk_block(node.orelse, cont)

    def _walk_try(self, node: nodes.Try | nodes.TryStar, cont: _Continuation) -> None:
        final_flow = self._block_flow(node.finalbody) if node.finalbody else _FALLTHROUGH
        effective_cont = cont if final_flow.falls_through else _Continuation()
        protected_calls = self._any_call(node.body) or self._any_call(node.orelse)
        normal_flow = _seq_flow(self._block_flow(node.body), self._block_flow(node.orelse))

        for handler in node.handlers:
            handler_flow = self._block_flow(handler.body)
            if (
                protected_calls
                or self._has_call(handler)
                or _branches_govern_continuation((normal_flow, handler_flow), effective_cont)
            ):
                self.decisions += 1
            if handler.type is not None:
                self.walk_expr(handler.type, governed=False)
            self.walk_block(handler.body, effective_cont)

        body_cont = _Continuation(
            on_fallthrough=effective_cont.on_fallthrough or self._any_call(node.orelse),
            on_no_break=effective_cont.on_no_break,
            on_no_func_exit=effective_cont.on_no_func_exit,
        )
        self.walk_block(node.body, body_cont)
        self.walk_block(node.orelse, effective_cont)
        self.walk_block(node.finalbody, cont)

    def _walk_match(self, node: nodes.Match, cont: _Continuation) -> None:
        self.walk_expr(node.subject, governed=False)
        tail_calls = False
        tail_flow = _FALLTHROUGH

        # Los ``case`` se evalúan en orden como una cadena ``if/elif/else``: un caso
        # anterior decide si se ejecutan los siguientes (incluido ``case _``).
        for case in reversed(node.cases):
            irrefutable = is_irrefutable_pattern(case.pattern)
            body_calls = self._any_call(case.body)
            guard_calls = self._has_call(case.guard)
            body_flow = self._block_flow(case.body)
            governs_tail_or_cont = (
                body_calls
                or tail_calls
                or _branches_govern_continuation((body_flow, tail_flow), cont)
            )

            if not irrefutable and (governs_tail_or_cont or guard_calls):
                self.decisions += 1

            if case.guard is not None:
                if governs_tail_or_cont:
                    self.decisions += 1
                self.walk_expr(case.guard, governed=governs_tail_or_cont)

            self.walk_block(case.body, cont)

            if irrefutable and case.guard is None:
                tail_calls = body_calls
                tail_flow = body_flow
            else:
                tail_calls = body_calls or guard_calls or tail_calls
                tail_flow = _union_flow(body_flow, tail_flow)

    def walk_expr(self, node: nodes.NodeNG, governed: bool) -> None:
        pending: list[tuple[nodes.NodeNG, bool]] = [(node, governed)]
        while pending:
            current, is_governed = pending.pop()
            if isinstance(current, _NESTED_DEF_NODES):
                continue
            if isinstance(current, nodes.BoolOp):
                self._walk_boolop(current, is_governed)
                continue
            if isinstance(current, nodes.IfExp):
                body_calls = self._has_call(current.body)
                orelse_calls = self._has_call(current.orelse)
                governs = is_governed or body_calls or orelse_calls
                if governs:
                    self.decisions += 1
                pending.append((current.orelse, is_governed))
                pending.append((current.body, is_governed))
                pending.append((current.test, governs))
                continue
            if isinstance(current, _COMPREHENSION_NODES):
                self._walk_comprehension(current, is_governed)
                continue
            for child in reversed(list(current.get_children())):
                pending.append((child, is_governed and not child.is_statement))

    def _walk_boolop(self, node: nodes.BoolOp, governed: bool) -> None:
        values = node.values
        if len(values) <= 1:
            for value in values:
                self.walk_expr(value, governed=governed)
            return
        if governed:
            self.decisions += len(values) - 1
            for value in values:
                self.walk_expr(value, governed=True)
            return
        # Por cortocircuito, el operador ``i`` solo decide si se evalúan ``values[i+1:]``.
        last_call_idx = max(
            (i for i, value in enumerate(values) if i > 0 and self._has_call(value)),
            default=0,
        )
        self.decisions += last_call_idx
        for i, value in enumerate(values):
            self.walk_expr(value, governed=i < last_call_idx)

    def _walk_comprehension(
        self,
        node: nodes.ListComp | nodes.DictComp | nodes.SetComp | nodes.GeneratorExp,
        governed: bool,
    ) -> None:
        elt_nodes: list[nodes.NodeNG] = (
            [node.key, node.value] if isinstance(node, nodes.DictComp) else [node.elt]
        )
        downstream_calls = any(self._has_call(elt) for elt in elt_nodes)
        for elt in elt_nodes:
            self.walk_expr(elt, governed=False)

        for generator in reversed(node.generators):
            for cond in reversed(generator.ifs):
                cond_governs = governed or downstream_calls
                if cond_governs:
                    self.decisions += 1
                self.walk_expr(cond, governed=cond_governs)
                downstream_calls = downstream_calls or self._has_call(cond)
            self.walk_expr(generator.iter, governed=False)
            downstream_calls = downstream_calls or self._has_call(generator.iter)
            self.walk_expr(generator.target, governed=False)


class DesignComplexityMetric(BaseMetric):
    """Calcula la Complejidad de Diseño de McCabe, iv(G).

    ## ¿Qué es la Complejidad de Diseño?

    iv(G) (*design complexity*) es la complejidad ciclomática del **grafo de diseño
    reducido** de una función (McCabe y Butler, 1989). Mide cuánto de la lógica de
    control de una función es relevante para la integración con otras rutinas: solo se
    conservan las decisiones que contienen o gobiernan una llamada a otra función o
    método. Una función cuyos ``if``/bucles no llaman a nada tiene iv(G) = 1 aunque su
    complejidad ciclomática v(G) sea alta.

    ### Propiedades:
    - 1 <= iv(G) <= v(G)
    - iv(G) = 1: la función no tiene decisiones que gobiernen llamadas (se integra
      como una simple secuencia)
    - iv(G) = v(G): todas las decisiones contienen o gobiernan llamadas

    ## ¿Cómo se calcula?

    ### Fórmula:
    iv(G) = 1 + número de puntos de decisión que contienen o gobiernan una llamada

    ### Puntos de decisión considerados (como en la complejidad ciclomática):
    - ``if`` / ``elif`` / expresiones ``a if c else b`` / ``for`` / ``async for`` /
      ``while``: +1 si la construcción contiene alguna llamada (en su condición, cuerpo
      o ramas)
    - ``try``: +1 por cada ``except`` si el ``except`` o el cuerpo del ``try`` contienen
      llamadas
    - ``match``: +1 por cada ``case`` no irrefutable que contenga llamadas, y +1 más si
      tiene guarda (``if``) y contiene llamadas
    - Comprensiones y generadores: +1 por cada ``if`` del filtro si la comprensión
      contiene llamadas
    - Operadores booleanos (``and`` / ``or``): +(operandos - 1) si contienen llamadas o
      si forman la condición de una construcción que gobierna llamadas
      (``if a and b: guardar()`` suma 2: el ``if`` y el ``and``)

    Las funciones, lambdas y clases anidadas no se recorren: tienen su propio iv(G).

    ## Interpretación de valores:

    - **1-4**: Integración sencilla, poco control gobernando llamadas ✅
    - **5-9**: Integración moderada 🟨
    - **10-19**: Integración compleja, tantas rutas de integración como el límite de McCabe
      para v(G) 🟧
    - **20+**: Muy compleja, candidata a refactoring ❌

    ## ¿Cuándo se aplica?

    **✅ FUNCIONES**: Aplicación directa
    - iv(G) es la cota del número de pruebas de integración necesarias
    - Distingue lógica de control "local" (no cuenta) de lógica que orquesta llamadas

    **✅ CLASES**: Estadísticas (media, máximo) de iv(G) de sus métodos

    **❌ MÓDULOS y PROYECTOS**: No aplica - devuelve None

    ## Ejemplo de cálculo:

    ```python
    def local(x):                 # v(G) = 3, iv(G) = 1
        if x > 0:                 # no hay llamadas: no cuenta
            return x
        return -x if x < -1 else 0

    def orquesta(items):          # v(G) = 3, iv(G) = 3
        for item in items:        # contiene una llamada: +1
            if item.ok():         # gobierna una llamada: +1
                save(item)
    ```

    ## Referencias:
    - McCabe, T. J., & Butler, C. W. (1989). "Design Complexity Measurement and Testing".
      Communications of the ACM, 32(12).
    - McCabe, T. J., & Watson, A. H. (1996). "Structured Testing: A Testing Methodology
      Using the Cyclomatic Complexity Metric". NIST SP 500-235.
    """

    NAME = "design_complexity"
    DESCRIPTION = (
        "Mide la complejidad de diseño McCabe iv(G), contando decisiones que gobiernan llamadas."
    )
    # iv(G) es la parte de v(G) que gobierna llamadas (1 <= iv(G) <= v(G)) y acota las
    # pruebas de integración de la función (McCabe y Butler, 1989). Se usa la escala de
    # McCabe para v(G), cuyo límite recomendado por función es 10 (McCabe y Watson,
    # 1996): una función es de complejidad alta cuando su integración, por sí sola,
    # alcanza ese límite. Orquestar unas pocas llamadas con ``if``/``for`` (iv(G) de 5
    # a 9) es normal y no se marca como problema.
    #
    # Con el umbral ``medium`` anterior (5) se marcaba en torno al 23 % de las funciones
    # del propio PyPex; con 10, en torno al 6 %, y con 20 menos del 1 %. Como
    # iv(G) <= v(G) y el umbral ``medium`` de ``cyclomatic_complexity`` es 20, la
    # complejidad de diseño señala antes las funciones con mucha lógica de integración.
    DEFAULT_THRESHOLDS = {
        "low": 5.0,  # < 5: integración sencilla
        "medium": 10.0,  # 5-9: moderada; 10+: alta (límite de McCabe para v(G))
        "high": 20.0,  # 10-19: alta; 20+: muy alta
    }

    def calculate_function(self, function: Function) -> float:
        """Calcula iv(G) de una función.

        Args:
            function: Función a analizar.

        Returns:
            float: iv(G) = 1 + decisiones que gobiernan llamadas. Devuelve 1.0
            si la función no tiene nodo AST.
        """
        logger.debug(f"Calculando complejidad de diseño para función: {function.name}")

        root = function.astroid_node
        if root is None:
            return 1.0

        roots = [root.body] if isinstance(root, nodes.Lambda) else list(root.body)
        contains_call = _call_containment(roots)
        counter = _DesignDecisionCounter(contains_call)
        if isinstance(root, nodes.Lambda):
            counter.walk_expr(root.body, governed=False)
        else:
            counter.walk_block(roots, _Continuation())

        return float(1 + counter.decisions)

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de complejidad de diseño para una clase."""
        logger.debug(f"Calculando complejidad de diseño para clase: {cls.name}")

        methods = non_overload_methods(cls)
        if not methods:
            return {
                "average": 0.0,
                "max": 0.0,
                "method_count": 0.0,
                "methods_with_calls": 0.0,
            }

        method_designs = [self.calculate_function(method) for method in methods]
        return {
            "average": sum(method_designs) / len(method_designs),
            "max": max(method_designs),
            "method_count": float(len(methods)),
            "methods_with_calls": float(sum(1 for d in method_designs if d > 1.0)),
        }
