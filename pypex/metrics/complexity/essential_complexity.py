"""Módulo para calcular la complejidad esencial (McCabe, 1976).

La complejidad esencial ``ev(G)`` es la complejidad ciclomática del grafo de flujo de
control (CFG) que queda tras reducir todas sus estructuras propias (*D-structured
primes*) de una entrada y una salida: secuencias, decisiones ``if``/``match`` y bucles.
Un código completamente estructurado se reduce a un único nodo y tiene ``ev(G) = 1``;
lo que no se puede reducir (saltos que salen de un bucle o de una rama) se mantiene.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from astroid import nodes as astroid_nodes

from pypex.metrics._ast_utils import (
    is_irrefutable_pattern,
    iter_function_body,
    non_overload_methods,
)
from pypex.metrics.base import BaseMetric
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

# Identificadores reservados de los nodos de entrada y salida del CFG
ENTRY = 0
EXIT = 1


@dataclass
class _LoopContext:
    """Bucle en construcción: destino de ``continue`` y nodos pendientes de ``break``."""

    header: int
    breaks: list[int] = field(default_factory=list)


@dataclass
class _HandlersContext:
    """Cuerpo de un ``try`` con manejadores: un ``raise`` salta al despachador."""

    dispatch: int


@dataclass
class _FinallyContext:
    """``finally`` activo: todo salto que abandona el ``try`` lo ejecuta antes.

    Si el bloque ``finally`` siempre termina con un salto propio (``return``,
    ``break``, ``continue`` o ``raise``), ese salto sustituye al pendiente y los saltos
    abandonan el ``try`` entrando en la única copia real del bloque (``entry``). Si
    puede terminar normalmente, cada salto pasa por un nodo propio que representa la
    ejecución del ``finally`` (como hace CPython al duplicar el bloque) y continúa
    hacia su destino original.
    """

    entry: int
    completes_normally: bool


_Context = _LoopContext | _HandlersContext | _FinallyContext


class ControlFlowGraph:
    """Grafo de flujo de control de una función con nodos ``ENTRY`` y ``EXIT`` únicos.

    Cada sentencia es un nodo; las condiciones de ``if``/``while``, las cabeceras de
    ``for``, cada prueba de ``case`` (y su guarda) y el despacho de excepciones de un
    ``try`` son los únicos nodos con más de un sucesor. Las decisiones dentro de
    expresiones (``and``/``or``, ``a if c else b``, filtros de comprensiones) no se
    modelan: son estructuradas por definición y no pueden aportar complejidad esencial.
    Por eso la complejidad ciclomática del grafo nunca supera ``v(G)`` calculada por
    :class:`~pypex.metrics.complexity.cyclomatic.CyclomaticComplexity`.
    """

    def __init__(self) -> None:
        self.successors: dict[int, set[int]] = {ENTRY: set(), EXIT: set()}
        self.labels: dict[int, str] = {ENTRY: "ENTRY", EXIT: "EXIT"}

    def add_node(self, label: str) -> int:
        node = len(self.labels)
        self.successors[node] = set()
        self.labels[node] = label
        return node

    def add_edge(self, source: int, target: int) -> None:
        self.successors[source].add(target)

    def connect(self, sources: Iterable[int], target: int) -> None:
        for source in sources:
            self.add_edge(source, target)

    def reachable_from(self, start: int) -> set[int]:
        seen = {start}
        pending = [start]
        while pending:
            for successor in self.successors[pending.pop()]:
                if successor not in seen:
                    seen.add(successor)
                    pending.append(successor)
        return seen

    def prune_unreachable(self) -> None:
        """Elimina los nodos (código muerto) que no se alcanzan desde ``ENTRY``."""
        reachable = self.reachable_from(ENTRY) | {EXIT}
        for node in [node for node in self.successors if node not in reachable]:
            del self.successors[node]
        for successors in self.successors.values():
            successors &= reachable

    @property
    def edge_count(self) -> int:
        return sum(len(successors) for successors in self.successors.values())

    @property
    def node_count(self) -> int:
        return len(self.successors)

    def cyclomatic_number(self) -> int:
        """``v = E - N + 2`` del grafo (alcanzable) actual."""
        return self.edge_count - self.node_count + 2


class _CFGBuilder:
    """Construye el :class:`ControlFlowGraph` de una función a partir de su AST.

    ``_build_block`` recibe la *frontera*: los nodos cuyo flujo normal continúa en la
    siguiente sentencia, y devuelve la frontera tras el bloque (vacía si el bloque
    siempre salta). Los saltos (``return``, ``raise``, ``break``, ``continue``) se
    enrutan por la pila de contextos (bucles, ``try`` con manejadores y ``finally``).
    """

    def __init__(self) -> None:
        self.graph = ControlFlowGraph()
        self._contexts: list[_Context] = []

    def build(self, func_node: astroid_nodes.NodeNG) -> ControlFlowGraph:
        if isinstance(func_node, astroid_nodes.Lambda):
            body = self.graph.add_node("lambda")
            self.graph.add_edge(ENTRY, body)
            frontier = [body]
        else:
            frontier = self._build_block(list(iter_function_body(func_node)), [ENTRY])
        self.graph.connect(frontier, EXIT)
        self.graph.prune_unreachable()
        return self.graph

    # ------------------------------------------------------------------ bloques
    def _build_block(
        self, statements: Sequence[astroid_nodes.NodeNG], frontier: list[int]
    ) -> list[int]:
        for statement in statements:
            frontier = self._build_statement(statement, frontier)
        return frontier

    def _new(self, frontier: list[int], label: str) -> int:
        node = self.graph.add_node(label)
        self.graph.connect(frontier, node)
        return node

    def _build_statement(self, stmt: astroid_nodes.NodeNG, frontier: list[int]) -> list[int]:
        match stmt:
            case astroid_nodes.If():
                return self._build_if(stmt, frontier)
            case astroid_nodes.For() | astroid_nodes.While():  # For incluye AsyncFor
                return self._build_loop(stmt, frontier)
            case astroid_nodes.Try() | astroid_nodes.TryStar():
                return self._build_try(stmt, frontier)
            case astroid_nodes.With():  # incluye AsyncWith
                header = self._new(frontier, "with")
                return self._build_block(stmt.body, [header])
            case astroid_nodes.Match():
                return self._build_match(stmt, frontier)
            case astroid_nodes.Return():
                self._route(self._new(frontier, "return"), "return")
                return []
            case astroid_nodes.Raise():
                self._route(self._new(frontier, "raise"), "raise")
                return []
            case astroid_nodes.Break():
                self._route(self._new(frontier, "break"), "break")
                return []
            case astroid_nodes.Continue():
                self._route(self._new(frontier, "continue"), "continue")
                return []
            case _:
                # Sentencia simple (incluidas las definiciones anidadas, que no se recorren)
                return [self._new(frontier, type(stmt).__name__)]

    def _build_if(self, stmt: astroid_nodes.If, frontier: list[int]) -> list[int]:
        """Construye la cadena ``if / elif / ... / else`` de forma iterativa."""
        exits: list[int] = []
        current: astroid_nodes.If = stmt
        cur_frontier = frontier
        while True:
            condition = self._new(cur_frontier, "if")
            exits.extend(self._build_block(current.body, [condition]))
            if len(current.orelse) == 1 and isinstance(current.orelse[0], astroid_nodes.If):
                current = current.orelse[0]
                cur_frontier = [condition]
                continue
            if current.orelse:
                exits.extend(self._build_block(current.orelse, [condition]))
            else:
                exits.append(condition)
            return exits

    def _build_loop(
        self, stmt: astroid_nodes.For | astroid_nodes.While, frontier: list[int]
    ) -> list[int]:
        header = self._new(frontier, "for" if isinstance(stmt, astroid_nodes.For) else "while")
        loop = _LoopContext(header)
        self._contexts.append(loop)
        body_exits = self._build_block(stmt.body, [header])
        self._contexts.pop()
        self.graph.connect(body_exits, header)
        # El else se ejecuta al agotar el bucle (no tras un break)
        exhausted = self._build_block(stmt.orelse, [header]) if stmt.orelse else [header]
        return exhausted + loop.breaks

    def _build_match(self, stmt: astroid_nodes.Match, frontier: list[int]) -> list[int]:
        """``match``: cadena de pruebas; un ``case`` que no encaja pasa al siguiente."""
        no_match = [self._new(frontier, "match")]
        exits: list[int] = []
        for case in stmt.cases:
            test = self._new(no_match, "case")
            refutable = not is_irrefutable_pattern(case.pattern)
            no_match = [test] if refutable else []
            body_start = test
            if case.guard is not None:
                body_start = self._new([test], "guard")
                no_match.append(body_start)
            exits += self._build_block(case.body, [body_start])
        return exits + no_match

    def _build_try(
        self, stmt: astroid_nodes.Try | astroid_nodes.TryStar, frontier: list[int]
    ) -> list[int]:
        finally_ctx: _FinallyContext | None = None
        finally_exits: list[int] = []
        if stmt.finalbody:
            finally_ctx, finally_exits = self._build_finally(stmt.finalbody)
            self._contexts.append(finally_ctx)

        dispatch: int | None = None
        if stmt.handlers:
            # Cualquier sentencia del cuerpo puede lanzar: el try decide entre seguir por
            # el cuerpo o saltar al despachador de excepciones
            try_node = self._new(frontier, "try")
            dispatch = self._new([try_node], "dispatch")
            self._contexts.append(_HandlersContext(dispatch))
            body_exits = self._build_block(stmt.body, [try_node])
            self._contexts.pop()
        else:
            body_exits = self._build_block(stmt.body, frontier)

        normal_exits = self._build_block(stmt.orelse, body_exits) if stmt.orelse else body_exits
        for handler in stmt.handlers:
            handler_node = self._new([dispatch] if dispatch is not None else [], "except")
            normal_exits = normal_exits + self._build_block(handler.body, [handler_node])

        if finally_ctx is None:
            return normal_exits
        self._contexts.pop()
        self.graph.connect(normal_exits, finally_ctx.entry)
        return finally_exits

    def _build_finally(
        self, finalbody: Sequence[astroid_nodes.NodeNG]
    ) -> tuple[_FinallyContext, list[int]]:
        """Construye la copia real del ``finally`` (con los contextos exteriores)."""
        entry = self.graph.add_node("finally")
        exits = self._build_block(finalbody, [entry])
        reachable = self.graph.reachable_from(entry)
        completes_normally = any(node in reachable for node in exits)
        return _FinallyContext(entry, completes_normally), exits

    # ------------------------------------------------------------------- saltos
    def _route(self, source: int, kind: str) -> None:
        """Conecta un salto con su destino atravesando los ``finally`` intermedios."""
        current = source
        for context in reversed(self._contexts):
            if isinstance(context, _FinallyContext):
                if not context.completes_normally:
                    self.graph.add_edge(current, context.entry)
                    return
                # El salto ejecuta el finally y después sigue hacia su destino
                current_finally = self.graph.add_node("finally-pass")
                self.graph.add_edge(current, current_finally)
                current = current_finally
            elif isinstance(context, _LoopContext) and kind in ("break", "continue"):
                if kind == "break":
                    context.breaks.append(current)
                else:
                    self.graph.add_edge(current, context.header)
                return
            elif isinstance(context, _HandlersContext) and kind == "raise":
                self.graph.add_edge(current, context.dispatch)
                return
        # return, raise no capturado (o break/continue fuera de bucle, inválido)
        self.graph.add_edge(current, EXIT)


class _StructuredReducer:
    """Reduce un CFG sustituyendo sus subgrafos estructurados por un único nodo.

    Las reglas se aplican hasta un punto fijo (cada una elimina al menos un nodo o una
    arista, así que el proceso termina y nunca aumenta ``E - N``):

    1. **Lazo trivial**: una arista ``u → u`` (bucle ya reducido a su cabecera) se elimina.
    2. **Secuencia**: ``u → v`` con ``u`` de un solo sucesor y ``v`` de un solo
       predecesor se fusionan en un nodo.
    3. **Ramas propias**: los sucesores ``a`` de una decisión ``u`` que solo se alcanzan
       desde ``u`` y tienen un único sucesor ``t`` se eliminan cuando forman una
       estructura de una entrada y una salida: ``if-then`` (``t`` ya es sucesor de
       ``u``), ``if-then-else`` o ``match`` (varias ramas convergen en el mismo ``t``)
       o el cuerpo de un bucle (``t == u``).

    Los nodos ``ENTRY`` y ``EXIT`` se conservan siempre.
    """

    def __init__(self, graph: ControlFlowGraph) -> None:
        self.successors = {node: set(succ) for node, succ in graph.successors.items()}
        self.predecessors: dict[int, set[int]] = {node: set() for node in self.successors}
        for node, successors in self.successors.items():
            for successor in successors:
                self.predecessors[successor].add(node)

    def reduce(self) -> int:
        """Reduce el grafo y devuelve ``ev(G) = E' - N' + 2`` del grafo resultante."""
        changed = True
        while changed:
            changed = False
            for node in list(self.successors):
                if node in self.successors and self._reduce_at(node):
                    changed = True
        edges = sum(len(successors) for successors in self.successors.values())
        return edges - len(self.successors) + 2

    def _reduce_at(self, node: int) -> bool:
        return (
            self._remove_self_loop(node)
            or self._merge_sequence(node)
            or self._collapse_branches(node)
        )

    # ------------------------------------------------------------------ reglas
    def _remove_self_loop(self, node: int) -> bool:
        if node not in self.successors[node]:
            return False
        self._remove_edge(node, node)
        return True

    def _merge_sequence(self, node: int) -> bool:
        if len(self.successors[node]) != 1:
            return False
        (successor,) = self.successors[node]
        if successor in (node, ENTRY) or self.predecessors[successor] != {node}:
            return False
        if node == ENTRY and successor == EXIT:
            return False
        if successor == EXIT:
            # El nodo se absorbe en EXIT para conservar el nodo de salida
            self._remove_edge(node, EXIT)
            for predecessor in list(self.predecessors[node]):
                self._remove_edge(predecessor, node)
                self._add_edge(predecessor, EXIT)
            self._remove_node(node)
            return True
        self._remove_edge(node, successor)
        for target in list(self.successors[successor]):
            self._remove_edge(successor, target)
            self._add_edge(node, node if target == successor else target)
        self._remove_node(successor)
        return True

    def _collapse_branches(self, node: int) -> bool:
        groups: dict[int, list[int]] = {}
        for branch in self.successors[node]:
            target = self._single_exit_branch(node, branch)
            if target is not None:
                groups.setdefault(target, []).append(branch)
        changed = False
        for target, branches in groups.items():
            structured = target == node or target in self.successors[node] or len(branches) > 1
            if not structured:
                continue
            for branch in branches:
                self._remove_edge(node, branch)
                self._remove_edge(branch, target)
                self._remove_node(branch)
            if target != node:
                self._add_edge(node, target)
            changed = True
        return changed

    def _single_exit_branch(self, node: int, branch: int) -> int | None:
        """Destino de ``branch`` si es una rama propia de ``node`` (una entrada, una salida)."""
        if branch in (ENTRY, EXIT, node) or self.predecessors[branch] != {node}:
            return None
        if len(self.successors[branch]) != 1:
            return None
        (target,) = self.successors[branch]
        return None if target == branch else target

    # ------------------------------------------------------------- utilidades
    def _add_edge(self, source: int, target: int) -> None:
        self.successors[source].add(target)
        self.predecessors[target].add(source)

    def _remove_edge(self, source: int, target: int) -> None:
        self.successors[source].discard(target)
        self.predecessors[target].discard(source)

    def _remove_node(self, node: int) -> None:
        del self.successors[node]
        del self.predecessors[node]


def build_cfg(func_node: astroid_nodes.NodeNG) -> ControlFlowGraph:
    """CFG de una función (``FunctionDef``/``AsyncFunctionDef``) o ``Lambda``."""
    return _CFGBuilder().build(func_node)


def essential_complexity(func_node: astroid_nodes.NodeNG) -> int:
    """``ev(G)`` de una función: complejidad ciclomática de su CFG reducido."""
    graph = build_cfg(func_node)
    return max(1, _StructuredReducer(graph).reduce())


class EssentialComplexityMetric(BaseMetric):
    """Calcula la complejidad esencial ``ev(G)`` de McCabe reduciendo el grafo de flujo.

    ## ¿Qué es la Complejidad Esencial?

    Thomas McCabe (1976) definió la complejidad esencial como la complejidad ciclomática
    que queda después de eliminar del grafo de flujo de control todas las estructuras
    propias (*D-structured primes*): secuencias, decisiones y bucles con una única
    entrada y una única salida. Mide cuánto flujo **no estructurado** tiene una función:
    el que no se puede expresar con anidamiento de ``if``/``while`` sin duplicar código.

    - Un código completamente estructurado se reduce a un único nodo: ``ev(G) = 1``.
    - Siempre se cumple ``1 <= ev(G) <= v(G)``, donde ``v(G)`` es la complejidad
      ciclomática de la función.

    ## ¿Cómo se calcula?

    ### 1. Grafo de flujo de control (CFG)
    Se construye el CFG de la función (sin entrar en funciones ni clases anidadas) con un
    nodo ``ENTRY`` y un nodo ``EXIT`` únicos:

    - Cada sentencia simple es un nodo; ``if``/``elif``/``else``, ``for``/``async for``
      y ``while`` (con su ``else``, que solo se ejecuta si el bucle no sale con
      ``break``), ``with``/``async with`` y ``match``/``case`` (una prueba por ``case``
      y otra por su guarda; un ``case`` irrefutable sin guarda no decide).
    - ``try``: el bloque puede seguir por el cuerpo o saltar a un despachador que elige
      el ``except`` correspondiente; ``else`` sigue al cuerpo completado.
    - ``finally`` se ejecuta en **todas** las salidas del ``try``: un ``return``,
      ``break``, ``continue`` o ``raise`` dentro del ``try`` pasa por el ``finally``
      antes de llegar a su destino. Si el ``finally`` termina siempre con su propio
      salto, ese salto sustituye al pendiente (como en Python).
    - ``return``, un ``raise`` no capturado y el final del cuerpo van a ``EXIT``;
      ``raise`` dentro de un ``try`` con manejadores va a su despachador; ``break`` y
      ``continue`` van a la salida y a la cabecera de su bucle.
    - Se descarta el código inalcanzable (por ejemplo, tras un ``return``).

    Las decisiones dentro de expresiones (``and``/``or``, ``a if c else b``, filtros de
    comprensiones, lambdas) son siempre estructuradas y no se modelan.

    ### 2. Reducción de estructuras propias
    Hasta llegar a un punto fijo ``G'`` se sustituye por un único nodo:

    - toda **secuencia** ``u → v`` (``u`` con un sucesor y ``v`` con un predecesor);
    - toda **decisión** ``if-then``, ``if-then-else`` o ``match`` cuyas ramas tienen una
      entrada y convergen en el mismo nodo;
    - todo **bucle** de una entrada y una salida (cuerpo que vuelve a su cabecera).

    ### 3. Resultado
    **ev(G) = v(G') = E' - N' + 2** sobre el grafo reducido.

    ## Interpretación de valores:

    - **1**: código completamente estructurado (``< low = 2``: Baja)
    - **2-3**: pocas estructuras irreducibles (``< medium = 4``: Media)
    - **4-6**: complejidad esencial alta (``< high = 7``: Alta)
    - **7+**: muy alta, refactoring urgente

    Un único salto que rompe la estructura (salir de un bucle con ``break`` o
    ``return``, o saltar desde una rama a otra) deja al menos dos aristas irreducibles,
    por lo que ``ev(G)`` pasa normalmente de 1 a 3 o más.

    ## ¿Cuándo se aplica?

    **✅ FUNCIONES**: aplicación principal.

    **✅ CLASES**: estadísticas (media, máximo, mínimo) de sus métodos, sin contar los
    stubs ``@overload``.

    ## Ejemplo de cálculo:

    ```python
    def estructurado(x):  # ev = 1 (if-then-else reducible)
        if x > 0:
            return x * 2
        return 0          # mismo CFG que con ``else: return 0``

    def no_estructurado(items):  # v = 4, ev = 3
        for item in items:
            if item is None:
                break      # sale del bucle desde dentro de una rama
            if item < 0:
                continue   # vuelve a la cabecera desde dentro de una rama
            procesar(item)
        return items
    ```

    ## Referencias:
    - McCabe, T. J. (1976). "A Complexity Measure". IEEE TSE, SE-2(4).
    - Watson, A. H., & McCabe, T. J. (1996). "Structured Testing: A Testing Methodology
      Using the Cyclomatic Complexity Metric". NIST SP 500-235, sección 10.
    """

    NAME = "essential_complexity"
    DESCRIPTION = (
        "Mide la complejidad irreducible (McCabe): la complejidad ciclomática del grafo de "
        "flujo tras reducir sus estructuras propias."
    )
    DEFAULT_THRESHOLDS = {
        "low": 2.0,  # 1: completamente estructurado (el mínimo)
        "medium": 4.0,  # 2-3: pocas estructuras irreducibles
        "high": 7.0,  # 4-6: alta; 7+: muy alta
    }

    def calculate_function(self, function: Function) -> float:
        """Calcula ``ev(G)`` de una función reduciendo su grafo de flujo de control.

        Sin nodo AST la función no tiene flujo que reducir y vale el mínimo (1).

        Args:
            function: Función a analizar.

        Returns:
            float: Complejidad esencial de la función (``1 <= ev(G) <= v(G)``).
        """
        logger.debug(f"Calculando complejidad esencial para función: {function.name}")
        if function.astroid_node is None:
            return 1.0
        return float(essential_complexity(function.astroid_node))

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de complejidad esencial de los métodos de una clase.

        Los stubs ``@overload`` no tienen implementación y no se cuentan.

        Args:
            cls: Clase a analizar.

        Returns:
            Dict[str, float]: Estadísticas de complejidad esencial de la clase.
        """
        logger.debug(f"Calculando complejidad esencial para clase: {cls.name}")
        methods = non_overload_methods(cls)
        if not methods:
            return {
                "average": 0.0,
                "max": 0.0,
                "min": 0.0,
                "method_count": 0.0,
                "high_essential_methods": 0.0,
            }

        method_essentials = [self.calculate_function(method) for method in methods]
        return {
            "average": sum(method_essentials) / len(method_essentials),
            "max": max(method_essentials),
            "min": min(method_essentials),
            "method_count": float(len(methods)),
            "high_essential_methods": self.count_high_values(method_essentials),
        }
