"""Módulo para calcular la métrica ABC (Assignments, Branches, Conditions)."""

import math
from typing import Any

from astroid import nodes as astroid_nodes

from pypex.metrics._ast_utils import (
    is_irrefutable_pattern,
    non_overload_methods,
    walk_function_body,
)
from pypex.metrics.base import BaseMetric, aggregate_with_keys
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

# Componentes del vector ABC, en el orden del resultado
_ASSIGNMENTS = "assignments"
_BRANCHES = "branches"
_CONDITIONS = "conditions"


def _implicit_conditions(test: astroid_nodes.NodeNG | None) -> int:
    """Condición unaria implícita de una expresión evaluada como booleano (Fitzpatrick).

    Una comparación ya suma por sus operadores (``a < b``), así que no se vuelve a
    contar; cualquier otra expresión (``if flag:``, ``if items:``, ``if f(x):``) es una
    condición unaria implícita (+1). ``not`` no suma por sí mismo. Un ``and``/``or``
    tampoco: el propio ``BoolOp`` cuenta sus operandos al visitarlo
    (``if a and b > 0:`` → 1 implícita + 1 comparación).
    """
    match test:
        case None | astroid_nodes.Compare() | astroid_nodes.BoolOp():
            return 0
        case astroid_nodes.UnaryOp(op="not"):
            return _implicit_conditions(test.operand)
        case _:
            return 1


def _else_branch(node: Any) -> int:
    """``else`` (o ``elif``, que es ``else if``) de un ``if``, bucle o ``try``."""
    return int(bool(node.orelse))


def _assignments(node: astroid_nodes.NodeNG) -> int:
    """Asignaciones explícitas e implícitas (enlaces de nombres) de ``node``."""
    match node:
        case astroid_nodes.Assign():
            return len(node.targets)  # a = b = 0 son dos asignaciones
        case astroid_nodes.AugAssign() | astroid_nodes.NamedExpr():
            return 1
        case astroid_nodes.AnnAssign():
            return int(node.value is not None)
        case astroid_nodes.For() | astroid_nodes.Comprehension():
            return 1  # el destino de la iteración (también AsyncFor)
        case astroid_nodes.With():  # incluye AsyncWith
            return sum(1 for _, alias in node.items if alias is not None)
        case astroid_nodes.ExceptHandler():
            return int(node.name is not None)
        case astroid_nodes.MatchAs() | astroid_nodes.MatchStar():
            return int(node.name is not None)  # captura de un patrón
        case astroid_nodes.MatchMapping():
            return int(node.rest is not None)  # **resto
        case _:
            return 0


def _conditions(node: astroid_nodes.NodeNG) -> int:
    """Condiciones de ``node`` según Fitzpatrick, sin contar dos veces una prueba."""
    match node:
        case astroid_nodes.Compare():
            return len(node.ops)  # a < b < c son dos comparaciones
        case astroid_nodes.BoolOp():
            # and / or evalúan cada operando como condición
            return sum(_implicit_conditions(value) for value in node.values)
        case astroid_nodes.If() | astroid_nodes.While():
            return _implicit_conditions(node.test) + _else_branch(node)
        case astroid_nodes.IfExp():
            return 1 + _implicit_conditions(node.test)  # el operador ternario (``?:``)
        case astroid_nodes.For():
            return 1 + _else_branch(node)  # ¿quedan elementos? (también AsyncFor)
        case astroid_nodes.Comprehension():
            return 1 + sum(_implicit_conditions(condition) for condition in node.ifs)
        case astroid_nodes.Try() | astroid_nodes.TryStar():
            return 1 + len(node.handlers) + _else_branch(node)  # try, cada except, else
        case astroid_nodes.MatchCase():
            refutable = int(not is_irrefutable_pattern(node.pattern))
            return refutable + _implicit_conditions(node.guard)
        case _:
            return 0


def _magnitude(assignments: float, branches: float, conditions: float) -> float:
    """Magnitud del vector ABC: ``sqrt(A² + B² + C²)`` redondeada a 2 decimales."""
    return round(math.sqrt(assignments**2 + branches**2 + conditions**2), 2)


def _abc_vector(func_node: astroid_nodes.NodeNG) -> dict[str, float]:
    """Cuenta asignaciones, ramas y condiciones del cuerpo de una función y su magnitud."""
    counts = dict.fromkeys((_ASSIGNMENTS, _BRANCHES, _CONDITIONS), 0)
    for node in walk_function_body(func_node):
        counts[_ASSIGNMENTS] += _assignments(node)
        counts[_BRANCHES] += int(isinstance(node, astroid_nodes.Call))
        counts[_CONDITIONS] += _conditions(node)
    vector = {component: float(count) for component, count in counts.items()}
    return {**vector, "magnitude": _magnitude(*vector.values())}


# Resultado de una función sin nodo AST
_EMPTY_VECTOR: dict[str, float] = dict.fromkeys(
    (_ASSIGNMENTS, _BRANCHES, _CONDITIONS, "magnitude"), 0.0
)

# Resultado de una clase sin métodos
_EMPTY_CLASS: dict[str, float] = dict.fromkeys(
    ("average", "max", "total", "method_count", "high_abc_methods"), 0.0
)


class ABCMetric(BaseMetric):
    """Calcula la métrica ABC (Assignments, Branches, Conditions) de Fitzpatrick.

    ## ¿Qué es la métrica ABC?

    Propuesta por Jerry Fitzpatrick (1997), mide el tamaño de un fragmento de código
    como un vector de tres componentes, menos sensible al estilo que las líneas de
    código: cuántos datos mueve (A), cuánto delega en otras rutinas (B) y cuántas
    decisiones toma (C).

    ## ¿Cómo se calcula?

    ### A — Asignaciones (transferencias de datos a una variable):
    - `=` (una por destino: `a = b = 0` suma 2), `+=` y demás asignaciones aumentadas
    - `x: int = 0` (una anotación sin valor no suma) y el operador morsa `:=`
    - asignaciones implícitas: el destino de cada `for` / `async for` y de cada `for`
      de una comprensión, cada `with ... as x`, `except E as e` y cada variable
      capturada por un patrón de `case` (`case [x, *resto]` suma 2)

    ### B — Ramas (transferencias de control fuera del ámbito):
    - cada llamada a función o método y cada instanciación de clase

    ### C — Condiciones (pruebas lógicas):
    - cada operador de comparación (`a < b < c` suma 2)
    - cada condición unaria implícita: la prueba de `if` / `elif` / `while`, de una
      expresión condicional, de un filtro `if` de comprensión o de una guarda de
      `case`, y cada operando de `and` / `or`, cuando no es una comparación
      (`if flag:` suma 1; `return a or b` suma 2). La prueba no se cuenta además de sus
      comparaciones: `if x > 0:` suma 1, no 2; `if a and b > 0:` suma 2 (`a` implícita
      y `>`)
    - cada `else` (también `elif`, que es `else if`, y el `else` de bucles y `try`)
    - el operador ternario `a if c else b`
    - cada `for` / `async for` (de sentencia o de comprensión): prueba implícita de
      si quedan elementos
    - `try` y cada `except` / `except*`
    - cada `case` refutable; `case _` o `case x` sin guarda siempre encajan y no suman

    ### Magnitud:
    **|ABC| = √(A² + B² + C²)**, redondeada a 2 decimales.

    Las funciones y clases anidadas no se suman a la función contenedora; las lambdas
    en línea sí forman parte de su expresión.

    ## Interpretación de valores (magnitud):

    Los umbrales son límites estrictos (``valor < umbral``):

    - **< 15** (``low``): **Baja** - función pequeña y fácil de seguir
    - **15 a < 30** (``medium``): **Media** - aceptable, vigilar su crecimiento
    - **30 a < 60** (``high``): **Alta** - considerar dividir la función
    - **60+**: **Muy alta** - refactoring recomendado

    ## ¿Cuándo se aplica?

    **✅ FUNCIONES Y MÉTODOS**: el vector completo y su magnitud.

    **✅ CLASES**: estadísticas de la magnitud de sus métodos (media, máximo, total,
    número de métodos y cuántos alcanzan el umbral ``medium``), sin contar los stubs
    ``@overload``.

    ## Ejemplo de cálculo:

    ```python
    def ejemplo(items):
        total = 0                   # A +1
        for item in items:          # A +1 (item), C +1 (iteración)
            if item.price > 10:     # C +1 (>)
                total += item.price # A +1
        return round(total, 2)      # B +1
    # A = 3, B = 1, C = 2 → |ABC| = √(9 + 1 + 4) = 3.74
    ```

    ## Referencias:
    - Fitzpatrick, J. (1997). "Applying the ABC Metric to C, C++, and Java"
    """

    NAME = "abc_metric"
    DESCRIPTION = (
        "Mide el tamaño de funciones y métodos como vector de asignaciones, ramas "
        "(llamadas) y condiciones, y su magnitud √(A² + B² + C²)."
    )
    DEFAULT_THRESHOLDS = {
        "low": 15.0,
        "medium": 30.0,
        "high": 60.0,
    }

    def calculate_function(self, function: Function) -> dict[str, float]:
        """Calcula el vector ABC y su magnitud para una función o método.

        Args:
            function: Función a analizar.

        Returns:
            dict[str, float]: ``assignments``, ``branches``, ``conditions`` y
            ``magnitude``; todo 0 si no hay nodo AST.
        """
        logger.debug(f"Calculando métrica ABC para función: {function.name}")
        if function.astroid_node is None:
            return dict(_EMPTY_VECTOR)
        return _abc_vector(function.astroid_node)

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de la magnitud ABC de los métodos de una clase.

        Args:
            cls: Clase a analizar.

        Returns:
            dict[str, float]: ``average``, ``max``, ``total``, ``method_count`` y
            ``high_abc_methods`` (métodos con magnitud ``>=`` umbral ``medium``).
        """
        logger.debug(f"Calculando métrica ABC para clase: {cls.name}")
        methods = non_overload_methods(cls)
        if not methods:
            return dict(_EMPTY_CLASS)
        magnitudes = [self.calculate_function(method)["magnitude"] for method in methods]
        total = sum(magnitudes)
        return {
            "average": total / len(magnitudes),
            "max": max(magnitudes),
            "total": total,
            "method_count": float(len(magnitudes)),
            "high_abc_methods": self.count_high_values(magnitudes),
        }

    @staticmethod
    def aggregate_result(
        result: float | dict[str, float] | None, entity_type: str | None = None
    ) -> float | None:
        # Una función o método informa su magnitud; una clase, la de su peor método
        # (no el total, que crece con el número de métodos y no es comparable con los
        # umbrales).
        return aggregate_with_keys(result, ("magnitude", "max", "average"))
