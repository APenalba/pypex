"""Módulo para calcular la métrica de profundidad de anidamiento (Nesting Depth)."""

from astroid import nodes as astroid_nodes

from pypex.metrics._ast_utils import (
    _NESTED_DEF_NODES,
    is_elif_branch,
    iter_function_body,
    non_overload_methods,
)
from pypex.metrics.base import BaseMetric, aggregate_with_keys
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

# Nodos (además de if) cuyo contenido queda un nivel más adentro
_NESTING_NODES = (
    astroid_nodes.For,
    astroid_nodes.AsyncFor,
    astroid_nodes.While,
    astroid_nodes.With,
    astroid_nodes.AsyncWith,
    astroid_nodes.Try,
    astroid_nodes.TryStar,
    astroid_nodes.ListComp,
    astroid_nodes.DictComp,
    astroid_nodes.SetComp,
    astroid_nodes.GeneratorExp,
)


def _header_expressions(node: astroid_nodes.NodeNG) -> tuple[astroid_nodes.NodeNG, ...]:
    """Expresiones de cabecera de una sentencia de bloque.

    Igual que la condición de un ``if``, se evalúan al nivel de la propia sentencia y no
    dentro de su bloque: ``while any(x for x in y):`` anida la comprensión lo mismo que
    ``if any(x for x in y):``.
    """
    match node:
        case astroid_nodes.For():  # incluye AsyncFor
            return (node.target, node.iter)
        case astroid_nodes.While():
            return (node.test,)
        case astroid_nodes.With():  # incluye AsyncWith
            return tuple(expr for item in node.items for expr in item if expr is not None)
        case _:
            return ()


def _enqueue_if(
    node: astroid_nodes.If,
    current_depth: int,
    pending: list[tuple[astroid_nodes.NodeNG, int]],
) -> None:
    """Encola una cadena ``if/elif/else`` sin anidar los ``elif`` hermanos."""
    current = node
    while True:
        pending.append((current.test, current_depth))
        pending.extend((stmt, current_depth + 1) for stmt in current.body)
        if is_elif_branch(current):
            current = current.orelse[0]
            continue
        pending.extend((stmt, current_depth + 1) for stmt in current.orelse)
        return


def _enqueue_match(
    node: astroid_nodes.Match,
    current_depth: int,
    pending: list[tuple[astroid_nodes.NodeNG, int]],
) -> None:
    """Encola un bloque ``match/case`` manteniendo patrones y guardas al nivel base."""
    pending.append((node.subject, current_depth))
    for case in node.cases:
        pending.append((case.pattern, current_depth))
        if case.guard is not None:
            pending.append((case.guard, current_depth))
        pending.extend((stmt, current_depth + 1) for stmt in case.body)


class NestingDepth(BaseMetric):
    """Calcula la profundidad máxima de anidamiento en estructuras de control.

    ## ¿Qué es la Profundidad de Anidamiento?

    La profundidad de anidamiento (Nesting Depth) es una métrica que mide qué tan
    profundamente están anidadas las estructuras de control en el código. Es una
    medida directa de la complejidad estructural que indica cuántos niveles de
    indentación tiene el código en su punto más profundo.

    ## ¿Cómo se calcula?

    La métrica cuenta el número máximo de niveles de estructuras de control anidadas:

    ### Estructuras que incrementan el nivel:
    - `if`: +1 nivel para su cuerpo y su `else`; un `elif` es una rama hermana
      del `if` y queda al mismo nivel (`if / elif / elif / else` tiene profundidad 1)
    - `while` / `for` / `async for`: +1 nivel por cada bucle
    - `try` / `except` / `finally`: +1 nivel para todo el bloque (`except` no añade otro)
    - `with` / `async with`: +1 nivel por cada administrador de contexto
    - `match` / `case`: +1 nivel para el cuerpo de los `case` (`case` no añade otro);
      el patrón y la guarda `if` de un `case` son su cabecera y quedan al nivel del
      `match`, como la condición de un `if` / `elif`
    - Comprehensions anidadas: +1 nivel por cada comprensión

    Las funciones y clases anidadas no se recorren ni suman a la función contenedora.

    ### Algoritmo paso a paso:
    1. Inicializar nivel_actual = 0, nivel_máximo = 0
    2. Recorrer el AST del código
    3. Al entrar en una estructura anidable: nivel_actual++
    4. Actualizar nivel_máximo = max(nivel_máximo, nivel_actual)
    5. Al salir de una estructura anidable: nivel_actual--
    6. Retornar nivel_máximo

    ## Interpretación de valores:

    Los umbrales son límites estrictos (``valor < umbral``):

    - **0-2** (``< low = 3``): **Baja** - Código plano y fácil de leer
    - **3-5** (``< medium = 6``): **Media** - Considerar refactoring para mejorar legibilidad
    - **6-8** (``< high = 9``): **Alta** - Código difícil de seguir, refactoring recomendado
    - **9+**: **Muy alta** - Código muy complejo, refactoring urgente

    ## ¿Cuándo se aplica?

    **✅ FUNCIONES**: Aplicación principal y más útil
    - Mide la complejidad estructural de la lógica de la función
    - Identifica funciones con demasiada lógica anidada
    - Útil para establecer límites de complejidad en revisiones
    - Correlaciona fuertemente con dificultad de mantenimiento

    **✅ CLASES**: Aplicación agregada valiosa
    - Analiza cada método individualmente (sin los stubs ``@overload``)
    - Proporciona estadísticas (máximo, promedio, mínimo) para toda la clase
    - Ayuda a identificar clases con métodos muy complejos

    **❌ MÓDULOS Y PROYECTOS**: la métrica no los calcula directamente
    (``calculate_module`` y ``calculate_project`` devuelven ``None``); los informes los
    agregan a partir de los valores de sus funciones y métodos.

    ## Ejemplo de cálculo:

    ```python
    def ejemplo_anidamiento():         # Nivel base = 0
        if True:                       # Nivel 1
            for i in range(10):        # Nivel 2
                if i % 2 == 0:         # Nivel 3
                    try:               # Nivel 4
                        with open('file') as f:  # Nivel 5 ← Máximo
                            if f.readable():     # Nivel 6 ← Nuevo máximo
                                print(f.read())
                    except IOError:    # Nivel 4 (vuelve al try)
                        pass
        # Profundidad máxima = 6
    ```

    ## Diferencias con otras métricas:

    | Métrica | Enfoque | Considera |
    |---------|---------|-----------|
    | **Profundidad** | Estructura física | Solo anidamiento |
    | **Ciclomática** | Caminos de ejecución | Decisiones + bucles |
    | **Cognitiva** | Dificultad mental | Anidamiento + complejidad |

    ## Beneficios de usar esta métrica:
    - Fácil de entender y calcular
    - Correlaciona directamente con legibilidad
    - Identifica código que necesita extracción de métodos
    - Útil para establecer estándares de codificación
    - Complementa bien otras métricas de complejidad

    ## Estrategias de refactoring para alta profundidad:
    - **Extracción de métodos**: Crear métodos auxiliares para lógica anidada
    - **Early returns**: Usar return temprano para reducir anidamiento
    - **Guard clauses**: Usar condiciones de guarda para validaciones
    - **Patrones de estrategia**: Reemplazar if-else anidados con polimorfismo
    - **Funciones de orden superior**: Usar map, filter, reduce para bucles anidados

    ## Referencias:
    - Halstead, M. H. (1977). "Elements of Software Science"
    - IEEE Standard 982.1-2005 for Software Engineering
    - Martin, R. C. (2008). "Clean Code: A Handbook of Agile Software Craftsmanship"
    """

    NAME = "nesting_depth"
    DESCRIPTION = (
        "Mide la profundidad máxima de anidamiento de estructuras de control en el código."
    )
    # Basado en mejores prácticas de legibilidad de código.
    DEFAULT_THRESHOLDS = {
        "low": 3.0,
        "medium": 6.0,
        "high": 9.0,
    }

    def calculate_function(self, function: Function) -> float:
        """Calcula la profundidad máxima de anidamiento para una función.

        Calcula analizando directamente el nodo AST para encontrar la máxima
        profundidad de anidamiento de estructuras de control.

        Args:
            function: Función a analizar.

        Returns:
            float: Profundidad máxima de anidamiento.
        """
        logger.debug(f"Calculando profundidad de anidamiento para función: {function.name}")

        # Calcular directamente desde el nodo AST si está disponible
        if function.astroid_node is not None:
            max_depth = self._calculate_nesting_from_ast(function.astroid_node)
            return float(max_depth)

        # Fallback: función sin AST detectable
        logger.debug(f"No hay nodo AST disponible para {function.name}")
        return 0.0

    def _calculate_nesting_from_ast(self, func_node) -> int:
        """Calcula la profundidad de anidamiento directamente desde el AST.

        Las funciones y clases anidadas no se recorren ni suman a la función contenedora.
        El recorrido usa una pila explícita para soportar árboles muy profundos sin
        ``RecursionError``.

        Args:
            func_node: Nodo de función (o lambda) de Astroid.

        Returns:
            int: Profundidad máxima de anidamiento.
        """
        max_depth = 0
        pending: list[tuple[astroid_nodes.NodeNG, int]] = [
            (stmt, 0) for stmt in iter_function_body(func_node)
        ]

        while pending:
            node, current_depth = pending.pop()
            if isinstance(node, _NESTED_DEF_NODES):
                continue
            max_depth = max(max_depth, current_depth)

            if isinstance(node, astroid_nodes.If):
                _enqueue_if(node, current_depth, pending)
                continue

            if isinstance(node, astroid_nodes.Match):
                max_depth = max(max_depth, current_depth + 1)
                _enqueue_match(node, current_depth, pending)
                continue

            header: tuple[astroid_nodes.NodeNG, ...] = ()
            if isinstance(node, _NESTING_NODES):
                header = _header_expressions(node)
                pending.extend((expr, current_depth) for expr in header)
                current_depth += 1
                max_depth = max(max_depth, current_depth)

            for child in node.get_children():
                if not any(child is expr for expr in header):
                    pending.append((child, current_depth))

        return max_depth

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de profundidad de anidamiento para una clase.

        Analiza cada método de la clase individualmente para calcular estadísticas
        útiles de la clase, pero no suma total que no sería comparable con umbrales.
        Los stubs ``@overload`` no tienen implementación y no se cuentan.

        Args:
            cls: Clase a analizar.

        Returns:
            Dict[str, float]: Diccionario con estadísticas de profundidad de la clase.
        """
        logger.debug(f"Calculando profundidad de anidamiento para clase: {cls.name}")

        methods = non_overload_methods(cls)
        if not methods:
            return {
                "max_depth": 0.0,
                "avg_depth": 0.0,
                "min_depth": 0.0,
                "method_count": 0.0,
                "high_nesting_methods": 0.0,
            }

        depths = []

        # Calcular profundidad para cada método
        for method in methods:
            method_depth = self.calculate_function(method)
            depths.append(method_depth)

        # Solo estadísticas útiles
        result = {
            "max_depth": max(depths),
            "avg_depth": sum(depths) / len(depths),
            "min_depth": min(depths),
            "method_count": float(len(methods)),
            "high_nesting_methods": self.count_high_values(depths),
        }

        return result

    @staticmethod
    def aggregate_result(
        result: float | dict[str, float] | None, entity_type: str | None = None
    ) -> float | None:
        return aggregate_with_keys(result, ("max_depth", "total"))
