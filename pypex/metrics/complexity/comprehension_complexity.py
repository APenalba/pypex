"""Módulo para calcular la métrica de complejidad de comprensión."""

from pypex.metrics._ast_utils import (
    _COMPREHENSION_NODES,
    _NESTED_DEF_NODES,
    iter_function_body,
    non_overload_methods,
    walk_function_body,
)
from pypex.metrics.base import BaseMetric
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)


def _has_comprehension(function: Function) -> bool:
    """Indica si el cuerpo de la función (sin definiciones anidadas) usa comprensiones."""
    node = function.astroid_node
    if node is None:
        return False
    return any(isinstance(child, _COMPREHENSION_NODES) for child in walk_function_body(node))


class ComprehensionComplexityMetric(BaseMetric):
    """Calcula la complejidad de expresiones de comprensión.

    ## ¿Qué es la Complejidad de Comprensión?

    Esta métrica mide la complejidad de las expresiones de comprensión (list, dict, set, generator)
    en Python. Las comprensiones pueden volverse complejas con múltiples iteradores, condiciones
    anidadas y lógica condicional, lo que afecta la legibilidad y mantenibilidad del código.

    ### Tipos de Comprensiones:
    - **List Comprehensions**: [x for x in items if condition]
    - **Dict Comprehensions**: {k: v for k, v in items if condition}
    - **Set Comprehensions**: {x for x in items if condition}
    - **Generator Expressions**: (x for x in items if condition)

    ### Factores de Complejidad:
    - **Número de condiciones if**: Cada condición incrementa complejidad
    - **Iteradores anidados**: for dentro de for incrementa exponencialmente
    - **Nivel de anidamiento**: Profundidad de estructuras anidadas
    - **Operaciones complejas**: Transformaciones complejas en la expresión

    ## ¿Cómo se calcula?

    ### Fórmula:
    Comprehension Complexity = sum(condition_count + extra_for_count for each comprehension)

    ### Elementos que contribuyen:
    - **condition_count**: Número de cláusulas if en cada comprensión
    - **extra_for_count**: Cláusulas for además de la primera
      (`[x for row in m for x in row]` suma 1; un único for sin if suma 0)
    - **Comprensiones anidadas**: Se suman todas las condiciones
    - **Múltiples comprensiones**: Se agregan todas en la función

    ## Interpretación de valores:

    Los umbrales son límites estrictos (``valor < umbral``):

    - **0-1** (``< low = 2``): Sin comprensiones o comprensiones simples
    - **2-4** (``< medium = 5``): Comprensiones moderadas, revisar claridad
    - **5-7** (``< high = 8``): Comprensiones complejas, considerar refactoring
    - **8+**: Muy complejas

    ## Ejemplo de cálculo:

    ```python
    def ejemplo_simple():  # Comprehension = 1
        result = [x for x in range(10) if x > 5]  # 1 condición
        return result

    def ejemplo_complejo():  # Comprehension = 4
        # 2 condiciones en primera comprensión
        result1 = [x for x in range(10) if x > 5 if x < 8]  # 2
        # 2 condiciones en segunda comprensión
        result2 = {k: v for k, v in items.items() if k if v}  # 2
        return result1, result2
    ```

    ## Beneficios:
    - **Mejora legibilidad**: Identifica comprensiones difíciles de leer
    - **Facilita debugging**: Comprensiones simples son más fáciles de debuggear
    - **Optimización**: Comprensiones complejas pueden necesitar optimización
    - **Mantenibilidad**: Código más claro es más fácil de mantener

    ## Referencias:
    - PEP 202 - List Comprehensions
    - PEP 274 - Dict Comprehensions
    - PEP 289 - Generator Expressions
    """

    NAME = "comprehension_complexity"
    DESCRIPTION = "Mide la complejidad de expresiones de comprensión basada en condiciones."
    # Basado en dificultad de comprensión de sintaxis Python.
    DEFAULT_THRESHOLDS = {
        "low": 2.0,
        "medium": 5.0,
        "high": 8.0,
    }

    def calculate_function(self, function: Function) -> float:
        """Calcula la complejidad de comprensión de una función.

        Analiza directamente el nodo AST para encontrar comprensiones
        y contar sus condiciones if.

        Args:
            function: Función a analizar.

        Returns:
            float: Complejidad total de comprensiones.
        """
        logger.debug(f"Calculando complejidad de comprensión para función: {function.name}")

        # Calcular directamente desde el nodo AST si está disponible
        if function.astroid_node is not None:
            complexity = self._calculate_comprehension_complexity_from_ast(function.astroid_node)
            return float(complexity)

        # Fallback: función sin AST detectable
        logger.debug(f"No hay nodo AST disponible para {function.name}")
        return 0.0

    def _calculate_comprehension_complexity_from_ast(self, func_node) -> int:
        """Calcula la complejidad de comprensiones directamente desde el AST.

        Args:
            func_node: Nodo de función de Astroid.

        Returns:
            int: Complejidad total de comprensiones.
        """
        total_complexity = 0

        def count_comprehension_conditions(node):
            nonlocal total_complexity
            if isinstance(node, _NESTED_DEF_NODES):
                return

            if isinstance(node, _COMPREHENSION_NODES):
                # Cada filtro if y cada for adicional al primero
                conditions = sum(len(generator.ifs) for generator in node.generators)
                total_complexity += conditions + max(0, len(node.generators) - 1)

            for child in node.get_children():
                count_comprehension_conditions(child)

        for stmt in iter_function_body(func_node):
            count_comprehension_conditions(stmt)

        return total_complexity

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de complejidad de comprensión para una clase.

        ``methods_with_comprehensions`` cuenta los métodos que usan alguna comprensión,
        aunque sea simple y su complejidad valga 0. Los stubs ``@overload`` no tienen
        implementación y no se cuentan.
        """
        logger.debug(f"Calculando complejidad de comprensión para clase: {cls.name}")

        methods = non_overload_methods(cls)
        if not methods:
            return {
                "average": 0.0,
                "max": 0.0,
                "method_count": 0.0,
                "methods_with_comprehensions": 0.0,
            }

        method_comprehensions = []
        methods_with_comprehensions = 0

        for method in methods:
            method_comp = self.calculate_function(method)
            method_comprehensions.append(method_comp)
            # Una comprensión simple ([x for x in items]) puntúa 0 pero existe
            methods_with_comprehensions += _has_comprehension(method)

        result = {
            "average": sum(method_comprehensions) / len(method_comprehensions),
            "max": max(method_comprehensions),
            "method_count": float(len(methods)),
            "methods_with_comprehensions": float(methods_with_comprehensions),
        }

        return result
