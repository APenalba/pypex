"""Módulo para calcular la complejidad cognitiva."""

from collections.abc import Iterable
from itertools import pairwise

from astroid import nodes as astroid_nodes

from pypex.metrics._ast_utils import (
    _COMPREHENSION_NODES,
    _NESTED_DEF_NODES,
    is_elif_branch,
    iter_function_body,
    non_overload_methods,
    walk_function_body,
)
from pypex.metrics.base import BaseMetric
from pypex.parser.code_entities import Class, Function
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)


def _method_receivers(func_node: astroid_nodes.FunctionDef) -> set[str]:
    """Nombres con los que un método se llama a sí mismo: su primer parámetro y su clase.

    ``@staticmethod`` no recibe instancia ni clase, así que solo cuenta el nombre de la
    clase (``Clase.metodo()``). La clase es el ámbito que contiene la definición, aunque
    el método esté dentro de un bloque ``if``/``try`` del cuerpo de la clase.
    """
    receivers = {func_node.parent.frame().name}
    positional = [*func_node.args.posonlyargs, *(func_node.args.args or [])]
    if positional and func_node.type != "staticmethod":
        receivers.add(positional[0].name)
    return receivers


def _calls_itself(call: astroid_nodes.Call, func_node: astroid_nodes.FunctionDef) -> bool:
    """Indica si ``call`` es una llamada directa de la función ``func_node`` a sí misma.

    En una función, ``nombre()`` solo es recursiva si el nombre se resuelve a la propia
    definición (no a una variable o función local que la oculte). En un método,
    ``nombre()`` no lo es (el ámbito de clase no es visible): solo ``self.nombre()``,
    ``cls.nombre()`` o ``Clase.nombre()``. Un método definido dentro de un ``if`` o un
    ``try`` del cuerpo de la clase sigue siendo un método.
    """
    if func_node.is_method():
        return _is_receiver_call(call.func, func_node)
    return _is_name_call(call.func, func_node)


def _is_receiver_call(callee: astroid_nodes.NodeNG, func_node: astroid_nodes.FunctionDef) -> bool:
    """``self.<nombre>``, ``cls.<nombre>`` o ``Clase.<nombre>`` del propio método."""
    match callee:
        case astroid_nodes.Attribute(expr=astroid_nodes.Name(name=receiver), attrname=attrname):
            return attrname == func_node.name and receiver in _method_receivers(func_node)
        case _:
            return False


def _is_name_call(callee: astroid_nodes.NodeNG, func_node: astroid_nodes.FunctionDef) -> bool:
    """``<nombre>`` que se resuelve a la propia definición de la función."""
    if not isinstance(callee, astroid_nodes.Name) or callee.name != func_node.name:
        return False
    _, definitions = callee.lookup(callee.name)
    return func_node in definitions


def _is_directly_recursive(func_node: astroid_nodes.NodeNG) -> bool:
    """Indica si una función o método se llama directamente a sí mismo en su cuerpo."""
    if not isinstance(func_node, astroid_nodes.FunctionDef):  # incluye AsyncFunctionDef
        return False
    return any(
        isinstance(node, astroid_nodes.Call) and _calls_itself(node, func_node)
        for node in walk_function_body(func_node)
    )


class CognitiveComplexity(BaseMetric):
    """Calcula la complejidad cognitiva de código Python.

    ## ¿Qué es la Complejidad Cognitiva?

    La complejidad cognitiva es una métrica de software desarrollada por SonarSource que mide
    qué tan difícil es entender el flujo de control de un código. A diferencia de la complejidad
    ciclomática, la complejidad cognitiva considera el anidamiento y la dificultad mental
    de seguir el flujo del código.

    ## ¿Cómo se calcula?

    Se sigue la especificación de SonarSource (Campbell, 2018) con tres tipos de incremento:

    ### Incremento estructural (+1 + nivel de anidamiento):
    - `if` (el primero de una cadena) y expresión condicional `a if c else b`
    - `for` / `async for` / `while`
    - cada `except` / `except*`
    - `match` (una sola vez; cada `case` suma +0)
    - en una comprensión, cada cláusula `for` y cada filtro `if`, igual que el código
      equivalente con bucles e `if` anidados: cada cláusula anida a las siguientes
      (`[x for x in xs]` → +1; `[y for x in xs if x for y in x]` → 1 + 2 + 3 = +6)

    ### Incremento híbrido (+1 sin penalización de anidamiento):
    - cada `elif` y el `else` de un `if`
    - el `else` de `for` / `while` / `try`
    - cada guarda `if` de un `case` (`case x if cond:`)

    ### Incremento fundamental (+1):
    - cada secuencia de operadores booleanos iguales leída de izquierda a derecha:
      `a and b and c` → +1, `a and b or c` → +2, `a and (b or c) and d` → +3
    - la recursión directa: +1 (una sola vez) si la función se llama a sí misma por su
      nombre, o un método mediante `self.<nombre>()`, `cls.<nombre>()` o
      `Clase.<nombre>()`. La recursión indirecta (`a` → `b` → `a`) no se detecta.

    ### Estructuras que incrementan el anidamiento de su cuerpo:
    - `if` / `elif` / `else`, expresión condicional y lambdas en línea (los valores
      por defecto de una lambda se evalúan fuera de ella, al nivel de la expresión)
    - cada cláusula `for` / `if` de una comprensión (para las cláusulas siguientes y la
      expresión del elemento)
    - `for` / `while` (y su `else`)
    - `except` y `else` de `try` (el cuerpo de `try` y `finally` no anidan)
    - cada `case` de un `match`

    Las condiciones de `if` / `elif` / expresión condicional, las guardas de `case` y las
    cabeceras de los bucles se evalúan al nivel de la estructura, no dentro de ella.
    Las funciones y clases anidadas no se suman a la función contenedora.

    ### Algoritmo paso a paso:
    1. Recorrer el cuerpo de la función empezando en nivel de anidamiento 0
    2. Para cada incremento estructural: sumar 1 + nivel_anidamiento
    3. Para cada incremento híbrido o fundamental: sumar 1
    4. Al entrar en el cuerpo de una estructura anidable: incrementar nivel_anidamiento
    5. Al salir de ella: decrementar nivel_anidamiento

    ## Interpretación de valores:

    Los umbrales son límites estrictos (``valor < umbral``):

    - **0-14** (``< low = 15``): **Baja** - Código fácil de entender
    - **15-24** (``< medium = 25``): **Media** - Considerar simplificar
    - **25-49** (``< high = 50``): **Alta** - Difícil de entender, refactoring recomendado
    - **50+**: **Muy alta** - Extremadamente difícil, refactoring urgente

    ## ¿Cuándo se aplica?

    **✅ FUNCIONES**: Aplicación principal y más valiosa
    - Mide la dificultad cognitiva de entender una función específica
    - Identifica funciones que necesitan simplificación
    - Mejor predictor de dificultad de mantenimiento que la complejidad ciclomática
    - Útil para establecer límites en revisiones de código

    **✅ CLASES**: estadísticas (media, máximo, mínimo) de la complejidad de sus
    métodos, sin contar los stubs ``@overload``; una clase sin métodos devuelve todo 0.

    **❌ MÓDULOS Y PROYECTOS**: la métrica no los calcula directamente
    (``calculate_module`` y ``calculate_project`` devuelven ``None``).

    ## Diferencias con Complejidad Ciclomática:

    | Aspecto | Ciclomática | Cognitiva |
    |---------|-------------|-----------|
    | **Anidamiento** | No considera | Penaliza fuertemente |
    | **else/elif** | Solo cuenta elif | elif y else suman +1 sin anidamiento |
    | **Operadores booleanos** | Cuenta todos | Solo secuencias |
    | **switch/match** | Cuenta cases | Cuenta solo la estructura |
    | **Enfoque** | Caminos de ejecución | Dificultad mental |

    ## Ejemplo de cálculo:

    ```python
    def ejemplo_cognitiva(items):           # Base = 0
        total = 0
        if len(items) > 0:                  # +1 (estructural) + 0 (nivel 0) = 1
            for item in items:              # +1 (estructural) + 1 (nivel 1) = 2
                if item.is_valid():         # +1 (estructural) + 2 (nivel 2) = 3
                    if item.process():      # +1 (estructural) + 3 (nivel 3) = 4
                        total += item.value
                    else:                   # +1 (híbrido)
                        logger.warning("Failed")
                elif item.is_special():     # +1 (híbrido)
                    total += item.special_value
        return total
    # Complejidad cognitiva total = 1 + 2 + 3 + 4 + 1 + 1 = 12
    ```

    ## Beneficios de usar esta métrica:
    - Mejor correlación con la percepción humana de complejidad
    - Identifica código realmente difícil de entender
    - Enfoque en la legibilidad y mantenibilidad
    - Útil para establecer estándares de código
    - Complementa la complejidad ciclomática

    ## Referencias:
    - Campbell, G. A. (2018). "Cognitive Complexity: An Overview and Evaluation"
    - SonarSource White Paper on Cognitive Complexity
    - ISO/IEC 25023:2016 Systems and software engineering
    """

    NAME = "cognitive_complexity"
    DESCRIPTION = "Mide la dificultad de comprensión del código para los desarrolladores."
    # Basado en SonarSource (límites estrictos, ``valor < umbral``):
    DEFAULT_THRESHOLDS = {
        "low": 15.0,  # 0-14: fácil de entender
        "medium": 25.0,  # 15-24: moderadamente complejo
        "high": 50.0,  # 25-49: difícil de entender; 50+: muy difícil
    }

    def _calculate_cognitive_complexity_astroid(
        self, node: astroid_nodes.NodeNG, nesting_level: int = 0
    ) -> int:
        """Calcula la complejidad cognitiva de un nodo Astroid según SonarSource.

        Usa una pila explícita para soportar árboles profundos (p. ej. cadenas largas
        de operadores binarios o expresiones ternarias anidadas) sin ``RecursionError``.

        Args:
            node: Nodo Astroid a analizar.
            nesting_level: Nivel de anidamiento actual.

        Returns:
            int: Complejidad cognitiva.
        """
        complexity = 0
        pending: list[tuple[astroid_nodes.NodeNG, int]] = [(node, nesting_level)]
        while pending:
            current, level = pending.pop()
            if isinstance(current, _NESTED_DEF_NODES):
                continue
            if isinstance(current, _COMPREHENSION_NODES):
                complexity += self._enqueue_comprehension(current, level, pending)
                continue
            match current:
                case astroid_nodes.Lambda():
                    defaults = [
                        *current.args.defaults,
                        *(default for default in current.args.kw_defaults if default is not None),
                    ]
                    pending.append((current.body, level + 1))
                    pending.extend((d, level) for d in defaults)
                case astroid_nodes.If():
                    complexity += self._enqueue_if(current, level, pending)
                case astroid_nodes.IfExp():
                    complexity += 1 + level
                    pending.append((current.orelse, level + 1))
                    pending.append((current.body, level + 1))
                    pending.append((current.test, level))
                case astroid_nodes.For() | astroid_nodes.While():  # For incluye AsyncFor
                    complexity += self._enqueue_loop(current, level, pending)
                case astroid_nodes.Try() | astroid_nodes.TryStar():
                    complexity += self._enqueue_try(current, level, pending)
                case astroid_nodes.Match():
                    complexity += self._enqueue_match(current, level, pending)
                case astroid_nodes.BoolOp():
                    complexity += self._enqueue_bool_op(current, level, pending)
                case _:
                    pending.extend((child, level) for child in current.get_children())
        return complexity

    def _sum_nodes(self, nodes: Iterable[astroid_nodes.NodeNG], nesting_level: int) -> int:
        """Suma la complejidad cognitiva de varios nodos al mismo nivel de anidamiento."""
        return sum(
            self._calculate_cognitive_complexity_astroid(child, nesting_level) for child in nodes
        )

    @staticmethod
    def _enqueue_if(
        node: astroid_nodes.If,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """Complejidad de una cadena ``if / elif / else`` encolando sus subnodos."""
        complexity = 1 + nesting_level
        current = node
        while True:
            pending.append((current.test, nesting_level))
            pending.extend((stmt, nesting_level + 1) for stmt in current.body)
            if is_elif_branch(current):
                current = current.orelse[0]
                complexity += 1  # elif: incremento híbrido
                continue
            if current.orelse:
                complexity += 1  # else: incremento híbrido
                pending.extend((stmt, nesting_level + 1) for stmt in current.orelse)
            return complexity

    @staticmethod
    def _enqueue_comprehension(
        node: astroid_nodes.NodeNG,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """Comprensión: cada ``for`` y cada filtro ``if`` como su desazucarado anidado."""
        complexity = 0
        level = nesting_level
        for generator in node.generators:
            complexity += 1 + level
            pending.append((generator.iter, level))
            level += 1
            for condition in generator.ifs:
                complexity += 1 + level
                pending.append((condition, level))
                level += 1
        elements = (
            [node.key, node.value] if isinstance(node, astroid_nodes.DictComp) else [node.elt]
        )
        pending.extend((elt, level) for elt in elements)
        return complexity

    @staticmethod
    def _enqueue_loop(
        node: astroid_nodes.For | astroid_nodes.While,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """Bucle ``for``/``while``: +1 (con anidamiento), cabecera, cuerpo y ``else``."""
        complexity = 1 + nesting_level
        header_nodes = (
            [node.target, node.iter] if isinstance(node, astroid_nodes.For) else [node.test]
        )
        pending.extend((h, nesting_level) for h in header_nodes)
        pending.extend((stmt, nesting_level + 1) for stmt in node.body)
        if node.orelse:
            complexity += 1
            pending.extend((stmt, nesting_level + 1) for stmt in node.orelse)
        return complexity

    @staticmethod
    def _enqueue_match(
        node: astroid_nodes.Match,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """``match``: +1 (con anidamiento), sujeto, guardas y cuerpos de cada ``case``."""
        complexity = 1 + nesting_level
        pending.append((node.subject, nesting_level))
        for case in node.cases:
            if case.guard is not None:
                complexity += 1
                pending.append((case.guard, nesting_level))
            pending.extend((stmt, nesting_level + 1) for stmt in case.body)
        return complexity

    @staticmethod
    def _enqueue_try(
        node: astroid_nodes.Try | astroid_nodes.TryStar,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """Complejidad de ``try / except / else / finally``."""
        complexity = 0
        pending.extend((stmt, nesting_level) for stmt in node.body)
        for handler in node.handlers:
            complexity += 1 + nesting_level
            if handler.type is not None:
                pending.append((handler.type, nesting_level))
            pending.extend((stmt, nesting_level + 1) for stmt in handler.body)
        if node.orelse:
            complexity += 1
            pending.extend((stmt, nesting_level + 1) for stmt in node.orelse)
        pending.extend((stmt, nesting_level) for stmt in node.finalbody)
        return complexity

    @staticmethod
    def _enqueue_bool_op(
        node: astroid_nodes.BoolOp,
        nesting_level: int,
        pending: list[tuple[astroid_nodes.NodeNG, int]],
    ) -> int:
        """Complejidad de una expresión booleana según SonarSource (iterativa)."""
        operators: list[str] = []
        leaves: list[astroid_nodes.NodeNG] = []
        stack: list[astroid_nodes.NodeNG | str] = [node]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                operators.append(item)
            elif isinstance(item, astroid_nodes.BoolOp):
                values = item.values
                for idx in range(len(values) - 1, -1, -1):
                    stack.append(values[idx])
                    if idx > 0:
                        stack.append(item.op)
            else:
                leaves.append(item)
        sequences = 1 + sum(1 for left, right in pairwise(operators) if left != right)
        pending.extend((leaf, nesting_level) for leaf in leaves)
        return sequences

    def calculate_function(self, function: Function) -> float:
        """Calcula la complejidad cognitiva de una función.

        Esta es la aplicación principal y más valiosa de la complejidad cognitiva.
        Mide qué tan difícil es mentalmente seguir el flujo de control de la función,
        considerando tanto las estructuras de control como su anidamiento.

        Args:
            function: Función a analizar.

        Returns:
            float: Complejidad cognitiva de la función.
        """
        logger.debug(f"Calculando complejidad cognitiva para función: {function.name}")

        # Calcular directamente desde el nodo AST si está disponible
        node = function.astroid_node
        if node is not None:
            complexity = self._sum_nodes(iter_function_body(node), 0)
            # Recursión directa: incremento fundamental (SonarSource)
            return float(complexity + _is_directly_recursive(node))

        # Fallback: función sin AST detectable
        logger.debug(f"No hay nodo AST disponible para {function.name}")
        return 0.0

    def calculate_class(self, cls: Class) -> dict[str, float]:
        """Calcula estadísticas de complejidad cognitiva para una clase.

        Analiza la complejidad cognitiva de los métodos de la clase para
        proporcionar estadísticas útiles, pero no suma total.

        Args:
            cls: Clase a analizar.

        Los stubs ``@overload`` no tienen implementación y no se cuentan.

        Returns:
            Dict[str, float]: Estadísticas de complejidad cognitiva de la clase (todo 0
            si no tiene métodos).
        """
        logger.debug(f"Calculando estadísticas de complejidad cognitiva para clase: {cls.name}")

        methods = non_overload_methods(cls)
        if not methods:
            return {
                "average": 0.0,
                "max": 0.0,
                "min": 0.0,
                "method_count": 0.0,
                "high_complexity_methods": 0.0,
            }

        method_complexities = []

        # Calcular complejidad para cada método
        for method in methods:
            method_complexity = self.calculate_function(method)
            method_complexities.append(method_complexity)

        # Solo estadísticas útiles, NO suma total
        result = {
            "average": sum(method_complexities) / len(method_complexities),
            "max": max(method_complexities),
            "min": min(method_complexities),
            "method_count": float(len(methods)),
            "high_complexity_methods": self.count_high_values(method_complexities),
        }

        return result
