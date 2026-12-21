"""Utilidades compartidas por las métricas: recorrido del AST de Astroid y entidades."""

from collections.abc import Iterator

from astroid import nodes as astroid_nodes

from pypex.parser.code_entities import Class, Function, Module

# Definiciones anidadas: los recorridos se detienen en ellas para no sumar su complejidad a la
# función contenedora. Las lambdas en línea no se detienen porque forman parte de la expresión
# que las contiene.
_NESTED_DEF_NODES = (
    astroid_nodes.FunctionDef,
    astroid_nodes.AsyncFunctionDef,
    astroid_nodes.ClassDef,
)

# Expresiones de comprensión (list, dict, set y generador)
_COMPREHENSION_NODES = (
    astroid_nodes.ListComp,
    astroid_nodes.DictComp,
    astroid_nodes.SetComp,
    astroid_nodes.GeneratorExp,
)


def iter_function_body(func_node: astroid_nodes.NodeNG) -> Iterator[astroid_nodes.NodeNG]:
    """Devuelve los nodos raíz del cuerpo de una función o lambda.

    El cuerpo de una ``Lambda`` es una única expresión, no una lista de sentencias,
    así que se comprueba antes que el atributo genérico ``body``.

    Args:
        func_node: Nodo ``FunctionDef``, ``AsyncFunctionDef`` o ``Lambda``.

    Yields:
        astroid_nodes.NodeNG: Sentencias del cuerpo (o la expresión de la lambda).
    """
    if isinstance(func_node, astroid_nodes.Lambda):
        yield func_node.body
    elif hasattr(func_node, "body"):
        yield from func_node.body


def is_elif_branch(if_node: astroid_nodes.If) -> bool:
    """Indica si el ``orelse`` de un ``if`` es un ``elif``.

    ``If.has_elif_block()`` de Astroid también devuelve ``True`` para un ``else:`` cuyo
    único contenido es un ``if``; se distinguen por la columna: el ``elif`` comparte la
    columna del ``if`` y el ``if`` dentro del ``else`` está indentado.

    Args:
        if_node: Nodo ``If`` a comprobar.

    Returns:
        bool: ``True`` si la rama alternativa es un ``elif``.
    """
    if len(if_node.orelse) != 1 or not isinstance(if_node.orelse[0], astroid_nodes.If):
        return False
    child = if_node.orelse[0]
    return (
        if_node.col_offset is None
        or child.col_offset is None
        or child.col_offset == if_node.col_offset
    )


def walk_function_body(func_node: astroid_nodes.NodeNG) -> Iterator[astroid_nodes.NodeNG]:
    """Recorre todos los nodos del cuerpo de una función sin entrar en definiciones anidadas.

    Args:
        func_node: Nodo ``FunctionDef``, ``AsyncFunctionDef`` o ``Lambda``.

    Yields:
        astroid_nodes.NodeNG: Cada nodo del cuerpo (orden no garantizado).
    """
    pending = list(iter_function_body(func_node))
    while pending:
        node = pending.pop()
        if isinstance(node, _NESTED_DEF_NODES):
            continue
        yield node
        pending.extend(node.get_children())


def _iter_function_tree(func: Function) -> Iterator[Function]:
    """Recorre una función, sus funciones anidadas y los métodos de sus clases internas."""
    yield func
    for nested in func.nested_functions:
        yield from _iter_function_tree(nested)
    for inner_cls in func.inner_classes:
        yield from _iter_class_functions(inner_cls)


def _iter_class_functions(cls: Class) -> Iterator[Function]:
    """Recorre los métodos de una clase, sus funciones anidadas y sus clases internas."""
    for method in cls.methods:
        yield from _iter_function_tree(method)
    for inner_cls in cls.inner_classes:
        yield from _iter_class_functions(inner_cls)


def _iter_class_tree(cls: Class) -> Iterator[Class]:
    """Recorre una clase, las clases internas definidas en sus métodos y ``inner_classes``."""
    yield cls
    for method in cls.methods:
        yield from _iter_function_classes(method)
    for inner_cls in cls.inner_classes:
        yield from _iter_class_tree(inner_cls)


def _iter_function_classes(func: Function) -> Iterator[Class]:
    """Recorre las clases definidas dentro de una función o sus funciones anidadas."""
    for nested in func.nested_functions:
        yield from _iter_function_classes(nested)
    for inner_cls in func.inner_classes:
        yield from _iter_class_tree(inner_cls)


def iter_module_functions(module: Module) -> Iterator[Function]:
    """Funciones, funciones anidadas y métodos (incluyendo clases internas) en orden."""
    for func in module.functions:
        yield from _iter_function_tree(func)
    for cls in module.classes:
        yield from _iter_class_functions(cls)


def iter_module_classes(module: Module) -> Iterator[Class]:
    """Todas las clases de un módulo, incluyendo clases internas en clases o funciones."""
    for func in module.functions:
        yield from _iter_function_classes(func)
    for cls in module.classes:
        yield from _iter_class_tree(cls)


_OVERLOAD_DECORATORS = frozenset({"overload"})


def is_overload_function(function: Function) -> bool:
    """Indica si la función o método es un stub ``@overload`` de tipado."""
    for decorator in getattr(function, "decorators", None) or []:
        names = (decorator.name or "", decorator.qualified_name or "")
        if any(name.rsplit(".", 1)[-1] in _OVERLOAD_DECORATORS for name in names):
            return True
    return False


def non_overload_methods(cls: Class) -> list[Function]:
    """Métodos de ``cls`` excluyendo declaraciones stub ``@overload``."""
    return [method for method in cls.methods if not is_overload_function(method)]


def is_staticmethod(function: Function) -> bool:
    """Indica si la función es un ``@staticmethod`` (por decorador o por Astroid).

    Args:
        function: Función o método a comprobar.

    Returns:
        bool: ``True`` si no recibe instancia ni clase como primer argumento.
    """
    decorators = getattr(function, "decorators", None) or []
    node = getattr(function, "astroid_node", None)
    return any(_is_staticmethod_decorator(decorator) for decorator in decorators) or (
        getattr(node, "type", None) == "staticmethod"
    )


def _is_staticmethod_decorator(decorator) -> bool:
    """Indica si el decorador es ``staticmethod`` (por nombre o por nombre calificado)."""
    qualified_name = decorator.qualified_name or ""
    return decorator.name == "staticmethod" or qualified_name.endswith(".staticmethod")


_ABSTRACT_DECORATORS = frozenset(
    {"abstractmethod", "abstractproperty", "abstractclassmethod", "abstractstaticmethod"}
)


def is_abstractmethod(function: Function) -> bool:
    """Indica si la función está decorada con ``@abstractmethod`` (o sus variantes de ``abc``).

    Args:
        function: Función o método a comprobar.

    Returns:
        bool: ``True`` si algún decorador es ``abstractmethod``, ``abstractproperty``,
        ``abstractclassmethod`` o ``abstractstaticmethod``.
    """
    for decorator in getattr(function, "decorators", None) or []:
        names = (decorator.name or "", decorator.qualified_name or "")
        if any(name.rsplit(".", 1)[-1] in _ABSTRACT_DECORATORS for name in names):
            return True
    return False


def is_stub_function(function: Function) -> bool:
    """Indica si el cuerpo de la función es solo una declaración, sin implementación.

    Un cuerpo es un stub si solo contiene docstring, ``...``, ``pass`` o
    ``raise NotImplementedError`` (con o sin argumentos). Sin nodo AST no se puede
    saber y se devuelve ``False``.

    Args:
        function: Función o método a comprobar.

    Returns:
        bool: ``True`` si el cuerpo no tiene ninguna otra sentencia.
    """
    node = getattr(function, "astroid_node", None)
    if not isinstance(node, (astroid_nodes.FunctionDef, astroid_nodes.AsyncFunctionDef)):
        return False
    return all(_is_stub_statement(statement) for statement in node.body)


def _is_stub_statement(statement: astroid_nodes.NodeNG) -> bool:
    """``pass``, ``...``, una cadena suelta (docstring) o ``raise NotImplementedError``."""
    match statement:
        case astroid_nodes.Pass():
            return True
        case astroid_nodes.Expr(value=astroid_nodes.Const(value=value)):
            return value is Ellipsis or isinstance(value, str)
        case astroid_nodes.Raise(
            exc=astroid_nodes.Name(name="NotImplementedError")
            | astroid_nodes.Call(func=astroid_nodes.Name(name="NotImplementedError"))
        ):
            return True
        case _:
            return False


_TYPING_PROTOCOL_PREFIXES = frozenset({"typing", "typing_extensions"})


def is_interface_class(cls: Class) -> bool:
    """Indica si la clase es una interfaz: abstracta (``ABC``, ``ABCMeta`` o con métodos
    abstractos) o un ``Protocol`` explícito de tipado (``typing.Protocol``,
    ``typing_extensions.Protocol`` o ``Protocol[T]`` sin prefijo de otro módulo como
    ``asyncio.Protocol``).

    Args:
        cls: Clase a comprobar.

    Returns:
        bool: ``True`` si la clase declara un contrato en vez de una implementación.
    """
    if getattr(cls, "is_abstract_class", False):
        return True
    bases = getattr(cls, "base_classes", None) or []
    return any(_is_typing_protocol_base(str(base)) for base in bases)


def _is_typing_protocol_base(base: str) -> bool:
    """Indica si ``base`` corresponde a ``typing.Protocol`` (no ``asyncio.Protocol``)."""
    cleaned = base.split("[", 1)[0].strip()
    if not cleaned:
        return False
    # Astroid representa ``typing.Protocol[T]`` con un ``ClassDef`` sintético cuyo
    # ``qname()`` es ``".Protocol"`` (módulo vacío).
    if cleaned in ("Protocol", ".Protocol"):
        return True
    if "." not in cleaned:
        return False
    module_part, _, name = cleaned.rpartition(".")
    if name != "Protocol":
        return False
    root_module = module_part.split(".", 1)[0]
    return root_module in _TYPING_PROTOCOL_PREFIXES


def is_irrefutable_pattern(pattern: astroid_nodes.NodeNG | None) -> bool:
    """Indica si un patrón de ``case`` siempre coincide (no decide nada).

    Son irrefutables ``_``, un nombre de captura (``case x``), su versión con ``as``
    cuyo patrón interno es irrefutable (``case (_ as x)``) y un ``|`` con alguna
    alternativa irrefutable (``case 1 | _``).

    Args:
        pattern: Patrón del ``case`` (``MatchCase.pattern``).

    Returns:
        bool: ``True`` si el patrón es irrefutable.
    """
    if isinstance(pattern, astroid_nodes.MatchAs):
        return pattern.pattern is None or is_irrefutable_pattern(pattern.pattern)
    if isinstance(pattern, astroid_nodes.MatchOr):
        return any(is_irrefutable_pattern(alternative) for alternative in pattern.patterns)
    return False
