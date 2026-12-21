"""Pasos del análisis de un archivo: lectura, parseo y construcción del resultado.

Funciones que usa ``Analyzer`` para analizar un archivo: leen el código una sola vez,
construyen la entidad de módulo con Astroid, recurren al AST estándar si Astroid falla
y registran los errores en el ``FileAnalysisResult``.

En el análisis en paralelo, la entidad de módulo viaja entre procesos sin sus nodos de
Astroid (``detach_module_entity``), que no se pueden serializar; el proceso principal
vuelve a parsear el archivo y los asigna de nuevo (``attach_module_entity``). El proceso
la serializa una sola vez (``pack_module_entity``) y el principal la recupera con
``unpack_module_entity``.
"""

from __future__ import annotations

import dataclasses
import io
import pickle
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from astroid import nodes as astroid_nodes

from pypex.core.interfaces import IASTParser, IFileProcessor
from pypex.core.results import AnalysisError, ErrorSeverity, FileAnalysisResult
from pypex.parser.astroid_visitor import AstroidNodeVisitor
from pypex.parser.code_entities import CodeEntity
from pypex.parser.code_entities import Module as ModuleEntity
from pypex.parser.node_visitor import ASTNodeVisitor
from pypex.services.logging_service import get_logger

if TYPE_CHECKING:
    from pypex.metrics.engine import MetricsEngine

logger = get_logger(__name__)


# --- Lectura del archivo ---------------------------------------------------------------


def count_lines(source: str) -> int:
    """Cuenta líneas como al iterar el archivo (solo ``\\n`` separa líneas).

    ``str.splitlines()`` también corta en ``\\f``, ``\\x1c``, ``\\u2028``..., lo que
    desalinearía el conteo con los números de línea de astroid.
    """
    if not source:
        return 0
    return source.count("\n") + (0 if source.endswith("\n") else 1)


def _split_lines(source: str) -> list[str]:
    """Divide el código en líneas conservando el salto (equivale a ``readlines()``)."""
    return io.StringIO(source).readlines()


def _count_file_lines(path: Path) -> int:
    """Cuenta las líneas leyendo el archivo ignorando errores de codificación."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def _source_kwargs(source: str | None) -> dict[str, str]:
    """Argumentos para reutilizar el código ya leído en el parser, si lo hay."""
    return {"source": source} if source is not None else {}


def _astroid_kwargs(source: str | None, project_root: Path | None) -> dict[str, Any]:
    """Argumentos de ``parse_with_astroid``: código ya leído y raíz del proyecto, si los hay.

    ``project_root`` solo se pasa al analizar un proyecto, de modo que el análisis de
    un archivo suelto llama al parser exactamente igual que antes.
    """
    kwargs: dict[str, Any] = dict(_source_kwargs(source))
    if project_root is not None:
        kwargs["project_root"] = project_root
    return kwargs


def _read_source(parser: IASTParser, path: Path) -> str | None:
    """Lee el archivo una sola vez a través del parser; ``None`` si no es posible.

    Si la lectura falla (p. ej. codificación inválida), el parseo posterior
    vuelve a intentarlo y registra el error con su severidad.
    """
    try:
        source = parser.read_source(path)
    except Exception as e:
        logger.debug(f"No se pudo leer {path} por adelantado: {e}")
        return None
    return source if isinstance(source, str) else None


def _read_file_info(parser: IASTParser, path: Path) -> tuple[int, int, str | None]:
    """Devuelve tamaño, número de líneas y código fuente (None si no se pudo leer).

    El código fuente se lee una sola vez y se reutiliza en el conteo de líneas,
    el parseo con astroid, el visitor y el fallback a AST estándar.
    """
    file_size = 0
    line_count = 0
    source: str | None = None
    try:
        if path.exists():
            file_size = path.stat().st_size
            source = _read_source(parser, path)
            line_count = count_lines(source) if source is not None else _count_file_lines(path)
    except Exception:
        pass
    return file_size, line_count, source


def module_name(path: Path, project_root: Path | None = None) -> str:
    """Nombre de módulo de ``path``: el mismo con el que lo parsea Astroid.

    Un ``__init__.py`` toma el nombre de su paquete (``pkg``, no ``__init__``) y un
    módulo dentro de paquetes, su nombre con puntos (``pkg.sub.mod``); fuera de un
    paquete se usa la ruta relativa a ``project_root`` o, si no la hay, el nombre del
    archivo.
    """
    # Importado aquí: ``pypex.parser.ast_parser`` importa ``pypex.core`` (ciclo)
    from pypex.parser.ast_parser import resolve_module_name

    try:
        name = resolve_module_name(path, project_root)
    except (OSError, RuntimeError, ValueError):
        name = ""
    return name or path.stem


def new_file_result(
    parser: IASTParser, path: Path, project_root: Path | None = None
) -> tuple[FileAnalysisResult, str | None]:
    """Resultado vacío de ``path`` (tamaño y líneas) y su código fuente, si se pudo leer."""
    file_size, line_count, source = _read_file_info(parser, path)
    result = FileAnalysisResult(
        file_path=path,
        module_name=module_name(path, project_root),
        file_size=file_size,
        line_count=line_count,
    )
    return result, source


def failed_file_result(path: Path, message: str, component: str) -> FileAnalysisResult:
    """Resultado de ``path`` con un error crítico, sin leer su contenido.

    Se usa para archivos que no superan la validación (no existen o no son ``.py``):
    así no se cargan en memoria archivos arbitrarios (p. ej. binarios grandes).
    """
    try:
        file_size = path.stat().st_size if path.is_file() else 0
    except OSError:
        file_size = 0
    result = FileAnalysisResult(
        file_path=path, module_name=module_name(path), file_size=file_size, line_count=0
    )
    add_file_error(result, message, ErrorSeverity.CRITICAL, component)
    return result


# --- Validación ------------------------------------------------------------------------


def file_validation_error(path: Path) -> str | None:
    """Motivo por el que ``path`` no se puede analizar como archivo Python, o None."""
    if not path.exists() or not path.is_file():
        return f"El archivo {path} no existe o no es un archivo."
    if path.suffix != ".py":
        return f"El archivo {path} no es un archivo Python."
    return None


def single_file_exclusion(file_processor: IFileProcessor, path: Path) -> str | None:
    """Motivo por el que se descarta un ``.py`` analizado en solitario, o None.

    Los archivos sueltos también respetan ``--ignore`` y ``--max-file-size``.
    """
    if path.suffix != ".py" or file_processor.should_ignore(path, path.parent) is not True:
        return None
    return _exclusion_reason(file_processor, path)


def _exclusion_reason(file_processor: IFileProcessor, path: Path) -> str:
    """Mensaje que explica por qué se descarta un archivo individual."""
    max_size = getattr(file_processor, "max_file_size", None)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    if isinstance(max_size, int) and size > max_size:
        return (
            f"El archivo {path} no se analiza: su tamaño ({size} bytes) "
            f"supera el máximo permitido ({max_size} bytes)."
        )
    return f"El archivo {path} no se analiza: coincide con un patrón de exclusión."


# --- Errores ---------------------------------------------------------------------------


def _extract_error_line(exc: BaseException | None) -> int | None:
    """Primera línea positiva asociada a una excepción de parseo o a su causa."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for candidate in (current, getattr(current, "error", None)):
            lineno = getattr(candidate, "lineno", None)
            if isinstance(lineno, int) and not isinstance(lineno, bool) and lineno > 0:
                return lineno
        current = current.__cause__ or current.__context__
    return None


def add_file_error(
    result: FileAnalysisResult,
    message: str,
    severity: ErrorSeverity,
    component: str,
    line_number: int | None = None,
) -> None:
    """Registra en ``result`` un error del análisis de su archivo."""
    result.errors.append(
        AnalysisError(
            message=message,
            severity=severity,
            component=component,
            file_path=str(result.file_path),
            line_number=line_number,
        )
    )


# --- Parseo y métricas -----------------------------------------------------------------


def build_module_entity(
    parser: IASTParser, path: Path, source: str | None, project_root: Path | None = None
) -> ModuleEntity | None:
    """Parsea ``path`` con Astroid y construye su entidad de módulo.

    ``project_root`` (al analizar un proyecto) da a los módulos fuera de un paquete
    clásico un nombre relativo a la raíz para resolver los imports del proyecto.
    """
    astroid_tree_root = parser.parse_with_astroid(
        str(path), **_astroid_kwargs(source, project_root)
    )
    astroid_visitor = AstroidNodeVisitor(
        astroid_tree_root,
        str(path),
        source_lines=_split_lines(source) if source is not None else None,
    )
    return astroid_visitor.analyze()


def rebuild_module_entity(
    parser: IASTParser, path: Path, project_root: Path | None = None
) -> ModuleEntity | None:
    """Vuelve a construir la entidad de módulo de ``path``; None (con aviso) si falla.

    Lee y parsea el archivo igual que ``analyze_file`` (mismo código fuente y misma
    raíz de proyecto), de modo que la entidad es idéntica a la del primer análisis.
    """
    try:
        return build_module_entity(parser, path, _read_source(parser, path), project_root)
    except Exception as e:
        logger.warning(f"No se pudo recopilar entidad de módulo para {path}: {e}")
        return None


def _memoization_scope(engine: MetricsEngine) -> AbstractContextManager[Any]:
    """Ámbito de memoización del motor, o uno vacío si el motor no lo ofrece.

    Los motores sin un ``memoization_scope`` que devuelva un gestor de contexto
    (p. ej. dobles de prueba) se usan sin memoización.
    """
    factory = getattr(engine, "memoization_scope", None)
    scope = factory() if callable(factory) else None
    return scope if isinstance(scope, AbstractContextManager) else nullcontext()


def apply_module_metrics(
    engine: MetricsEngine, module_entity: ModuleEntity, result: FileAnalysisResult
) -> None:
    """Rellena las métricas del módulo y sus entidades (funciones y clases).

    Ambas llamadas comparten un mismo ámbito de memoización del motor, de modo que
    cada métrica calcula cada entidad del archivo una sola vez.
    """
    with _memoization_scope(engine):
        result.module_metrics = engine.calculate_all_for_module(module_entity)
        result.entities = engine.get_entities_from_module(module_entity)


# Componente del fallo del análisis avanzado -> prefijo del mensaje de error
_FALLBACK_MESSAGES = {
    "astroid_parser": "Astroid analysis failed",
    "metrics_engine": "Metrics calculation failed",
}


def apply_ast_fallback(
    parser: IASTParser,
    source: str | None,
    result: FileAnalysisResult,
    astroid_error: Exception,
    component: str = "astroid_parser",
) -> None:
    """Registra el fallo del análisis avanzado y extrae métricas básicas con AST estándar.

    ``component`` indica qué falló: el parseo con Astroid (``astroid_parser``) o el
    cálculo de métricas sobre el árbol ya construido (``metrics_engine``). En ambos casos
    el archivo queda marcado con un error (``ErrorSeverity.ERROR``) para que nunca pase
    silenciosamente como ``Correcto`` / puntuación 100 cuando no se calcularon métricas;
    si el AST estándar puede parsearlo, igualmente se conservan sus ``basic_ast_data``.
    """
    path = result.file_path
    logger.warning(
        f"No se pudo realizar análisis avanzado ({component}) para {path}: {astroid_error}. "
        f"Utilizando AST estándar como alternativa."
    )
    prefix = _FALLBACK_MESSAGES.get(component, "Advanced analysis failed")
    astroid_line = _extract_error_line(astroid_error)

    try:
        ast_tree = parser.parse_file(str(path), **_source_kwargs(source))
        ast_visitor = ASTNodeVisitor()
        ast_visitor.visit(ast_tree)
        result.basic_ast_data = ast_visitor.get_metrics()
    except Exception as e_ast:
        logger.error(f"Fallback a AST estándar también falló para {path}: {e_ast}")
        add_file_error(
            result,
            f"AST fallback failed: {e_ast}",
            ErrorSeverity.ERROR,
            "ast_parser",
            line_number=_extract_error_line(e_ast) or astroid_line,
        )
        return

    add_file_error(
        result,
        f"{prefix}: {astroid_error}",
        ErrorSeverity.ERROR,
        component,
        line_number=astroid_line,
    )


# --- Entidades de módulo entre procesos ------------------------------------------------

# Nodos de Astroid que pueden ser el ``astroid_node`` de una entidad de código
_ENTITY_NODE_TYPES = (
    astroid_nodes.Module,
    astroid_nodes.FunctionDef,
    astroid_nodes.AsyncFunctionDef,
    astroid_nodes.Lambda,
    astroid_nodes.ClassDef,
)


@dataclasses.dataclass
class DetachedModule:
    """Entidad de módulo sin nodos de Astroid, serializable entre procesos.

    Attributes:
        module: La entidad sin nodos, o None si no se pudo separar (hay que reconstruirla).
        node_refs: Cada entidad con la posición de su nodo en ``_tree_nodes``.
        node_count: Número de nodos del árbol, para comprobar que el árbol reparseado
            es el mismo.
    """

    module: ModuleEntity | None
    node_refs: list[tuple[CodeEntity, int]] = dataclasses.field(default_factory=list)
    node_count: int = 0


def _tree_nodes(tree: astroid_nodes.NodeNG) -> list[astroid_nodes.NodeNG]:
    """Nodos del árbol que pueden pertenecer a una entidad, en orden determinista."""
    return list(tree.nodes_of_class(_ENTITY_NODE_TYPES))


def _iter_code_entities(entity: CodeEntity) -> Iterator[CodeEntity]:
    """``entity`` y, recursivamente, las entidades de sus campos (listas incluidas)."""
    yield entity
    for entity_field in dataclasses.fields(entity):
        value = getattr(entity, entity_field.name)
        for child in value if isinstance(value, list) else (value,):
            if isinstance(child, CodeEntity):
                yield from _iter_code_entities(child)


def _node_refs(
    module: ModuleEntity, positions: dict[int, int]
) -> list[tuple[CodeEntity, int]] | None:
    """Posición del nodo de cada entidad; None si algún nodo no está en el árbol."""
    refs: list[tuple[CodeEntity, int]] = []
    for entity in _iter_code_entities(module):
        if entity.astroid_node is None:
            continue
        index = positions.get(id(entity.astroid_node))
        if index is None:
            return None
        refs.append((entity, index))
    return refs


def detach_module_entity(module: ModuleEntity) -> DetachedModule:
    """Separa ``module`` de sus nodos de Astroid para enviarlo a otro proceso.

    Si algún nodo no está en el árbol del módulo, el resultado no lleva entidad y el
    proceso principal la reconstruye.
    """
    tree = module.astroid_node
    nodes = _tree_nodes(tree) if tree is not None else []
    refs = _node_refs(module, {id(node): index for index, node in enumerate(nodes)})
    if tree is None or refs is None:
        return DetachedModule(module=None)
    for entity, _ in refs:
        entity.astroid_node = None
    return DetachedModule(module=module, node_refs=refs, node_count=len(nodes))


def pack_module_entity(module: ModuleEntity) -> bytes | None:
    """``module`` separado de sus nodos y serializado (una sola vez) para otro proceso.

    Devuelve None si no se puede serializar (datos no serializables en la entidad):
    el proceso principal la reconstruye. Serializar aquí, en lugar de dejarlo al
    ``ProcessPoolExecutor``, evita que un dato no serializable haga fallar el futuro
    y se pierda el resultado del archivo.
    """
    detached = detach_module_entity(module)
    if detached.module is None:
        return None
    try:
        return pickle.dumps(detached, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        logger.debug(f"Entidad de módulo no serializable ({e}); se reconstruirá")
        return None


def unpack_module_entity(payload: bytes | None) -> DetachedModule | None:
    """Inversa de ``pack_module_entity``; None si no hay entidad o no se puede leer."""
    if payload is None:
        return None
    try:
        detached = pickle.loads(payload)
    except Exception as e:
        logger.debug(f"Entidad de módulo ilegible ({e}); se reconstruirá")
        return None
    return detached if isinstance(detached, DetachedModule) else None


def attach_module_entity(
    parser: IASTParser, path: Path, detached: DetachedModule, project_root: Path | None
) -> ModuleEntity | None:
    """Vuelve a parsear ``path`` y asigna sus nodos de Astroid a la entidad separada.

    Returns:
        La entidad con sus nodos, o None si no se pudo (sin entidad, error de parseo o
        un árbol distinto del original); entonces hay que reconstruirla.
    """
    nodes = _reparsed_nodes(parser, path, project_root) if detached.module else None
    if nodes is None or len(nodes) != detached.node_count:
        return None
    for entity, index in detached.node_refs:
        entity.astroid_node = nodes[index]
    return detached.module


def _reparsed_nodes(
    parser: IASTParser, path: Path, project_root: Path | None
) -> list[astroid_nodes.NodeNG] | None:
    """Nodos de las entidades del árbol de ``path`` parseado de nuevo; None si falla."""
    try:
        source = _read_source(parser, path)
        tree = parser.parse_with_astroid(str(path), **_astroid_kwargs(source, project_root))
    except Exception as e:
        logger.warning(f"No se pudo volver a parsear {path}: {e}")
        return None
    return _tree_nodes(tree)
