"""Caché en disco de los resultados del análisis de archivos, por hash de contenido.

``AnalysisCache`` guarda cada ``FileAnalysisResult`` como JSON (nunca ``pickle``: los
archivos de la caché no son de confianza) bajo una clave SHA-256. Las escrituras son
atómicas (archivo temporal + ``os.replace``) y una entrada corrupta, incompatible o
ilegible cuenta como fallo de caché: la caché nunca interrumpe el análisis.

La clave de un archivo no depende solo de su contenido. Las métricas infieren a través
de los imports (p. ej. la profundidad de herencia sigue las bases de otros módulos),
así que la clave incluye:

* La huella del análisis (``analysis_fingerprint``): versión de PyPex, de Python y de
  Astroid, el parser y las métricas en orden con sus umbrales activos.
* La ruta del archivo y la raíz del proyecto (dan nombre al módulo y a sus errores).
* El contenido del archivo y el de todos los archivos del proyecto a los que llega por
  imports, directa o transitivamente (``ProjectDependencies``). Así, editar un archivo
  invalida solo ese archivo y los que lo importan.

Las métricas de proyecto se guardan aparte, con una clave formada por las de todos los
archivos (ordenados: no depende del orden en que se recorre el directorio): si ningún
archivo cambia se reutilizan sin volver a parsear nada. Solo se guardan si todos los
archivos se analizaron con éxito y sin errores críticos.

Las entradas son JSON estricto (RFC 8259): los floats no finitos (NaN, infinitos) se
guardan como ``{"__pypex_nonfinite__": "nan"}`` y se recuperan al leer.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.machinery
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pypex.core.results import (
    AnalysisError,
    EntityAnalysisResult,
    ErrorSeverity,
    FileAnalysisResult,
    MetricsResult,
    ProjectAnalysisResult,
)
from pypex.services.logging_service import get_logger

if TYPE_CHECKING:
    from pypex.metrics.base import IMetric

logger = get_logger(__name__)

# Versión del formato de las entradas: cambiarla invalida toda la caché anterior
# (4: dependencias externas transitivas entre paquetes y huella de distribuciones instaladas)
CACHE_FORMAT_VERSION = 4

# Módulos de la biblioteca estándar: su código ya queda cubierto por ``sys.version``
_STDLIB_MODULES = frozenset(sys.stdlib_module_names) | frozenset(sys.builtin_module_names)

# Límite de archivos inspeccionados por clausura de import externo (si se supera, el
# archivo no se cachea para nunca devolver resultados obsoletos silenciosamente)
_MAX_EXTERNAL_FILES = 512

# Clave con la que se codifica un float no finito (JSON estricto no admite NaN/Infinity)
_NON_FINITE_KEY = "__pypex_nonfinite__"

# Subdirectorio con las entradas: ``clear()`` solo borra este, nunca ``cache_dir`` entero
_ENTRIES_DIR = "entries"


# --- Claves ----------------------------------------------------------------------------


def _digest(*parts: str | bytes) -> str:
    """SHA-256 de ``parts``, cada una precedida de su longitud (sin ambigüedades)."""
    hasher = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8") if isinstance(part, str) else part
        hasher.update(len(data).to_bytes(8, "big"))
        hasher.update(data)
    return hasher.hexdigest()


def _package_version(name: str) -> str:
    """Versión instalada de ``name`` o ``"unknown"``."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _metric_identity(metric: IMetric) -> dict[str, Any]:
    """Nombre, clase y umbrales activos de una métrica (los umbrales afectan a valores)."""
    try:
        thresholds: Any = metric.get_thresholds()
    except Exception as e:
        thresholds = f"error: {e}"
    metric_type = type(metric)
    return {
        "name": metric.name,
        "class": f"{metric_type.__module__}.{metric_type.__qualname__}",
        "thresholds": thresholds,
    }


def _installed_packages_digest() -> str:
    """Huella de las distribuciones instaladas (invalida la caché tras ``pip install -U``)."""
    entries: list[tuple[str, str]] = []
    try:
        for dist in distributions():
            name = (dist.metadata.get("Name") or "").lower()
            if name:
                entries.append((name, str(dist.version)))
    except Exception:
        return "unknown"
    return _digest(json.dumps(sorted(set(entries))))


def analysis_fingerprint(parser: object, metrics: Iterable[IMetric]) -> str:
    """Huella de todo lo que, además del código, determina el resultado de un archivo.

    Las métricas se toman en su orden de aplicación (fija el orden de los resultados).
    """
    from pypex import __version__

    parser_type = type(parser)
    description = {
        "format": CACHE_FORMAT_VERSION,
        "pypex": __version__,
        "python": sys.version,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "astroid": _package_version("astroid"),
        "packages": _installed_packages_digest(),
        "parser": f"{parser_type.__module__}.{parser_type.__qualname__}",
        "metrics": [_metric_identity(metric) for metric in metrics],
    }
    return _digest(json.dumps(description, sort_keys=True, default=repr))


# --- Dependencias entre archivos del proyecto ------------------------------------------


def _module_names(root: Path, path: Path) -> set[str]:
    """Nombres con los que se puede importar ``path``: relativo a la raíz y de paquete."""
    names: set[str] = set()
    with contextlib.suppress(ValueError):
        names.add(_dotted(path.relative_to(root)))
    package_parts = [] if path.name == "__init__.py" else [path.stem]
    directory = path.parent
    while (directory / "__init__.py").is_file() and directory.parent != directory:
        package_parts.insert(0, directory.name)
        directory = directory.parent
    names.add(".".join(package_parts))
    return {name for name in names if name}


def _dotted(relative: Path) -> str:
    """Nombre de módulo de una ruta relativa (``a/b/__init__.py`` -> ``a.b``)."""
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _prefixes(dotted: str) -> list[str]:
    """``a.b.c`` -> ``a``, ``a.b``, ``a.b.c`` (importar un módulo ejecuta sus paquetes)."""
    parts = dotted.split(".")
    return [".".join(parts[: index + 1]) for index in range(len(parts))]


def _suffixes(dotted: str) -> list[str]:
    """``a.b.c`` -> ``a.b.c``, ``b.c``, ``c``."""
    parts = dotted.split(".")
    return [".".join(parts[index:]) for index in range(len(parts))]


def _relative_base(names: set[str], is_package: bool, level: int) -> list[str]:
    """Paquetes base de un import relativo de nivel ``level`` desde el módulo ``names``."""
    bases = []
    for name in names:
        parts = name.split(".") if is_package else name.split(".")[:-1]
        drop = level - 1
        if drop <= len(parts):
            bases.append(".".join(parts[: len(parts) - drop]))
    return bases


def _import_from_targets(node: ast.ImportFrom, names: set[str], is_package: bool) -> list[str]:
    """Módulos que puede cargar ``from x import a, b`` (``x`` y ``x.a``, ``x.b``)."""
    module = node.module or ""
    if node.level:
        bases = _relative_base(names, is_package, node.level) or [""]
        targets = [".".join(part for part in (base, module) if part) for base in bases]
    else:
        targets = [module]
    found = [target for target in targets if target]
    for target in targets:
        found.extend(".".join(p for p in (target, alias.name) if p) for alias in node.names)
    return found


def _imported_modules(source: bytes, names: set[str], is_package: bool) -> set[str]:
    """Módulos (y sus paquetes) que importa el código; vacío si no se puede parsear."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            targets = _import_from_targets(node, names, is_package)
        else:
            continue
        for target in targets:
            imported.update(_prefixes(target))
    return imported


@dataclass
class _ProjectFile:
    """Archivo del proyecto: ruta, hash de su contenido y módulos que importa."""

    path: Path
    content_hash: str
    names: set[str]
    imports: set[str] = field(default_factory=set)

    def identity(self) -> tuple[str, str, list[str]]:
        """Ruta, contenido y nombres de módulo (cambian al añadir un ``__init__.py``)."""
        return str(self.path), self.content_hash, sorted(self.names)


def _logical_path(root: Path, path: Path) -> Path:
    """Ruta absoluta de ``path`` sin resolver enlaces simbólicos si cuelga de ``root``.

    Un ``.py`` que es un enlace simbólico dentro del proyecto se importa por su ruta
    lógica (``pkg/alias.py`` -> ``pkg.alias``), no por la de su destino, que puede
    estar fuera de la raíz. Si la ruta lógica no cuelga de la raíz se resuelve.
    """
    logical = Path(os.path.abspath(path))
    try:
        logical.relative_to(root)
    except ValueError:
        return path.resolve()
    return logical


def _read_project_file(root: Path, path: Path) -> _ProjectFile:
    """Lee ``path`` y extrae sus imports; un archivo ilegible tiene hash propio."""
    names = _module_names(root, _logical_path(root, path))
    try:
        source = path.read_bytes()
    except OSError as e:
        return _ProjectFile(path, _digest("unreadable", str(e)), names)
    imports = _imported_modules(source, names, path.name == "__init__.py")
    return _ProjectFile(path, _digest(source), names, imports)


def _import_roots_for_root(root: Path) -> tuple[str, ...]:
    """Raíz desde la que se importan los módulos del proyecto (padre si ``root`` es paquete)."""
    top = root.resolve()
    while (top / "__init__.py").is_file() and top.parent != top:
        top = top.parent
    return (str(top),)


def _find_spec_file(parts: list[str], search_path: list[str]) -> Path | None:
    """Busca ``parts`` en ``search_path`` usando ``PathFinder`` sin ejecutar código."""
    try:
        spec = importlib.machinery.PathFinder.find_spec(parts[0], search_path)
    except Exception:
        return None
    if spec is None:
        return None
    if len(parts) == 1:
        origin = spec.origin
        if isinstance(origin, str) and origin.endswith(".py"):
            path = Path(origin)
            return path if path.is_file() else None
        return None
    for loc in spec.submodule_search_locations or ():
        sub = Path(loc).joinpath(*parts[1:])
        for candidate in (sub.with_suffix(".py"), sub / "__init__.py"):
            if candidate.is_file():
                return candidate
    return None


def _find_external_file(
    dotted: str,
    import_roots: tuple[str, ...] = (),
    spec_cache: dict[str, Path | None] | None = None,
) -> Path | None:
    """Localiza en disco un módulo externo sin ejecutar código (``PathFinder``).

    Prioriza ``import_roots`` (p. ej. hermanos al analizar un archivo suelto o un
    subpaquete, incluso si el paquete comparte nombre con la stdlib) y luego ``sys.path``
    para dependencias externas no-stdlib.
    """
    if spec_cache is not None and dotted in spec_cache:
        return spec_cache[dotted]
    parts = dotted.split(".")
    root_name = parts[0]
    found: Path | None = None
    if root_name:
        if import_roots:
            found = _find_spec_file(parts, list(import_roots))
        if found is None and root_name not in _STDLIB_MODULES:
            found = _find_spec_file(parts, sys.path)
    if spec_cache is not None:
        spec_cache[dotted] = found
    return found


_ExternalFileInfo = tuple[str, tuple[tuple[Path, str], ...]]


class ProjectDependencies:
    """Archivos del proyecto (y externos no-stdlib) de los que depende cada archivo.

    Un import se resuelve de forma conservadora contra todos los archivos del proyecto
    cuyo nombre de módulo coincide con él por sufijo (sobran dependencias, nunca
    faltan): así el análisis desde cualquier raíz (un paquete, ``src/``...) las halla.
    Los imports externos (o hermanos fuera del conjunto analizado) se resuelven en disco
    sin ejecutarlos para invalidar la caché cuando cambia una librería o módulo vecino.
    """

    def __init__(self, root: Path | str, python_files: list[Path]):
        self._root = Path(root).resolve()
        self._project_files: set[Path] = {path.resolve() for path in python_files}
        self._import_roots = _import_roots_for_root(self._root)
        self._files = [_read_project_file(self._root, path) for path in python_files]
        self._by_name: dict[str, set[int]] = {}
        self._by_suffix: dict[str, set[int]] = {}
        for index, project_file in enumerate(self._files):
            for name in project_file.names:
                self._by_name.setdefault(name, set()).add(index)
                for suffix in _suffixes(name):
                    self._by_suffix.setdefault(suffix, set()).add(index)
        self._edges = [self._resolve(project_file.imports) for project_file in self._files]
        self._ext_mod_cache: dict[str, list[tuple[str, str]] | None] = {}
        self._ext_spec_cache: dict[str, Path | None] = {}
        self._ext_file_info: dict[tuple[Path, str], _ExternalFileInfo | None] = {}
        self._ext_file_hashes: dict[Path, str] = {}

    def _resolve(self, imports: set[str]) -> set[int]:
        """Índices de los archivos que pueden corresponder a los módulos ``imports``."""
        matches: set[int] = set()
        for imported in imports:
            matches |= self._by_suffix.get(imported, set())
            for suffix in _suffixes(imported):
                matches |= self._by_name.get(suffix, set())
        return matches

    def _read_external_file_info(self, path: Path, mod_name: str) -> _ExternalFileInfo | None:
        """Lee, hashea y extrae los imports externos de ``path`` una sola vez por sesión."""
        resolved = path.resolve()
        key = (resolved, mod_name)
        if key in self._ext_file_info:
            return self._ext_file_info[key]
        try:
            source = resolved.read_bytes()
        except OSError:
            self._ext_file_info[key] = None
            return None
        digest = self._ext_file_hashes.get(resolved)
        if digest is None:
            digest = _digest(source)
            self._ext_file_hashes[resolved] = digest
        sub_imports = _imported_modules(source, {mod_name}, path.name == "__init__.py")
        targets = tuple(
            (sub_file, target)
            for target in sorted(sub_imports)
            if (sub_file := _find_external_file(target, self._import_roots, self._ext_spec_cache))
            is not None
        )
        info: _ExternalFileInfo = (digest, targets)
        self._ext_file_info[key] = info
        return info

    def _external_module_identities(self, dotted: str) -> list[tuple[str, str]] | None:
        """Hashes de los archivos ``.py`` externos alcanzados transitivamente desde ``dotted``.

        Devuelve ``None`` si la clausura supera ``_MAX_EXTERNAL_FILES`` con archivos aún
        pendientes, indicando que el archivo no debe cachearse para evitar datos obsoletos.
        """
        entry_file = _find_external_file(dotted, self._import_roots, self._ext_spec_cache)
        if entry_file is None or entry_file.resolve() in self._project_files:
            return []

        visited: set[Path] = set()
        pending: list[tuple[Path, str]] = [(entry_file, dotted)]
        identities: list[tuple[str, str]] = []

        while pending:
            path, mod_name = pending.pop()
            resolved = path.resolve()
            if resolved in visited or resolved in self._project_files:
                continue
            if len(visited) >= _MAX_EXTERNAL_FILES:
                return None
            visited.add(resolved)
            info = self._read_external_file_info(path, mod_name)
            if info is None:
                continue
            digest, targets = info
            identities.append((str(resolved), digest))
            for sub_file, target in targets:
                sub_resolved = sub_file.resolve()
                if sub_resolved not in visited and sub_resolved not in self._project_files:
                    pending.append((sub_file, target))
        return identities

    def _external_identities(self, imports: set[str]) -> list[tuple[str, str]] | None:
        """Hashes de las dependencias externas referenciadas por ``imports`` (o None si truncado)."""
        seen: dict[str, str] = {}
        for imported in sorted(imports):
            if imported in self._by_suffix or imported in self._by_name:
                continue
            if imported not in self._ext_mod_cache:
                self._ext_mod_cache[imported] = self._external_module_identities(imported)
            cached = self._ext_mod_cache[imported]
            if cached is None:
                return None
            for path_str, digest in cached:
                seen[path_str] = digest
        return sorted(seen.items())

    def _closure(self, start: int) -> set[int]:
        """``start`` y todos los archivos a los que llega por imports."""
        reached = {start}
        pending = [start]
        while pending:
            for target in self._edges[pending.pop()] - reached:
                reached.add(target)
                pending.append(target)
        return reached

    def digests(self) -> Iterator[tuple[Path, str | None]]:
        """Cada archivo con el hash de su identidad y la de sus dependencias (None si no cacheable)."""
        for index, project_file in enumerate(self._files):
            closure_indices = self._closure(index)
            closure = sorted(self._files[i].identity() for i in closure_indices)
            all_imports: set[str] = set()
            for i in closure_indices:
                all_imports |= self._files[i].imports
            external = self._external_identities(all_imports)
            if external is None:
                yield project_file.path, None
                continue
            payload = {"files": closure, "external": external} if external else closure
            yield project_file.path, _digest(json.dumps(payload))


# --- Serialización ---------------------------------------------------------------------


def _error_to_json(error: AnalysisError) -> dict[str, Any]:
    return {
        "message": error.message,
        "severity": error.severity.value,
        "component": error.component,
        "file_path": error.file_path,
        "line_number": error.line_number,
    }


def _require_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} debe ser str")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field_name} debe ser int")
    return value


def _require_number(value: Any, field_name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{field_name} debe ser numérico")
    return float(value)


def _require_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{field_name} debe ser list")
    return value


def _require_dict(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{field_name} debe ser dict")
    return value


def _error_from_json(data: dict[str, Any]) -> AnalysisError:
    obj = _require_dict(data, "error")
    file_path = obj["file_path"]
    if file_path is not None and not isinstance(file_path, str):
        raise TypeError("file_path debe ser str o None")
    line_number = obj["line_number"]
    if line_number is not None and (
        not isinstance(line_number, int) or isinstance(line_number, bool)
    ):
        raise TypeError("line_number debe ser int o None")
    return AnalysisError(
        message=_require_str(obj["message"], "message"),
        severity=ErrorSeverity(_require_str(obj["severity"], "severity")),
        component=_require_str(obj["component"], "component"),
        file_path=file_path,
        line_number=line_number,
    )


def _metrics_to_json(metrics: MetricsResult | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    return {
        "entity_name": metrics.entity_name,
        "entity_type": metrics.entity_type,
        "metrics": metrics.metrics,
        "errors": [_error_to_json(error) for error in metrics.errors],
        "metadata": metrics.metadata,
    }


def _metrics_from_json(data: dict[str, Any] | None) -> MetricsResult | None:
    if data is None:
        return None
    obj = _require_dict(data, "metrics")
    return MetricsResult(
        entity_name=_require_str(obj["entity_name"], "entity_name"),
        entity_type=_require_str(obj["entity_type"], "entity_type"),
        metrics=_require_dict(obj["metrics"], "metrics"),
        errors=[_error_from_json(error) for error in _require_list(obj["errors"], "errors")],
        metadata=_require_dict(obj["metadata"], "metadata"),
    )


def _entity_to_json(entity: EntityAnalysisResult) -> dict[str, Any]:
    return {
        "name": entity.name,
        "entity_type": entity.entity_type,
        "metrics": _metrics_to_json(entity.metrics),
        "children": [_entity_to_json(child) for child in entity.children],
        "source_info": entity.source_info,
    }


def _entity_from_json(data: dict[str, Any]) -> EntityAnalysisResult:
    obj = _require_dict(data, "entity")
    metrics = _metrics_from_json(obj["metrics"])
    if metrics is None:
        raise ValueError("entidad sin métricas")
    return EntityAnalysisResult(
        name=_require_str(obj["name"], "name"),
        entity_type=_require_str(obj["entity_type"], "entity_type"),
        metrics=metrics,
        children=[_entity_from_json(child) for child in _require_list(obj["children"], "children")],
        source_info=_require_dict(obj["source_info"], "source_info"),
    )


_ProjectBundle = tuple[MetricsResult | None, dict[str, dict[str, float]]]


def _project_entry_to_json(bundle: _ProjectBundle) -> dict[str, Any]:
    metrics, module_coupling = bundle
    entry: dict[str, Any] = {"project_metrics": _metrics_to_json(metrics)}
    if module_coupling:
        entry["module_coupling"] = module_coupling
    return entry


def _project_entry_from_json(data: dict[str, Any]) -> _ProjectBundle:
    raw_coupling = data.get("module_coupling")
    coupling: dict[str, dict[str, float]] = {}
    if isinstance(raw_coupling, dict):
        for file_key, values in raw_coupling.items():
            if isinstance(file_key, str) and isinstance(values, dict):
                coupling[file_key] = {str(k): float(v) for k, v in values.items()}
    return _metrics_from_json(data["project_metrics"]), coupling


def file_result_to_json(result: FileAnalysisResult) -> dict[str, Any]:
    """``FileAnalysisResult`` como datos JSON (incluidas las entidades anidadas)."""
    return {
        "file_path": str(result.file_path),
        "module_name": result.module_name,
        "file_size": result.file_size,
        "line_count": result.line_count,
        "module_metrics": _metrics_to_json(result.module_metrics),
        "entities": [_entity_to_json(entity) for entity in result.entities],
        "analysis_time_ms": result.analysis_time_ms,
        "errors": [_error_to_json(error) for error in result.errors],
        "warnings": [_error_to_json(error) for error in result.warnings],
        "basic_ast_data": result.basic_ast_data,
    }


def file_result_from_json(data: dict[str, Any]) -> FileAnalysisResult:
    """Inversa de ``file_result_to_json``; lanza ``KeyError``/``TypeError``/``ValueError`` si no encaja."""
    obj = _require_dict(data, "file_result")
    basic_ast = obj["basic_ast_data"]
    if basic_ast is not None and not isinstance(basic_ast, dict):
        raise TypeError("basic_ast_data debe ser dict o None")
    return FileAnalysisResult(
        file_path=Path(_require_str(obj["file_path"], "file_path")),
        module_name=_require_str(obj["module_name"], "module_name"),
        file_size=_require_int(obj["file_size"], "file_size"),
        line_count=_require_int(obj["line_count"], "line_count"),
        module_metrics=_metrics_from_json(obj["module_metrics"]),
        entities=[
            _entity_from_json(entity) for entity in _require_list(obj["entities"], "entities")
        ],
        analysis_time_ms=_require_number(obj["analysis_time_ms"], "analysis_time_ms"),
        errors=[_error_from_json(error) for error in _require_list(obj["errors"], "errors")],
        warnings=[_error_from_json(error) for error in _require_list(obj["warnings"], "warnings")],
        basic_ast_data=basic_ast,
    )


def _encode_non_finite(data: Any) -> Any:
    """``data`` con cada float no finito como ``{_NON_FINITE_KEY: "nan"|"inf"|"-inf"}``.

    Recorre diccionarios, listas y tuplas conservando el tipo del contenedor (una
    tupla sigue siendo tupla: así la comprobación de ida y vuelta la detecta).
    """
    if isinstance(data, float) and not math.isfinite(data):
        return {_NON_FINITE_KEY: repr(data)}
    if isinstance(data, dict):
        return {key: _encode_non_finite(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return type(data)(_encode_non_finite(value) for value in data)
    return data


def _decode_non_finite(data: Any) -> Any:
    """Inversa de ``_encode_non_finite`` sobre datos leídos de JSON."""
    if isinstance(data, dict):
        if len(data) == 1 and isinstance(data.get(_NON_FINITE_KEY), str):
            return float(data[_NON_FINITE_KEY])
        return {key: _decode_non_finite(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_decode_non_finite(value) for value in data]
    return data


def _entry_text(
    key: str, value: Any, encode: Callable[[Any], Any], decode: Callable[[Any], Any]
) -> str | None:
    """Texto JSON estricto de la entrada de ``value`` si al leerla se recupera lo mismo.

    Los floats no finitos se codifican (``_encode_non_finite``) y el JSON se genera con
    ``allow_nan=False``. Lo que no sobreviva intacto a JSON (conjuntos, tuplas, claves
    no textuales...) simplemente no se cachea. La comparación se hace sobre los datos
    codificados, donde NaN es comparable consigo mismo.
    """
    entry: dict[str, Any] = {"format": CACHE_FORMAT_VERSION, "key": key, "data": None}
    try:
        entry["data"] = _encode_non_finite(encode(value))
        text = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        restored = decode(_decode_non_finite(json.loads(text)["data"]))
        same = _encode_non_finite(encode(restored)) == entry["data"]
    except (TypeError, ValueError, KeyError, RecursionError) as e:
        logger.debug(f"Resultado no representable en la caché ({e}); no se guarda")
        return None
    return text if same else None


# --- Almacén ---------------------------------------------------------------------------


class AnalysisCache:
    """Caché en disco de resultados de análisis, direccionada por hash de contenido.

    Attributes:
        cache_dir: Directorio de la caché (se crea al guardar la primera entrada).
        hits: Resultados de archivo servidos desde la caché.
        misses: Resultados de archivo buscados y no encontrados (o no válidos).

    Example:
        >>> cache = AnalysisCache(Path(".pypex_cache"))
        >>> result = cache.get_file(key)  # None si no está o no es válida
    """

    def __init__(self, cache_dir: Path | str):
        self.cache_dir = Path(cache_dir)
        self.hits = 0
        self.misses = 0

    @property
    def _entries(self) -> Path:
        return self.cache_dir / _ENTRIES_DIR

    def _entry_path(self, kind: str, key: str) -> Path:
        return self._entries / kind / key[:2] / f"{key}.json"

    def _read(self, kind: str, key: str) -> Any:
        """Datos de la entrada; ``None`` si falta, es ilegible o no es de esta clave."""
        try:
            text = self._entry_path(kind, key).read_text(encoding="utf-8")
            entry = json.loads(text)
        except (OSError, ValueError) as e:
            if not isinstance(e, FileNotFoundError):
                logger.debug(f"Entrada de caché ilegible {key}: {e}")
            return None
        valid = isinstance(entry, dict) and entry.get("key") == key
        valid = valid and entry.get("format") == CACHE_FORMAT_VERSION
        return _decode_non_finite(entry.get("data")) if valid else None

    def _write(self, kind: str, key: str, text: str) -> None:
        """Escribe la entrada de forma atómica; un error de E/S solo se registra."""
        path = self._entry_path(kind, key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(path, text)
        except OSError as e:
            logger.warning(f"No se pudo escribir la caché de análisis en {path}: {e}")

    def get_file(self, key: str) -> FileAnalysisResult | None:
        """Resultado de archivo guardado con ``key`` o ``None`` (fallo de caché)."""
        data = self._read("files", key)
        result = None
        if data is not None:
            try:
                result = file_result_from_json(data)
            except (KeyError, TypeError, ValueError, AttributeError) as e:
                logger.debug(f"Entrada de caché incompatible {key}: {e}")
        if result is None:
            self.misses += 1
        else:
            self.hits += 1
        return result

    def put_file(self, key: str, result: FileAnalysisResult) -> bool:
        """Guarda ``result`` con ``key``; False si no se puede representar en JSON."""
        text = _entry_text(key, result, file_result_to_json, file_result_from_json)
        if text is not None:
            self._write("files", key, text)
        return text is not None

    def get_project_bundle(
        self, key: str
    ) -> tuple[bool, MetricsResult | None, dict[str, dict[str, float]]]:
        """``(encontrado, métricas de proyecto, advanced_coupling por módulo)``."""
        data = self._read("projects", key)
        try:
            metrics, coupling = _project_entry_from_json(data)
            return True, metrics, coupling
        except (KeyError, TypeError, ValueError, AttributeError):
            return False, None, {}

    def get_project_metrics(self, key: str) -> tuple[bool, MetricsResult | None]:
        """``(encontrado, métricas)`` de proyecto guardadas con ``key``."""
        found, metrics, _ = self.get_project_bundle(key)
        return found, metrics

    def put_project_metrics(
        self,
        key: str,
        metrics: MetricsResult | None,
        module_coupling: dict[str, dict[str, float]] | None = None,
    ) -> None:
        """Guarda las métricas de proyecto y, opcionalmente, el acoplamiento por módulo."""
        bundle: _ProjectBundle = (metrics, dict(module_coupling or {}))
        text = _entry_text(key, bundle, _project_entry_to_json, _project_entry_from_json)
        if text is not None:
            self._write("projects", key, text)

    def clear(self) -> None:
        """Borra todas las entradas y reinicia las estadísticas."""
        shutil.rmtree(self._entries, ignore_errors=True)
        self.hits = 0
        self.misses = 0

    def open_project(
        self, fingerprint: str, result: ProjectAnalysisResult, python_files: list[Path]
    ) -> ProjectCacheSession:
        """Sesión con las claves de los archivos del proyecto de ``result``."""
        root = result.root_path
        file_keys: dict[Path, str] = {}
        all_cacheable = True
        for path, dependencies in ProjectDependencies(root, python_files).digests():
            if dependencies is None:
                all_cacheable = False
            else:
                file_keys[path] = _digest(fingerprint, str(path), str(root), dependencies)
        if all_cacheable:
            # Ordenadas: la clave no depende del orden en que se recorren los archivos
            file_entries = sorted((str(path), file_keys[path]) for path in python_files)
            project_key = _digest(
                fingerprint, result.project_name, str(root), json.dumps(file_entries)
            )
        else:
            project_key = ""
        return ProjectCacheSession(self, file_keys, project_key)


def _atomic_write(path: Path, text: str) -> None:
    """Escribe ``text`` en un temporal del mismo directorio y lo mueve a ``path``."""
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise


class ProjectCacheSession:
    """Uso de la caché durante el análisis de un proyecto.

    Busca cada archivo una sola vez (las estadísticas cuentan cada archivo una vez) y
    no guarda resultados con errores críticos, que pueden ser transitorios (un proceso
    caído, un error inesperado).
    """

    def __init__(self, cache: AnalysisCache, file_keys: dict[Path, str], project_key: str):
        self._cache = cache
        self._file_keys = file_keys
        self._project_key = project_key
        self._lookups: dict[Path, FileAnalysisResult | None] = {}
        self._project_entry: (
            tuple[bool, MetricsResult | None, dict[str, dict[str, float]]] | None
        ) = None

    def cached(self, path: Path) -> FileAnalysisResult | None:
        """Resultado en caché de ``path`` o ``None``."""
        if path not in self._lookups:
            key = self._file_keys.get(path)
            self._lookups[path] = self._cache.get_file(key) if key else None
        return self._lookups[path]

    def misses(self, python_files: list[Path]) -> list[Path]:
        """Archivos de ``python_files`` que hay que analizar."""
        return [path for path in python_files if self.cached(path) is None]

    def store(self, path: Path, result: FileAnalysisResult) -> None:
        """Guarda el resultado de ``path`` salvo que tenga errores críticos."""
        key = self._file_keys.get(path)
        critical = any(error.severity is ErrorSeverity.CRITICAL for error in result.errors)
        if key and not critical:
            self._cache.put_file(key, result)

    def _cached_project_metrics(
        self,
    ) -> tuple[bool, MetricsResult | None, dict[str, dict[str, float]]]:
        """``(encontrado, métricas, module_coupling)`` de proyecto en caché."""
        if self._project_entry is None:
            self._project_entry = (
                self._cache.get_project_bundle(self._project_key)
                if self._project_key
                else (False, None, {})
            )
        return self._project_entry

    def has_project_metrics(self) -> bool:
        """Indica si las métricas de proyecto están en caché."""
        return self._cached_project_metrics()[0]

    def restore_project_metrics(self, result: ProjectAnalysisResult) -> bool:
        """Copia en ``result`` las métricas de proyecto y ``Ca`` por módulo en caché."""
        found, metrics, module_coupling = self._cached_project_metrics()
        if found:
            result.project_metrics = metrics
            for file_key, coupling in module_coupling.items():
                file_res = result.files.get(file_key)
                if (
                    file_res is not None
                    and file_res.module_metrics is not None
                    and "advanced_coupling" in file_res.module_metrics.metrics
                ):
                    file_res.module_metrics.metrics["advanced_coupling"] = dict(coupling)
        return found

    def store_project_metrics(self, result: ProjectAnalysisResult, complete: bool = True) -> bool:
        """Guarda las métricas de proyecto si son fiables; devuelve si se guardaron.

        No se guardan (pueden depender de fallos transitorios o estar incompletas) si
        ``complete`` es False (alguna entidad de módulo no se pudo construir), si algún
        archivo no se analizó con éxito, si hay algún error crítico o si el cálculo de
        las métricas de proyecto falló.
        """
        reliable = (
            bool(self._project_key)
            and complete
            and all(file_result.was_successful for file_result in result.files.values())
            and not result.get_all_errors(ErrorSeverity.CRITICAL)
            and not any(error.component == "project_metrics" for error in result.global_errors)
        )
        if reliable:
            module_coupling: dict[str, dict[str, float]] = {}
            for file_key, file_res in result.files.items():
                if file_res.module_metrics is None:
                    continue
                adv = file_res.module_metrics.metrics.get("advanced_coupling")
                if isinstance(adv, dict):
                    module_coupling[file_key] = dict(adv)
            self._cache.put_project_metrics(
                self._project_key, result.project_metrics, module_coupling
            )
        return reliable
