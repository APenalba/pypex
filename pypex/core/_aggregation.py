"""Agregación de métricas y estadísticas de proyecto para los reportes."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from pypex.core._metric_values import (
    CLASS_LEVEL_METRICS,
    extract_metric_scalar,
    is_finite_number,
    iter_file_entities,
)
from pypex.core._thresholds import metric_thresholds
from pypex.core.results import EntityAnalysisResult, FileAnalysisResult, ProjectAnalysisResult
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

AggregationFunction = Callable[[list[float]], float]

# Tipos de entidad que se agregan si no se indican otros (rankings/consultas genéricas)
DEFAULT_ENTITY_TYPES = ("function", "class", "method")

# Métricas puramente de clase (no tienen sentido en funciones/métodos)
_CLASS_ONLY_METRICS = CLASS_LEVEL_METRICS - {"lines_of_code"}


def default_entity_types_for_metric(metric_name: str) -> tuple[str, ...]:
    """Tipos de entidad por defecto al agregar ``metric_name`` sin doble conteo.

    Las métricas de función/método ya se resumen en la clase, así que sumar clases y
    métodos a la vez los contaría dos veces: por defecto solo se agregan funciones y
    métodos (o solo clases para métricas exclusivas de clase como ``lcom4``).
    """
    if metric_name in _CLASS_ONLY_METRICS:
        return ("class",)
    return ("function", "method")


# Límites (en líneas) de los ficheros pequeños (<) y medianos (<=)
_SMALL_FILE_LINES = 100
_MEDIUM_FILE_LINES = 500


def default_aggregation_functions() -> dict[str, AggregationFunction]:
    """Funciones de agregación disponibles por nombre (sin valores devuelven 0)."""
    return {
        "sum": lambda values: sum(values),
        "avg": lambda values: sum(values) / len(values) if values else 0,
        "max": lambda values: max(values) if values else 0,
        "min": lambda values: min(values) if values else 0,
        "count": lambda values: len(values),
    }


def _mean(values: Iterable[float]) -> float:
    """Media de ``values`` (0 si no hay ninguno)."""
    items = list(values)
    return sum(items) / len(items) if items else 0


# --- Agregación de métricas ------------------------------------------------------------


def aggregate_metrics(
    results: ProjectAnalysisResult,
    metric_name: str,
    aggregation_func: AggregationFunction,
    entity_types: Iterable[str],
    *,
    prefer_module_sloc: bool = False,
) -> dict[str, float]:
    """Agrega ``metric_name`` por archivo y en todo el proyecto con ``aggregation_func``."""
    collected_values: list[float] = []
    file_aggregations: dict[str, float] = {}

    for file_path, file_result in results.files.items():
        file_values = (
            _file_sloc_values(file_result)
            if prefer_module_sloc and metric_name == "lines_of_code"
            else _file_values(file_result, metric_name, entity_types)
        )
        if file_values:
            collected_values.extend(file_values)
            file_aggregations[file_path] = aggregation_func(file_values)

    logger.debug(
        f"Agregación completada: {len(results.files)} archivos procesados, {len(file_aggregations)} con datos, {len(collected_values)} valores recolectados"
    )

    return {
        "project_total": aggregation_func(collected_values) if collected_values else 0,
        "files_count": len(file_aggregations),
        "average_per_file": _mean(file_aggregations.values()),
        **file_aggregation_keys(file_aggregations, getattr(results, "root_path", None)),
    }


def _file_sloc_values(file_result: FileAnalysisResult) -> list[float]:
    """SLOC sin doble conteo de un archivo: ``total_sloc`` del módulo o entidades raíz."""
    if not file_result.was_successful:
        return []
    module_metrics = getattr(file_result, "module_metrics", None)
    raw_metrics = getattr(module_metrics, "metrics", None) if module_metrics is not None else None
    if isinstance(raw_metrics, dict):
        loc = raw_metrics.get("lines_of_code")
        if isinstance(loc, dict):
            total_sloc = loc.get("total_sloc", loc.get("sloc"))
            if is_finite_number(total_sloc):
                return [float(total_sloc)]
        elif is_finite_number(loc):
            return [float(loc)]
    # Fallback para resultados sintéticos sin module_metrics: solo entidades raíz,
    # ya que ``total_sloc`` de una clase ya incluye las líneas de sus métodos.
    values = (extract_metric_scalar(entity, "lines_of_code") for entity in file_result.entities)
    return [value for value in values if value is not None]


def _file_values(
    file_result: FileAnalysisResult, metric_name: str, entity_types: Iterable[str]
) -> list[float]:
    """Valores de ``metric_name`` de las entidades del archivo con tipo en ``entity_types``.

    Los archivos que no se analizaron correctamente no aportan valores.
    """
    if not file_result.was_successful:
        return []
    values = (
        extract_metric_scalar(entity, metric_name)
        for entity in iter_file_entities(file_result)
        if entity.entity_type in entity_types
    )
    return [value for value in values if value is not None]


def file_aggregation_keys(file_aggregations: dict[str, float], root_path: Any) -> dict[str, float]:
    """Construye las claves ``file_<nombre>`` de la agregación por archivo.

    Se conserva ``file_<stem>`` mientras sea único; si varios archivos comparten
    stem se usa la ruta relativa a la raíz del proyecto (sin extensión) para que
    ninguno sobrescriba a otro.
    """
    stem_counts: dict[str, int] = {}
    for file_path in file_aggregations:
        stem = Path(file_path).stem
        stem_counts[stem] = stem_counts.get(stem, 0) + 1

    keyed: dict[str, float] = {}
    for file_path, value in file_aggregations.items():
        path = Path(file_path)
        if stem_counts[path.stem] == 1:
            key = f"file_{path.stem}"
        else:
            key = _unique_key(f"file_{_relative_stem(path, root_path)}", keyed)
        keyed[key] = value
    return keyed


def _relative_stem(path: Path, root_path: Any) -> str:
    """Ruta POSIX sin extensión de ``path`` relativa a ``root_path`` (si es posible)."""
    relative = path
    if isinstance(root_path, (str, Path)):
        try:
            relative = path.relative_to(root_path)
        except ValueError:
            relative = path
    return relative.with_suffix("").as_posix().lstrip("/")


def _unique_key(base_key: str, taken: dict[str, float]) -> str:
    """``base_key`` o, si ya está en ``taken``, ``base_key#2``, ``base_key#3``..."""
    key = base_key
    suffix = 2
    while key in taken:
        key = f"{base_key}#{suffix}"
        suffix += 1
    return key


# --- Entidades con valores más altos ---------------------------------------------------


def top_entities_by_metric(
    results: ProjectAnalysisResult,
    metric_name: str,
    limit: int,
    entity_types: Iterable[str],
) -> list[dict[str, Any]]:
    """Las ``limit`` entidades con valores más altos de ``metric_name``.

    Recorre las entidades a cualquier profundidad (métodos de clases anidadas,
    funciones dentro de métodos...); su nombre es el cualificado por sus padres
    (``Externa.Interna.metodo``). Los valores no finitos (NaN, infinitos) se omiten.
    """
    rows: list[dict[str, Any]] = []
    for file_path, file_result in results.files.items():
        if file_result.was_successful:
            rows.extend(_metric_rows(file_path, file_result, metric_name, entity_types))

    rows.sort(key=lambda row: row["metric_value"], reverse=True)
    return rows[:limit]


def _entities_with_parent(
    file_result: FileAnalysisResult,
) -> Iterator[tuple[EntityAnalysisResult, str | None]]:
    """Entidades del archivo (a cualquier profundidad) con el nombre cualificado de su padre.

    Recorre ``entities`` y sus ``children`` en preorden; las de primer nivel tienen
    padre None.
    """
    yield from _walk_with_parent(file_result.entities, None)


def _walk_with_parent(
    entities: Iterable[EntityAnalysisResult], parent_name: str | None
) -> Iterator[tuple[EntityAnalysisResult, str | None]]:
    for entity in entities:
        yield entity, parent_name
        if entity.children:
            qualified = f"{parent_name}.{entity.name}" if parent_name else entity.name
            yield from _walk_with_parent(entity.children, qualified)


def _metric_rows(
    file_path: str,
    file_result: FileAnalysisResult,
    metric_name: str,
    entity_types: Iterable[str],
) -> Iterator[dict[str, Any]]:
    """Fila de cada entidad del archivo con tipo en ``entity_types`` y valor de la métrica."""
    for entity, parent_name in _entities_with_parent(file_result):
        if entity.entity_type not in entity_types:
            continue
        value = extract_metric_scalar(entity, metric_name)
        if value is not None:
            yield {
                "entity_name": f"{parent_name}.{entity.name}" if parent_name else entity.name,
                "entity_type": entity.entity_type,
                "file_path": str(file_path),
                "line_start": entity.source_info.get("line_start"),
                "metric_value": value,
            }


# --- Reportes de proyecto y de rendimiento ---------------------------------------------


def project_report(results: ProjectAnalysisResult) -> dict[str, dict[str, int]]:
    """Genera distribuciones y totales del proyecto para los reportes.

    - file_size_distribution: ficheros small (<100 líneas), medium (100-500)
      y large (>500).
    - complexity_distribution: funciones y métodos clasificados según los
      umbrales "low" y "medium" de la complejidad ciclomática.
    - totals: suma de complejidad ciclomática y cognitiva de funciones y
      métodos, y líneas de código del proyecto.
    """
    file_size_distribution = _file_size_distribution(results)
    complexity_distribution, totals = _complexity_summary(results)
    return {
        "file_size_distribution": file_size_distribution,
        "complexity_distribution": complexity_distribution,
        "totals": {**totals, "lines_of_code": results.total_lines_of_code},
    }


def _file_size_distribution(results: ProjectAnalysisResult) -> dict[str, int]:
    """Ficheros pequeños, medianos y grandes según su número de líneas."""
    distribution = {"small": 0, "medium": 0, "large": 0}
    for file_result in results.files.values():
        distribution[_file_size_band(file_result.line_count)] += 1
    return distribution


def _file_size_band(line_count: int) -> str:
    """Tamaño (``small``/``medium``/``large``) de un fichero de ``line_count`` líneas."""
    if line_count < _SMALL_FILE_LINES:
        return "small"
    return "medium" if line_count <= _MEDIUM_FILE_LINES else "large"


def _iter_all_entities(entities: list[EntityAnalysisResult]) -> Iterator[EntityAnalysisResult]:
    """Entidades y, recursivamente, sus hijos (en preorden)."""
    for entity in entities:
        yield entity
        yield from _iter_all_entities(entity.children)


def _complexity_summary(
    results: ProjectAnalysisResult,
) -> tuple[dict[str, int], dict[str, int]]:
    """Distribución de la complejidad ciclomática y totales de funciones y métodos."""
    thresholds = metric_thresholds("cyclomatic_complexity")
    distribution = {"low": 0, "medium": 0, "high": 0}
    totals = {"cyclomatic_complexity": 0, "cognitive_complexity": 0}

    # ``extract_metric_scalar`` devuelve None para valores no finitos (NaN, infinitos):
    # no se suman ni se clasifican (``int(inf)`` fallaría y NaN no tiene banda)
    for entity in _iter_callables(results):
        cognitive = extract_metric_scalar(entity, "cognitive_complexity")
        if cognitive is not None:
            totals["cognitive_complexity"] += int(cognitive)
        cyclomatic = extract_metric_scalar(entity, "cyclomatic_complexity")
        if cyclomatic is not None:
            totals["cyclomatic_complexity"] += int(cyclomatic)
            distribution[_complexity_band(cyclomatic, thresholds)] += 1

    return distribution, totals


def _iter_callables(results: ProjectAnalysisResult) -> Iterator[EntityAnalysisResult]:
    """Funciones y métodos de los archivos analizados correctamente."""
    for file_result in results.files.values():
        if not file_result.was_successful:
            continue
        for entity in _iter_all_entities(file_result.entities):
            if entity.entity_type in ("function", "method"):
                yield entity


def _complexity_band(value: float, thresholds: dict[str, float]) -> str:
    """Banda (``low``/``medium``/``high``) de un valor según los umbrales low y medium."""
    if value < thresholds["low"]:
        return "low"
    return "medium" if value < thresholds["medium"] else "high"


def performance_report(results: ProjectAnalysisResult) -> dict[str, Any]:
    """Genera un reporte de rendimiento del análisis."""
    total_files = len(results.files)
    successful_files = results.successful_files

    return {
        "analysis_performance": {
            "total_analysis_time_ms": results.analysis_time_ms,
            "total_files_processed": total_files,
            "successful_files": successful_files,
            "failed_files": results.failed_files,
            "success_rate_percent": (
                (successful_files / total_files * 100) if total_files > 0 else 0
            ),
            "average_time_per_file_ms": (
                results.analysis_time_ms / total_files if total_files > 0 else 0
            ),
            "total_lines_processed": results.total_lines_of_code,
        },
        "file_statistics": {
            "largest_file_lines": max(
                (file.line_count for file in results.files.values()), default=0
            ),
            "average_file_size_lines": (
                results.total_lines_of_code / total_files if total_files > 0 else 0
            ),
            "files_with_errors": sum(1 for file in results.files.values() if file.errors),
        },
    }
