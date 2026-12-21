"""Análisis derivados que alimentan el reporte JSON (errores, dependencias, patrones)."""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pypex.core._thresholds import entity_threshold
from pypex.core.results import (
    AnalysisError,
    EntityAnalysisResult,
    ErrorSeverity,
    FileAnalysisResult,
    ProjectAnalysisResult,
)
from pypex.reporters._quality import is_finite_number, metric_scalar, threshold_band

# Métodos a partir de los cuales (inclusive) una clase se considera grande
_LARGE_CLASS_METHOD_COUNT = 10
# Umbral por defecto de SLOC alto para clases (fallback si el registro no responde)
_DEFAULT_CLASS_HIGH_LOC = 1000.0

# Componentes que representan a cada métrica compuesta
_SCALAR_KEYS: dict[str, tuple[str, ...]] = {
    "lines_of_code": ("total_sloc", "total", "sum", "total_loc"),
    "fan_in_out": (
        "total",
        "sum",
        "avg_coupling",
        "max_fan_out",
        "fan_out",
        "avg_fan_out",
        "avg_calls",
    ),
    "parameter_count": ("avg_parameters", "total", "sum", "max_parameters"),
    "cyclomatic_complexity": ("total", "sum", "max", "average"),
    "cognitive_complexity": ("total", "sum", "max", "average"),
    "nesting_depth": ("total", "sum", "max", "average"),
}
_DEFAULT_SCALAR_KEYS: tuple[str, ...] = ("total", "sum")

_COMPLEXITY_LEVELS = ("low", "medium", "high", "very_high")
# Clase de un valor de complejidad que no es un número finito
_UNKNOWN_COMPLEXITY = "unknown"


def scalar_of(metric_name: str, value: Any) -> int | float | None:
    """Escalar representativo de una métrica, sea escalar o compuesta."""
    return metric_scalar(value, _SCALAR_KEYS.get(metric_name, _DEFAULT_SCALAR_KEYS))


def serialize_error(error: AnalysisError) -> dict[str, Any]:
    """Serializa un AnalysisError a un diccionario."""
    return {
        "message": error.message,
        "severity": error.severity.value,
        "component": error.component,
        "file_path": error.file_path,
        "line_number": error.line_number,
    }


def error_analysis(results: ProjectAnalysisResult) -> dict[str, Any]:
    """Análisis detallado de errores."""
    all_errors = results.get_all_errors()

    by_severity = {
        severity.value: len([e for e in all_errors if e.severity == severity])
        for severity in ErrorSeverity
    }

    components: dict[str, int] = {}
    files: dict[str, int] = {}
    for error in all_errors:
        components[error.component] = components.get(error.component, 0) + 1
        if error.file_path:
            files[error.file_path] = files.get(error.file_path, 0) + 1

    # Detalles de errores (limitado a los más importantes)
    critical_errors = [e for e in all_errors if e.severity == ErrorSeverity.CRITICAL][:10]

    return {
        "total_errors": len(all_errors),
        "by_severity": by_severity,
        "by_component": components,
        "by_file": files,
        "error_details": [serialize_error(e) for e in critical_errors],
    }


def _complexities(file_result: FileAnalysisResult) -> list[float]:
    """Complejidades ciclomáticas de todas las entidades de un archivo (a cualquier profundidad).

    Incluye los ceros (``value is not None``) y descarta NaN, infinitos y booleanos.
    """
    values = (
        item.metrics.get_metric_value("cyclomatic_complexity")
        for item in file_result.iter_entities()
    )
    return [value for value in values if value is not None and is_finite_number(value)]


def extended_file_metrics(file_result: FileAnalysisResult) -> dict[str, Any]:
    """Métricas extendidas de un archivo (recorriendo entidades anidadas)."""
    all_entities = list(file_result.iter_entities())
    metrics: dict[str, Any] = {
        "entity_count": len(all_entities),
        "function_count": sum(1 for e in all_entities if e.entity_type == "function"),
        "class_count": sum(1 for e in all_entities if e.entity_type == "class"),
        "method_count": sum(1 for e in all_entities if e.entity_type == "method"),
    }

    complexities = _complexities(file_result)
    if complexities:
        metrics["complexity_stats"] = {
            "average": sum(complexities) / len(complexities),
            "max": max(complexities),
            "min": min(complexities),
            "total": sum(complexities),
        }

    return metrics


def classify_complexity(value: float) -> str:
    """Clasifica un valor de complejidad en categorías (``unknown`` si no es finito)."""
    if not is_finite_number(value):
        return _UNKNOWN_COMPLEXITY
    from pypex.metrics.thresholds import get_threshold_config

    thresholds = get_threshold_config().get_thresholds("cyclomatic_complexity")
    return _COMPLEXITY_LEVELS[threshold_band(value, thresholds)]


def complexity_distribution(file_result: FileAnalysisResult) -> dict[str, Any]:
    """Distribución de complejidad en el archivo."""
    distribution = dict.fromkeys(_COMPLEXITY_LEVELS, 0)
    for complexity in _complexities(file_result):
        distribution[classify_complexity(complexity)] += 1
    return distribution


def file_dependencies(file_result: FileAnalysisResult) -> dict[str, Any]:
    """Dependencias de un archivo."""
    metrics = file_result.module_metrics.metrics if file_result.module_metrics else {}
    advanced = metrics.get("advanced_coupling", {})
    import_count = (
        advanced["imports_count"]
        if isinstance(advanced, dict) and "imports_count" in advanced
        else (file_result.basic_ast_data or {}).get("import_count", 0)
    )
    analysis = {
        "import_count": import_count,
    }
    for key in ("imports_count", "ce", "ca", "instability", "abstractness"):
        if isinstance(advanced, dict) and key in advanced:
            analysis[key] = advanced[key]
    for key in ("advanced_coupling", "fan_in_out"):
        if key in metrics:
            analysis[key] = metrics[key]
    return analysis


def _numeric(value: Any) -> float:
    """El valor si es un número finito (no booleano); 0 en otro caso."""
    return value if is_finite_number(value) else 0


def _module_fan_out(fan: Any) -> Any:
    if isinstance(fan, dict):
        return fan.get("fan_out", fan.get("max_fan_out", fan.get("avg_fan_out", 0)))
    return _numeric(fan)


def _module_coupling(path: str, file_result: FileAnalysisResult) -> dict[str, Any]:
    """Fila de acoplamiento (Ce, Ca y fan-out) de un módulo."""
    data = file_dependencies(file_result)
    advanced = data.get("advanced_coupling", {})
    fallback = advanced if isinstance(advanced, dict) else {}
    return {
        "module": str(path),
        "ce": data.get("ce", fallback.get("ce", 0)),
        "ca": data.get("ca", fallback.get("ca", 0)),
        "fan_out": _module_fan_out(data.get("fan_in_out", {})),
    }


def dependency_analysis(results: ProjectAnalysisResult) -> dict[str, Any]:
    """Análisis de dependencias del proyecto."""
    files = [_module_coupling(path, file_result) for path, file_result in results.files.items()]
    totals = {key: sum(_numeric(row[key]) for row in files) for key in ("ce", "ca", "fan_out")}
    project_coupling = (
        results.project_metrics.metrics if results.project_metrics is not None else {}
    )
    return {
        "module_count": len(files),
        "project_coupling": {
            key: project_coupling[key]
            for key in ("advanced_coupling", "fan_in_out")
            if key in project_coupling
        },
        "coupling_totals": totals,
        "coupling_averages": {
            key: total / len(files) if files else 0 for key, total in totals.items()
        },
        "most_coupled_modules": sorted(
            files, key=lambda row: _numeric(row["fan_out"]), reverse=True
        )[:5],
    }


def _iter_qualified_entities(
    entities: list[EntityAnalysisResult], prefix: str = ""
) -> Iterator[tuple[EntityAnalysisResult, str]]:
    """Recorre ``entities`` en preorden con nombre cualificado (``Outer.Inner.metodo``)."""
    for entity in entities:
        name = f"{prefix}.{entity.name}" if prefix else entity.name
        yield entity, name
        yield from _iter_qualified_entities(entity.children, name)


def pattern_analysis(results: ProjectAnalysisResult) -> dict[str, Any]:
    """Análisis de patrones en el código (recorriendo entidades anidadas)."""
    patterns: dict[str, list[dict[str, Any]]] = {
        "large_classes": [],
        "long_methods": [],
        "god_classes": [],
    }
    from pypex.metrics.thresholds import get_threshold_config

    thresholds = get_threshold_config()
    long_threshold = thresholds.get_thresholds("lines_of_code")["medium"]
    god_limits = {
        "lcom4": thresholds.get_thresholds("lcom4")["high"],
        "cyclomatic_complexity": thresholds.get_thresholds("cyclomatic_complexity")["high"],
        "lines_of_code": entity_threshold(
            "lines_of_code", "class", "high", _DEFAULT_CLASS_HIGH_LOC
        ),
        "advanced_coupling": thresholds.get_thresholds("advanced_coupling")["high"],
    }

    for file_result in results.files.values():
        if not file_result.was_successful:
            continue

        file_path = str(file_result.file_path)
        for entity, qualified_name in _iter_qualified_entities(file_result.entities):
            if entity.entity_type == "class":
                _collect_class_patterns(entity, qualified_name, file_path, god_limits, patterns)
            elif entity.entity_type in ("function", "method"):
                loc = scalar_of("lines_of_code", entity.metrics.metrics.get("lines_of_code"))
                if loc is not None and loc >= long_threshold:
                    patterns["long_methods"].append(
                        {"name": qualified_name, "file": file_path, "lines_of_code": loc}
                    )

    return patterns


def _collect_class_patterns(
    entity: EntityAnalysisResult,
    qualified_name: str,
    file_path: str,
    god_limits: dict[str, float],
    patterns: dict[str, list[dict[str, Any]]],
) -> None:
    """Añade la clase a ``large_classes`` y ``god_classes`` si corresponde."""
    method_count = sum(1 for child in entity.children if child.entity_type == "method")
    is_large = method_count >= _LARGE_CLASS_METHOD_COUNT
    if is_large:
        patterns["large_classes"].append(
            {"name": qualified_name, "file": file_path, "method_count": method_count}
        )

    lcom = scalar_of("lcom4", entity.metrics.metrics.get("lcom4"))
    if lcom is None or lcom < god_limits["lcom4"]:
        return

    size = _class_size_metrics(entity)
    # Baja cohesión solo delata una "god class" si además la clase es compleja o grande
    limits = {
        "cyclomatic_complexity": god_limits["cyclomatic_complexity"],
        "lines_of_code": god_limits["lines_of_code"],
        "cbo": god_limits["advanced_coupling"],
    }
    if is_large or any(size[key] >= limit for key, limit in limits.items()):
        patterns["god_classes"].append(
            {
                "name": qualified_name,
                "file": file_path,
                "lcom4": lcom,
                "cyclomatic_complexity": size["cyclomatic_complexity"],
                "lines_of_code": size["lines_of_code"],
                "method_count": method_count,
                "cbo": size["cbo"],
            }
        )


def _class_size_metrics(entity: EntityAnalysisResult) -> dict[str, Any]:
    """Complejidad, líneas y CBO de una clase (0 si no están)."""
    metrics = entity.metrics.metrics
    coupling = metrics.get("advanced_coupling", {})
    return {
        "cyclomatic_complexity": scalar_of(
            "cyclomatic_complexity", metrics.get("cyclomatic_complexity")
        )
        or 0,
        "lines_of_code": scalar_of("lines_of_code", metrics.get("lines_of_code")) or 0,
        "cbo": _numeric(coupling.get("cbo", 0)) if isinstance(coupling, dict) else 0,
    }


def thresholds_info(results: ProjectAnalysisResult | None = None) -> dict[str, Any]:
    """Información sobre los umbrales utilizados (registradas y opcionales presentes)."""
    try:
        from pypex.core._thresholds import extra_metrics_in_results
        from pypex.metrics.registry import get_registry
        from pypex.metrics.thresholds import get_threshold_config

        threshold_config = get_threshold_config()

        available = list(get_registry().get_available_metrics())
        metric_names = (
            available + extra_metrics_in_results(results, set(available))
            if results is not None
            else available
        )
        info: dict[str, Any] = {"active_profile": threshold_config.active_profile}
        for metric_name in metric_names:
            try:
                info[metric_name] = threshold_config.get_thresholds(metric_name)
            except Exception:
                pass

        return info
    except Exception:
        return {}


def strict_json(value: Any) -> Any:
    """Copia de ``value`` apta para JSON estricto (RFC 8259).

    Los ``float`` no finitos (``NaN``, ``Infinity``, ``-Infinity``) pasan a ``None``
    (``null``) en cualquier nivel de diccionarios, listas, tuplas y conjuntos; los
    booleanos y el resto de valores se conservan.
    """
    match value:
        case float():
            return value if math.isfinite(value) else None
        case dict():
            return {key: strict_json(item) for key, item in value.items()}
        case list() | tuple() | set() | frozenset():
            return [strict_json(item) for item in value]
        case _:
            return value


def json_default(obj: Any) -> Any:
    """Serializador para objetos no serializables por defecto (ya saneado)."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return strict_json(list(obj))
    return strict_json(obj.__dict__) if hasattr(obj, "__dict__") else str(obj)
