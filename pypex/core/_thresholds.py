"""Resolución de umbrales de métricas para el procesamiento de resultados.

Obtiene de ``ThresholdConfig`` y del registro de métricas los umbrales por nivel
(``low``/``medium``/``high``), por perfil y por tipo de entidad, con valores por defecto
fijos cuando una métrica no tiene umbrales configurados.

Semántica de ``level``: es la **clave del umbral** que el valor debe alcanzar
(``valor >= umbrales[level]``), no el nivel de complejidad resultante:

* ``"low"``: complejidad Media o superior (``ComplexityLevel.MEDIUM``).
* ``"medium"``: complejidad Alta o superior (``ComplexityLevel.HIGH``).
* ``"high"``: complejidad Muy Alta (``ComplexityLevel.VERY_HIGH``).
* ``"very_high"``: alias de ``"high"`` (mismo umbral), aceptado por compatibilidad.

Cualquier otro nivel es un error (``ValueError``) en lugar de tratarse en silencio como
``"high"``. Las consultas con un perfil explícito nunca modifican el perfil activo de
``ThresholdConfig`` (ver ``ThresholdConfig.profile_scope``).
"""

import inspect
from collections.abc import Callable

from pypex.core._metric_values import (
    aggregation_entity_type,
    is_number,
    iter_successful_entities,
    registered_metric,
    resolve_metric,
)
from pypex.core.results import EntityAnalysisResult, ProjectAnalysisResult
from pypex.metrics.thresholds import GENERIC_THRESHOLDS, get_threshold_config

# Umbrales por nivel cuando una métrica no tiene umbrales configurados (los mismos que
# ``ThresholdConfig`` usa para una métrica desconocida)
_DEFAULT_THRESHOLDS = GENERIC_THRESHOLDS

# Niveles con umbral propio; "very_high" es un alias de "high"
_THRESHOLD_LEVELS = ("low", "medium", "high")
_LEVEL_ALIASES = {"very_high": "high"}

# Métricas que se usan si no se puede consultar el registro
_FALLBACK_METRICS = (
    "cyclomatic_complexity",
    "cognitive_complexity",
    "fan_in_out",
    "lcom4",
    "nesting_depth",
)


def threshold_key(level: str) -> str:
    """Clave de umbral de ``level`` (``"very_high"`` -> ``"high"``).

    Raises:
        ValueError: Si ``level`` no es ``low``, ``medium``, ``high`` ni ``very_high``.
    """
    key = _LEVEL_ALIASES.get(level, level)
    if key not in _THRESHOLD_LEVELS:
        valid = ", ".join((*_THRESHOLD_LEVELS, *_LEVEL_ALIASES))
        raise ValueError(f"Nivel de umbral no válido: {level!r} (válidos: {valid})")
    return key


def registered_metrics() -> list[str]:
    """Obtiene dinámicamente todas las métricas registradas."""
    from pypex.metrics import get_registry

    try:
        return get_registry().get_available_metrics()
    except Exception:
        # Fallback a métricas conocidas si hay problemas
        return list(_FALLBACK_METRICS)


def extra_metrics_in_results(
    results: ProjectAnalysisResult, known: set[str] | frozenset[str] = frozenset()
) -> list[str]:
    """Métricas presentes en las entidades de ``results`` que no están en ``known``."""
    extras: list[str] = []
    seen = set(known)
    for _file_path, entity in iter_successful_entities(results):
        raw = getattr(entity.metrics, "metrics", None)
        if not isinstance(raw, dict):
            continue
        for metric_name in raw:
            if isinstance(metric_name, str) and metric_name not in seen:
                seen.add(metric_name)
                extras.append(metric_name)
    return extras


def metrics_in_results(results: ProjectAnalysisResult) -> list[str]:
    """Métricas registradas más cualquier métrica adicional presente en ``results``."""
    base = list(registered_metrics())
    return base + extra_metrics_in_results(results, set(base))


def metric_thresholds(metric_name: str, profile: str | None = None) -> dict[str, float]:
    """Umbrales ``{low, medium, high}`` configurados de ``metric_name`` para ``profile``."""
    return get_threshold_config().get_thresholds(metric_name, profile=profile)


def quality_thresholds(threshold_level: str = "medium") -> dict[str, float]:
    """Umbral de ``threshold_level`` de cada métrica registrada.

    Args:
        threshold_level: Clave de umbral ("low", "medium", "high" o su alias
            "very_high"); ver el docstring del módulo.
    """
    key = threshold_key(threshold_level)
    threshold_config = get_threshold_config()
    thresholds = {}
    for metric_name in registered_metrics():
        try:
            metric_levels = threshold_config.get_thresholds(metric_name)
            thresholds[metric_name] = metric_levels.get(key, _DEFAULT_THRESHOLDS[key])
        except Exception:
            # Si no hay thresholds configurados, usar valores por defecto según el nivel
            thresholds[metric_name] = _DEFAULT_THRESHOLDS[key]
    return thresholds


def resolve_threshold_value(metric_name: str, level: str, profile: str | None = None) -> float:
    """Obtiene el valor de umbral de ``metric_name`` para ``level``.

    Usa el perfil indicado o, si es None, el perfil activo de ``ThresholdConfig``.
    Si no hay umbrales configurados se usan valores por defecto fijos.

    Raises:
        ValueError: Si ``level`` no es un nivel válido (ver ``threshold_key``).
    """
    key = threshold_key(level)
    try:
        value = metric_thresholds(metric_name, profile).get(key)
    except Exception:
        value = None
    return float(value) if is_number(value) else _DEFAULT_THRESHOLDS[key]


def _accepts_profile(method: Callable[..., object]) -> bool:
    """Indica si ``method`` admite un argumento ``profile`` por nombre."""
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "profile" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _entity_thresholds(metric: object, entity_type: str | None, profile: str | None) -> object:
    """``metric.get_thresholds_for_entity`` resuelto con ``profile`` (o el activo).

    Si la métrica admite ``profile`` se le pasa; si no (la firma de ``IMetric`` solo
    recibe el tipo de entidad), se consulta dentro de ``ThresholdConfig.profile_scope``,
    que fija el perfil solo para este contexto sin modificar el perfil activo global.
    """
    method = metric.get_thresholds_for_entity  # type: ignore[attr-defined]
    if profile is None:
        return method(entity_type)
    if _accepts_profile(method):
        return method(entity_type, profile=profile)
    with get_threshold_config().profile_scope(profile):
        return method(entity_type)


def entity_threshold(
    metric_name: str,
    entity_type: str | None,
    level: str,
    default: float,
    profile: str | None = None,
) -> float:
    """Umbral de ``level`` para el tipo de entidad, o ``default`` si no hay uno propio.

    Con ``profile`` los umbrales por tipo se calculan con ese perfil sin cambiar el
    perfil activo de ``ThresholdConfig``.
    """
    key = threshold_key(level)
    metric = registered_metric(metric_name)
    if metric is None:
        metric = resolve_metric(metric_name)
    value = None
    if metric is not None:
        try:
            thresholds = _entity_thresholds(metric, entity_type, profile)
            value = thresholds.get(key) if isinstance(thresholds, dict) else None
        except Exception:
            value = None
    return float(value) if is_number(value) else default


def entity_threshold_resolver(
    metric_name: str, level: str, profile: str | None
) -> Callable[[EntityAnalysisResult], float]:
    """Devuelve la función que da el umbral de ``level`` aplicable a cada entidad.

    Las funciones y métodos usan el umbral general de la métrica; el resto de
    entidades usan el umbral de su tipo si la métrica lo define (p. ej. las clases en
    líneas de código), calculado una sola vez por tipo. Los umbrales se resuelven con
    ``profile`` o, si es None, con el perfil activo de ``ThresholdConfig``.
    """
    threshold_value = resolve_threshold_value(metric_name, level, profile)
    key = threshold_key(level)
    by_entity_type: dict[str, float] = {}

    def threshold_for(entity: EntityAnalysisResult) -> float:
        entity_type = aggregation_entity_type(entity)
        if entity_type is None or entity_type == "function":
            return threshold_value
        if entity_type not in by_entity_type:
            by_entity_type[entity_type] = entity_threshold(
                metric_name, entity_type, key, threshold_value, profile
            )
        return by_entity_type[entity_type]

    return threshold_for
