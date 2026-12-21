"""Scores de calidad y reportes de calidad básico y detallado.

Los dos reportes usan **la misma fórmula** de score (``quality_score``):

* Cada entidad distinta (función, método o clase) cuenta una sola vez, ponderada por el
  nivel más grave que alcanza en alguna métrica: 1 si llega a VERY_HIGH
  (``valor >= high``) y 0.5 si su peor nivel es HIGH (``medium <= valor < high``).
  La base es ``100 * (1 - penalizadas / entidades)``.
* La base se multiplica por la proporción de archivos analizados con éxito (con la
  mitad de los archivos fallidos el score nunca supera 50) y se restan 10 puntos
  (máximo 50) por cada error crítico que no corresponde a un archivo fallido (p. ej.
  un fallo de las métricas de proyecto).
* Sin entidades: 100 si no hubo ningún problema fatal (proyecto válido sin funciones ni
  clases) y 0 si lo hubo (p. ej. todos los archivos con errores de sintaxis).

Como los umbrales del perfil crecen de ``strict`` a ``permissive``, el score es
monótono: ``score(strict) <= score(normal) <= score(permissive)``, y con el mismo
perfil el score básico y el detallado son idénticos.
"""

from dataclasses import dataclass, field
from typing import Any

from pypex.core._metric_values import resolve_metric
from pypex.core._problems import entities_above_threshold
from pypex.core._recommendations import generate_recommendations
from pypex.core._thresholds import extra_metrics_in_results, registered_metrics
from pypex.core.results import EntityAnalysisResult, ErrorSeverity, ProjectAnalysisResult
from pypex.metrics.thresholds import get_threshold_config, level_for_value
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)

# Peso de una entidad en el score avanzado según su nivel más grave: HIGH (``>= medium``)
# o VERY_HIGH (``>= high``)
HIGH_SEVERITY_WEIGHT = 0.5
VERY_HIGH_SEVERITY_WEIGHT = 1.0

# Nivel de umbral del análisis básico. ``ThresholdConfig.get_thresholds()`` ya escala los
# umbrales según el perfil activo (strict < normal < permissive).
BASIC_THRESHOLD_LEVEL = "medium"

# Puntos que resta cada error crítico ajeno a un archivo fallido, y el máximo total
_CRITICAL_ERROR_PENALTY = 10
_MAX_CRITICAL_PENALTY = 50

# Entidades más problemáticas que se detallan por métrica en el análisis avanzado
_TOP_PROBLEMATIC_LIMIT = 5


def unique_entities(
    problematic: dict[str, list[EntityAnalysisResult]],
) -> dict[int, EntityAnalysisResult]:
    """Entidades problemáticas sin repetir (una entidad puede fallar en varias métricas)."""
    return {id(entity): entity for entities in problematic.values() for entity in entities}


def count_entities(results: ProjectAnalysisResult) -> int:
    """Funciones, métodos y clases de los archivos analizados con éxito.

    Cuenta las entidades anidadas a cualquier profundidad (clases internas, sus
    métodos...), las mismas que recorren las búsquedas de entidades problemáticas.
    """
    return sum(
        sum(1 for _entity in file.iter_entities())
        for file in results.files.values()
        if file.was_successful
    )


def count_critical_errors(results: ProjectAnalysisResult) -> int:
    """Errores de análisis con severidad crítica."""
    return sum(1 for error in results.get_all_errors() if error.severity == ErrorSeverity.CRITICAL)


def count_fatal_problems(results: ProjectAnalysisResult) -> int:
    """Errores críticos más archivos fallidos sin error crítico propio.

    Un archivo que no se ha podido analizar (p. ej. por un error de sintaxis, que se
    registra con severidad ERROR) no aporta entidades, así que sus problemas no se
    reflejan en la base del score. Los archivos que ya tienen un error crítico no se
    cuentan dos veces.
    """
    failed_without_critical = sum(
        1
        for file in results.files.values()
        if not file.was_successful
        and not any(error.severity == ErrorSeverity.CRITICAL for error in file.errors)
    )
    return count_critical_errors(results) + failed_without_critical


def _failed_file_count(results: ProjectAnalysisResult) -> int:
    """Archivos que no se han podido analizar."""
    return sum(1 for file in results.files.values() if not file.was_successful)


def _critical_errors_outside_failed_files(results: ProjectAnalysisResult) -> int:
    """Errores críticos que no son el motivo del fallo de un archivo.

    Los de los archivos fallidos ya se reflejan en la proporción de archivos
    analizados; el resto (p. ej. un fallo de las métricas de proyecto) se penaliza
    aparte.
    """
    in_failed_files = sum(
        1
        for file in results.files.values()
        if not file.was_successful
        for error in file.errors
        if error.severity == ErrorSeverity.CRITICAL
    )
    return max(0, count_critical_errors(results) - in_failed_files)


def entity_score(results: ProjectAnalysisResult, penalized_entities: float) -> float:
    """Score 0-100 a partir del número (ponderado) de entidades con problemas.

    Ver el docstring del módulo: base ``100 * (1 - penalizadas / entidades)``
    escalada por la proporción de archivos analizados con éxito, menos 10 puntos
    (máximo 50) por error crítico ajeno a los archivos fallidos. Sin entidades:
    si hay archivos (p. ej. scripts sin ``def``/``class``), la base es 100 escalada
    por la proporción de archivos válidos (así 9/10 válidos da 90 y 0/10 da 0); sin
    archivos, 0 si hubo problemas fatales y 100 si no.
    """
    total_entities = count_entities(results)
    total_files = len(results.files)
    if total_entities == 0:
        if total_files == 0:
            return 0.0 if count_fatal_problems(results) > 0 else 100.0
        base_score = 100.0
    else:
        base_score = max(0.0, 100 - (penalized_entities / total_entities * 100))
    if total_files > 0:
        base_score *= (total_files - _failed_file_count(results)) / total_files
    critical_penalty = min(
        _critical_errors_outside_failed_files(results) * _CRITICAL_ERROR_PENALTY,
        _MAX_CRITICAL_PENALTY,
    )
    return max(0.0, base_score - critical_penalty)


def calculate_quality_score(
    results: ProjectAnalysisResult,
    problematic: dict[str, list[EntityAnalysisResult]],
) -> float:
    """Score (0-100) que cuenta 1 por cada entidad distinta de ``problematic``.

    Utilidad para puntuar un conjunto arbitrario de entidades problemáticas con la
    misma escala que los reportes (``entity_score``). Los reportes de calidad no la
    usan: ponderan cada entidad por su nivel más grave (ver ``quality_score``).
    """
    return entity_score(results, len(unique_entities(problematic)) * VERY_HIGH_SEVERITY_WEIGHT)


def quality_score(results: ProjectAnalysisResult) -> float:
    """Score de calidad (0-100) del perfil activo: el de los dos reportes de calidad."""
    return entity_score(results, _analyze_metrics(results)[1].penalized_entities())


# --- Análisis básico -----------------------------------------------------------------


def basic_quality_report(results: ProjectAnalysisResult, threshold_profile: str) -> dict[str, Any]:
    """Reporte de calidad básico: entidades que alcanzan el umbral ``medium`` del perfil.

    ``overall_quality_score`` es el mismo score que ``overall_score`` del detallado
    (ver el docstring del módulo).
    """
    metrics_analysis, tally = _analyze_metrics(results)
    problematic = {metric: tally.by_metric.get(metric, []) for metric in metrics_analysis}
    return {
        "analysis_type": "basic",
        "threshold_profile": threshold_profile,
        "threshold_level": BASIC_THRESHOLD_LEVEL,
        **_basic_scores(results, problematic, tally),
        **_error_summary(results, tally),
        "recommendations": generate_recommendations(problematic),
    }


def _basic_scores(
    results: ProjectAnalysisResult,
    problematic: dict[str, list[EntityAnalysisResult]],
    tally: "_SeverityTally",
) -> dict[str, Any]:
    """Score y conteos de entidades problemáticas (por métrica y distintas)."""
    unique_problematic = len(tally.high)
    logger.debug(f"Encontradas {unique_problematic} entidades problemáticas distintas")

    score = entity_score(results, tally.penalized_entities())
    logger.info(f"Puntuación de calidad calculada: {score:.2f}")

    return {
        "overall_quality_score": score,
        "total_entities": count_entities(results),
        "problematic_entities": {metric: len(entities) for metric, entities in problematic.items()},
        "unique_problematic_entities": unique_problematic,
    }


def _error_summary(
    results: ProjectAnalysisResult, tally: "_SeverityTally | None" = None
) -> dict[str, int]:
    """Archivos con fallos, errores o entidades problemáticas, y número de errores críticos."""
    problematic_ids = tally.high.keys() if tally is not None else frozenset()
    return {
        "files_with_issues": sum(
            1
            for file in results.files.values()
            if not file.was_successful
            or file.errors
            or any(id(entity) in problematic_ids for entity in file.iter_entities())
        ),
        "critical_errors": count_critical_errors(results),
    }


# --- Análisis detallado --------------------------------------------------------------


@dataclass
class _SeverityTally:
    """Entidades distintas (por identidad) en VERY_HIGH y en HIGH o superior."""

    very_high: dict[int, EntityAnalysisResult] = field(default_factory=dict)
    high: dict[int, EntityAnalysisResult] = field(default_factory=dict)
    # Entidades en HIGH o superior de cada métrica (de mayor a menor valor)
    by_metric: dict[str, list[EntityAnalysisResult]] = field(default_factory=dict)

    def add(
        self, metric_name: str, very_high: list[dict[str, Any]], high: list[dict[str, Any]]
    ) -> None:
        """Registra las entidades de una métrica en VERY_HIGH y en HIGH o superior."""
        self.very_high.update((id(info["entity"]), info["entity"]) for info in very_high)
        self.high.update((id(info["entity"]), info["entity"]) for info in high)
        self.by_metric[metric_name] = [info["entity"] for info in high]

    def penalized_entities(self) -> float:
        """Entidades ponderadas por su peor nivel: 1 en VERY_HIGH y 0.5 solo en HIGH."""
        high_only = self.high.keys() - self.very_high.keys()
        return (
            len(self.very_high) * VERY_HIGH_SEVERITY_WEIGHT + len(high_only) * HIGH_SEVERITY_WEIGHT
        )


def detailed_quality_report(
    results: ProjectAnalysisResult, threshold_profile: str
) -> dict[str, Any]:
    """Reporte de calidad detallado con el análisis de cada métrica registrada.

    El score (``overall_score``) es el mismo que ``overall_quality_score`` del básico
    (ver el docstring del módulo). ``total_problems`` es el número de entidades
    distintas con alguna métrica en VERY_HIGH.

    En ``metrics_analysis[métrica]``, ``high_complexity_entities`` (entidades en
    VERY_HIGH) y ``medium_complexity_entities`` (en HIGH **o superior**, así que
    incluye las anteriores) se conservan por compatibilidad; ``very_high_entities``
    y ``high_only_entities`` (solo HIGH) son conteos disjuntos.
    """
    metrics_analysis, tally = _analyze_metrics(results)
    return {
        "analysis_type": "advanced",
        "threshold_profile": threshold_profile,
        "threshold_level": "high",
        "overall_score": entity_score(results, tally.penalized_entities()),
        "total_entities_analyzed": count_entities(results),
        "metrics_analysis": metrics_analysis,
        "total_problems": len(tally.very_high),
        "recommendations": generate_recommendations(_high_counts(metrics_analysis)),
    }


def _analyze_metrics(
    results: ProjectAnalysisResult,
) -> tuple[dict[str, dict[str, Any]], _SeverityTally]:
    """Análisis de cada métrica registrada (y las opcionales presentes) y entidades por nivel."""
    from pypex.metrics import get_registry

    registry = get_registry()
    tally = _SeverityTally()
    metrics_analysis: dict[str, dict[str, Any]] = {}
    registered = list(registered_metrics())
    registered_set = set(registered)
    for metric_name in [*registered, *extra_metrics_in_results(results, registered_set)]:
        metrics_analysis[metric_name] = _analyze_metric(
            results, registry, metric_name, tally, is_registered=metric_name in registered_set
        )
    return metrics_analysis, tally


def _analyze_metric(
    results: ProjectAnalysisResult,
    registry: Any,
    metric_name: str,
    tally: _SeverityTally,
    *,
    is_registered: bool = True,
) -> dict[str, Any]:
    """Entidades en HIGH/VERY_HIGH de una métrica y sus casos más graves.

    Un fallo al evaluar una métrica registrada queda registrado como ``{"error": mensaje}``.
    """
    try:
        metric = registry.get_metric(metric_name) if is_registered else resolve_metric(metric_name)
        very_high = entities_above_threshold(results, metric_name, "high")
        high = entities_above_threshold(results, metric_name, "medium")
        analysis = {
            "high_complexity_entities": len(very_high),
            "medium_complexity_entities": len(high),
            "very_high_entities": len(very_high),
            "high_only_entities": len(high) - len(very_high),
            "top_problematic": [
                _describe_problem(metric, info, metric_name)
                for info in very_high[:_TOP_PROBLEMATIC_LIMIT]
                if info["metric_value"] is not None
            ],
        }
        tally.add(metric_name, very_high, high)
    except Exception as e:
        analysis = {"error": str(e)}
    return analysis


def _describe_problem(
    metric: Any, info: dict[str, Any], metric_name: str | None = None
) -> dict[str, Any]:
    """Descripción de una entidad problemática para el reporte detallado."""
    entity = info["entity"]
    resolved_name = metric_name or str(getattr(metric, "name", ""))
    return {
        "entity": entity.name,
        "type": entity.entity_type,
        "value": info["metric_value"],
        "interpretation": _interpret(
            metric, resolved_name, info["metric_value"], entity.entity_type
        ),
        "file": info["file_path"],
    }


def _interpret(metric: Any, metric_name: str, value: float, entity_type: str | None = None) -> str:
    """Interpretación del valor según la métrica, o ``"N/A"`` si no se puede obtener.

    El tipo de entidad permite a las métricas con escalas propias por tipo (p. ej.
    líneas de código de una clase) interpretar el valor con los umbrales adecuados.
    """
    try:
        if metric is None:
            return level_for_value(
                float(value), get_threshold_config().get_thresholds(metric_name)
            ).value
        interpretation: str = metric.interpret(float(value), entity_type=entity_type)
    except Exception:
        interpretation = "N/A"
    return interpretation


def _high_counts(metrics_analysis: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Entidades en VERY_HIGH de cada métrica analizada sin error."""
    return {
        metric: analysis["high_complexity_entities"]
        for metric, analysis in metrics_analysis.items()
        if "high_complexity_entities" in analysis
    }
