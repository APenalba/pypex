"""Sistema de umbrales configurables para interpretación de métricas PyPex.

Este módulo implementa un sistema flexible de umbrales que permite interpretar
valores de métricas en diferentes niveles de complejidad. Soporta múltiples perfiles
de calidad y personalización de umbrales por métrica específica.

Classes:
    ComplexityLevel: Enum de niveles de complejidad
    ThresholdConfig: Configurador principal de umbrales

Functions:
    get_threshold_config: Obtiene la instancia singleton de configuración
    level_for_value: Nivel de complejidad de un valor según unos umbrales

Note:
    El sistema soporta perfiles de calidad (strict, normal, permissive) que ajustan
    automáticamente los umbrales según el nivel de rigor deseado.

    Cada métrica define sus propios umbrales por defecto. El ConfigService
    puede sobreescribir estos valores por configuración.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any

from pypex.services.config_service import threshold_levels_error
from pypex.services.logging_service import get_logger

logger = get_logger(__name__)


class ComplexityLevel(Enum):
    """Niveles de complejidad para interpretación de métricas."""

    LOW = "Baja"
    MEDIUM = "Media"
    HIGH = "Alta"
    VERY_HIGH = "Muy Alta"


# Claves de umbral en orden creciente y el nivel de los valores que quedan por debajo.
_THRESHOLD_LEVELS = (
    ("low", ComplexityLevel.LOW),
    ("medium", ComplexityLevel.MEDIUM),
    ("high", ComplexityLevel.HIGH),
)
_THRESHOLD_KEYS = tuple(key for key, _ in _THRESHOLD_LEVELS)

# Umbrales genéricos de una métrica sin umbrales propios. Es la única fuente de estos
# valores: ``pypex.core._thresholds`` los reutiliza como valores por defecto.
GENERIC_THRESHOLDS: dict[str, float] = {"low": 5.0, "medium": 10.0, "high": 15.0}

# Métricas opcionales conocidas que no se registran por defecto: (umbrales base, techo
# opcional al que se acotan los umbrales tras aplicar el perfil o la configuración).
_OPT_IN_METRIC_THRESHOLDS: dict[str, tuple[dict[str, float], float | None]] = {
    "maintainability_index": ({"low": 50.0, "medium": 62.0, "high": 80.0}, 100.0),
}

# Perfiles válidos
THRESHOLD_PROFILES = ("strict", "normal", "permissive")

# Perfil con el que se resuelven temporalmente los umbrales en el contexto actual (hilo
# o tarea) sin modificar el perfil activo global (ver ``ThresholdConfig.profile_scope``)
_PROFILE_OVERRIDE: ContextVar[str | None] = ContextVar("pypex_profile_override", default=None)


def level_for_value(value: float, thresholds: dict[str, float]) -> ComplexityLevel:
    """Nivel de complejidad de ``value``: el del primer umbral que no alcanza.

    Args:
        value: Valor a interpretar.
        thresholds: Umbrales ``low``, ``medium`` y ``high``.

    Returns:
        ComplexityLevel: ``VERY_HIGH`` si el valor alcanza el umbral ``high``.
    """
    return next(
        (level for key, level in _THRESHOLD_LEVELS if value < thresholds[key]),
        ComplexityLevel.VERY_HIGH,
    )


class ThresholdConfig:
    """Configurador de umbrales para interpretación de métricas de complejidad.

    Esta clase gestiona los umbrales utilizados para interpretar valores de métricas
    y clasificarlos en niveles de complejidad. Soporta perfiles de calidad predefinidos
    y personalización de umbrales específicos por métrica.

    Se integra con ConfigService y obtiene umbrales por defecto de cada métrica.

    Attributes:
        _config_service: Servicio de configuración para obtener umbrales personalizados
        _metric_registry: Registro de métricas para obtener umbrales por defecto
        _active_profile: Perfil de calidad activo
        _profiles: Configuraciones de perfiles disponibles

    Example:
        >>> config = get_threshold_config()
        >>> config.set_active_profile("strict")
        >>> umbrales = config.get_thresholds("cyclomatic_complexity")
        >>> nivel = config.interpret_value("cyclomatic_complexity", 15)

    Note:
        Los perfiles ajustan automáticamente todos los umbrales:
        - strict: Umbrales más bajos (mayor rigor)
        - normal: Umbrales estándar
        - permissive: Umbrales más altos (menor rigor)
    """

    def __init__(self):
        """Inicializa la configuración de umbrales con integración a ConfigService."""
        # Lazy import para evitar ciclos de dependencia
        self._config_service = None
        self._metric_registry = None

        # Perfiles predefinidos (modificadores para los umbrales base)
        self._profiles = {
            "strict": {
                "multiplier": 0.7,  # Reduce los umbrales (más estricto)
            },
            "normal": {
                "multiplier": 1.0,  # Sin modificación
            },
            "permissive": {
                "multiplier": 1.5,  # Aumenta los umbrales (más permisivo)
            },
        }

        self._active_profile = "normal"

    @property
    def active_profile(self) -> str:
        """Perfil de umbrales activo (``strict``, ``normal`` o ``permissive``)."""
        return self._active_profile

    @property
    def effective_profile(self) -> str:
        """Perfil con el que se resuelven ahora los umbrales sin perfil explícito.

        Es el de ``profile_scope`` si hay uno abierto en este contexto o, si no, el
        perfil activo.
        """
        return _PROFILE_OVERRIDE.get() or self._active_profile

    @contextmanager
    def profile_scope(self, profile: str | None) -> Iterator[None]:
        """Resuelve los umbrales con ``profile`` dentro del bloque, sin cambiar el activo.

        El perfil se guarda en una ``ContextVar``: es local al hilo o tarea actual, así
        que las consultas concurrentes con otros perfiles no se ven afectadas y
        ``active_profile`` no cambia nunca. Un perfil no válido se trata como
        ``normal`` (igual que en ``get_thresholds``); con None no se cambia nada.
        """
        if profile is None:
            yield
            return
        if profile not in self._profiles:
            logger.warning(f"Perfil '{profile}' no válido. Usando perfil normal.")
            profile = "normal"
        token = _PROFILE_OVERRIDE.set(profile)
        try:
            yield
        finally:
            _PROFILE_OVERRIDE.reset(token)

    def _get_config_service(self):
        """Obtiene el servicio de configuración de forma lazy.

        Si el singleton de ``ConfigService`` se ha sustituido (p. ej. en pruebas) se
        vuelve a obtener, en lugar de seguir usando una instancia antigua.
        """
        from pypex.services.config_service import ConfigService

        current = self._config_service
        if isinstance(current, ConfigService) and current is not ConfigService._instance:
            self._config_service = None
        if self._config_service is None:
            try:
                from pypex.services.config_service import get_config

                self._config_service = get_config()
            except ImportError:
                logger.warning("ConfigService no disponible")
                self._config_service = None
        return self._config_service

    def _get_metric_registry(self):
        """Obtiene el registro de métricas de forma lazy."""
        if self._metric_registry is None:
            try:
                # Lazy import para evitar ciclos de dependencia
                from pypex.metrics.registry import get_registry

                self._metric_registry = get_registry()
            except ImportError:
                logger.warning("MetricsRegistry no disponible")
                self._metric_registry = None
        return self._metric_registry

    def get_default_thresholds(self, metric_name: str) -> dict[str, float]:
        """Obtiene los umbrales por defecto de una métrica específica.

        Args:
            metric_name: Nombre de la métrica.

        Returns:
            Dict[str, float]: Umbrales por defecto de la métrica.
        """
        registry = self._get_metric_registry()
        if registry:
            try:
                metric = registry.get_metric(metric_name)
                thresholds: dict[str, float] = metric.get_default_thresholds()
                return thresholds
            except Exception as e:
                if metric_name not in _OPT_IN_METRIC_THRESHOLDS:
                    logger.warning(
                        f"No se pudo obtener umbrales por defecto para {metric_name}: {e}"
                    )

        if metric_name in _OPT_IN_METRIC_THRESHOLDS:
            return dict(_OPT_IN_METRIC_THRESHOLDS[metric_name][0])

        # Fallback a umbrales genéricos
        return self._get_generic_thresholds(metric_name)

    def _get_generic_thresholds(self, metric_name: str) -> dict[str, float]:
        """Obtiene umbrales genéricos como fallback final.

        Args:
            metric_name: Nombre de la métrica.

        Returns:
            Dict[str, float]: Umbrales genéricos.
        """
        logger.warning(f"Usando umbrales genéricos para métrica desconocida: {metric_name}")
        return dict(GENERIC_THRESHOLDS)

    def _validate_thresholds(self, thresholds: Any) -> dict[str, float]:
        """Valida un diccionario de umbrales y devuelve una copia defensiva.

        Args:
            thresholds: Valor a validar.

        Returns:
            Dict[str, float]: Copia nueva con las claves ``low``, ``medium`` y ``high``.

        Raises:
            ValueError: Si no es un dict con las tres claves, si algún valor no es
                un número finito (los ``bool`` se rechazan) o si no se cumple
                ``low <= medium <= high``.
        """
        # Misma validación que la sección ``thresholds`` de los archivos de configuración
        error = threshold_levels_error(thresholds)
        if error is not None:
            raise ValueError(error)

        return {key: float(thresholds[key]) for key in _THRESHOLD_KEYS}

    def get_thresholds(self, metric_name: str, profile: str | None = None) -> dict[str, float]:
        """Obtiene los umbrales para una métrica específica.

        Args:
            metric_name: Nombre de la métrica.
            profile: Perfil a usar (None para usar ``effective_profile``: el de un
                ``profile_scope`` abierto o, si no hay, el activo). Consultar con un
                perfil explícito nunca cambia el perfil activo.

        Returns:
            Dict[str, float]: Copia con los umbrales (low, medium, high).
        """
        cap = _OPT_IN_METRIC_THRESHOLDS.get(metric_name, ({}, None))[1]

        def _apply_cap(values: dict[str, float]) -> dict[str, float]:
            if cap is None:
                return values
            return {level: min(cap, value) for level, value in values.items()}

        # 1. Intentar obtener desde ConfigService (PRIORIDAD MÁXIMA - NO aplicar perfiles)
        config_service = self._get_config_service()
        if config_service:
            config_thresholds = config_service.get(f"thresholds.{metric_name}")
            if config_thresholds:
                try:
                    # Los umbrales personalizados NO se ven afectados por perfiles
                    return _apply_cap(self._validate_thresholds(config_thresholds))
                except ValueError as e:
                    logger.warning(
                        f"Umbrales personalizados no válidos para '{metric_name}': {e}. "
                        f"Usando umbrales por defecto."
                    )

        # 2. Si no hay configuración personalizada, obtener umbrales por defecto de la métrica
        base_thresholds = self.get_default_thresholds(metric_name)

        # 3. Aplicar perfiles SOLO a umbrales por defecto (no personalizados)
        profile_to_use = profile if profile is not None else self.effective_profile

        # Aplicar modificadores según el perfil especificado
        if profile_to_use != "normal":
            if profile_to_use in self._profiles:
                profile_config = self._profiles[profile_to_use]
                multiplier = profile_config["multiplier"]

                return _apply_cap(
                    {level: value * multiplier for level, value in base_thresholds.items()}
                )
            else:
                logger.warning(f"Perfil '{profile_to_use}' no válido. Usando perfil normal.")

        return _apply_cap(dict(base_thresholds))

    def set_thresholds(self, metric_name: str, thresholds: dict[str, float]) -> None:
        """Establece umbrales personalizados para una métrica en ConfigService.

        Args:
            metric_name: Nombre de la métrica.
            thresholds: Diccionario con umbrales (low, medium, high).

        Raises:
            ValueError: Si el diccionario de umbrales no es válido.
        """
        validated = self._validate_thresholds(thresholds)

        config_service = self._get_config_service()
        if config_service:
            config_service.set(f"thresholds.{metric_name}", validated)
            logger.debug(f"Umbrales actualizados en ConfigService para la métrica '{metric_name}'")
        else:
            logger.warning(
                f"ConfigService no disponible. No se pudieron guardar umbrales para '{metric_name}'"
            )

    def get_profile_multiplier(self, profile: str | None = None) -> float:
        """Obtiene el multiplicador de umbrales del perfil indicado (o el activo).

        Args:
            profile: Perfil a consultar (None para usar ``effective_profile``).

        Returns:
            float: Multiplicador del perfil; 1.0 si el perfil no es válido.
        """
        profile_name = profile if profile is not None else self.effective_profile
        return float(self._profiles.get(profile_name, {"multiplier": 1.0})["multiplier"])

    def set_active_profile(self, profile_name: str) -> None:
        """Establece el perfil activo para los umbrales.

        Args:
            profile_name: Nombre del perfil ('strict', 'normal', 'permissive').

        Raises:
            ValueError: Si el perfil no es válido.
        """
        if profile_name not in self._profiles:
            raise ValueError(
                f"Perfil '{profile_name}' no válido. Perfiles disponibles: {list(self._profiles.keys())}"
            )

        self._active_profile = profile_name
        self._sync_config_profile(profile_name)
        logger.debug(f"Perfil de umbrales cambiado a '{profile_name}'")

    def _sync_config_profile(self, profile_name: str) -> None:
        """Refleja el perfil activo en ``thresholds_profile`` de ConfigService.

        Así la configuración y ``active_profile`` nunca discrepan (los reportes leen
        el perfil de cualquiera de los dos).
        """
        config_service = self._get_config_service()
        try:
            if config_service and config_service.get("thresholds_profile") != profile_name:
                config_service.set("thresholds_profile", profile_name)
        except Exception as e:  # pragma: no cover - servicio sustituido en pruebas
            logger.debug(f"No se pudo sincronizar thresholds_profile: {e}")

    def interpret_value(self, metric_name: str, value: float) -> ComplexityLevel:
        """Interpreta un valor según los umbrales de una métrica.

        Args:
            metric_name: Nombre de la métrica.
            value: Valor a interpretar.

        Returns:
            ComplexityLevel: Nivel de complejidad interpretado.
        """
        return level_for_value(value, self.get_thresholds(metric_name))


# Singleton para acceso global
_config_instance: ThresholdConfig | None = None


def get_threshold_config() -> ThresholdConfig:
    """Obtiene la instancia global de configuración de umbrales.

    Returns:
        ThresholdConfig: Instancia de configuración.
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = ThresholdConfig()
    return _config_instance


def reset_threshold_config() -> None:
    """Restablece el perfil activo a ``normal`` y olvida los servicios en caché.

    Lo usa la CLI entre invocaciones en un mismo proceso para que el perfil de una
    ejecución no se filtre a la siguiente.
    """
    config = get_threshold_config()
    config._active_profile = "normal"
    config._config_service = None
    config._metric_registry = None
