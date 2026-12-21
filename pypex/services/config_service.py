"""Servicio de configuración centralizado para PyPex.

Además del singleton ``ConfigService``, el módulo concentra la lectura y validación de
los archivos de configuración (``.pypex.yaml``, JSON o ``[tool.pypex]``) que comparten
la CLI y ``ConfigService.load_from_file``: ``read_config_file`` (parseo),
``validate_config`` (tipos, booleanos estrictos, umbrales), ``unknown_config_keys`` y
``resolve_config_paths`` (rutas relativas al directorio del archivo).
"""

import copy
import difflib
import json
import logging
import math
import re
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml

_logger = logging.getLogger("pypex.services.config_service")

# Patrones de exclusión por defecto: única fuente de verdad (``FileProcessor`` los usa
# cuando no se indican otros y ``ConfigService`` los expone como ``ignore_patterns``)
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    "**/__pycache__/**",
    "**/.git/**",
    "**/.venv/**",
    "**/venv/**",
    "**/.tox/**",
    "**/.mypy_cache/**",
    "**/.pytest_cache/**",
    "**/node_modules/**",
    "**/.ipynb_checkpoints/**",
)

# Archivos de configuración que se buscan automáticamente, en orden de preferencia
# dentro de cada directorio. ``pyproject.toml`` solo cuenta si tiene ``[tool.pypex]``.
CONFIG_FILE_NAMES = (".pypex.yaml", ".pypex.yml", "pypex.yaml", "pypex.yml")
PYPROJECT_FILE_NAME = "pyproject.toml"


def _read_toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _pypex_table(document: dict[str, Any]) -> Any:
    """Tabla ``[tool.pypex]`` de un documento TOML, o None si no existe."""
    tool = document.get("tool")
    return tool.get("pypex") if isinstance(tool, dict) else None


def parse_config_file(path: Path) -> Any:
    """Contenido de un archivo de configuración según su extensión.

    ``.json`` se lee como JSON y ``.toml`` como la tabla ``[tool.pypex]`` (p. ej. de
    ``pyproject.toml``); cualquier otra extensión, como YAML.

    Raises:
        ValueError: Si el archivo no es válido (``json.JSONDecodeError`` y
            ``tomllib.TOMLDecodeError`` son subclases) o si un ``.toml`` no tiene
            la tabla ``[tool.pypex]``.
        yaml.YAMLError: Si el YAML no es válido.
    """
    suffix = path.suffix.lower()
    if suffix == ".toml":
        table = _pypex_table(_read_toml(path))
        if table is None:
            raise ValueError(f"{path} no contiene una tabla [tool.pypex]")
        return table
    with open(path, encoding="utf-8") as f:
        return json.load(f) if suffix == ".json" else yaml.safe_load(f)


def _strip_toml_comments(text: str) -> str:
    """Elimina comentarios TOML (``# ...`` fuera de comillas) línea a línea."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        in_single = False
        in_double = False
        escaped = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if in_double and ch == "\\":
                escaped = True
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "'" and not in_double:
                in_single = not in_single
            elif ch == "#" and not in_single and not in_double:
                cut = idx
                break
        cleaned_lines.append(line[:cut])
    return "\n".join(cleaned_lines)


# Detecta cualquier grafía TOML válida (o cabecera sin cerrar) de ``tool.pypex`` tras
# retirar comentarios, evitando falsos positivos como ``[tool.pypex-other]``.
_TOML_TOOL = r"""(?:tool|"tool"|'tool')"""
_TOML_PYPEX = r"""(?:pypex|"pypex"|'pypex')"""
_RAW_PYPEX_TABLE_PATTERNS = (
    # [tool.pypex], [ tool.pypex ], ["tool".pypex], [tool."pypex"], [tool.pypex.x], [tool.pypex\n
    re.compile(rf"^\s*\[\s*{_TOML_TOOL}\s*\.\s*{_TOML_PYPEX}(?:\s*\.|\s*\]|\s*$)", re.MULTILINE),
    # Clave con puntos en raíz: tool.pypex.min_score = 99 o tool.pypex = { ... }
    re.compile(rf"^\s*{_TOML_TOOL}\s*\.\s*{_TOML_PYPEX}(?:\s*\.|\s*=)", re.MULTILINE),
    # Tabla en línea: tool = { pypex = { ... } }
    re.compile(rf"^\s*{_TOML_TOOL}\s*=\s*\{{[^}}]*\b{_TOML_PYPEX}\s*[.=]", re.MULTILINE),
    # Sección [tool] seguida (antes de la siguiente cabecera [...]) de pypex.x / pypex =
    re.compile(
        rf"^\s*\[\s*{_TOML_TOOL}\s*\][^\[]*?^\s*{_TOML_PYPEX}(?:\s*\.|\s*=)",
        re.MULTILINE | re.DOTALL,
    ),
)


def _raw_has_pypex_table(raw: bytes) -> bool:
    """Heurística sobre bytes de un TOML corrupto para detectar configuración de PyPex."""
    text = _strip_toml_comments(raw.decode("utf-8", errors="ignore"))
    return any(pattern.search(text) is not None for pattern in _RAW_PYPEX_TABLE_PATTERNS)


def has_pypex_table(path: Path) -> bool:
    """Indica si el TOML de ``path`` define ``[tool.pypex]``.

    Si un ``pyproject.toml`` falla al leer o parsear durante el autodescubrimiento:
    - Si sus bytes contienen una sección/clave ``tool.pypex``, se devuelve ``True``
      (con aviso) para que el cargador falle explícitamente en lugar de omitir en
      silencio las puertas de calidad configuradas.
    - En caso contrario (un ``pyproject.toml`` ajeno o corrupto sin tabla de PyPex), se
      emite un aviso y se omite.
    """
    try:
        document = _read_toml(path)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raw = b""
        try:
            raw = path.read_bytes()
        except OSError:
            pass
        if _raw_has_pypex_table(raw):
            _logger.warning(f"Configuración [tool.pypex] inválida en {path}: {e}")
            return True
        _logger.warning(f"Omitiendo {path} durante el autodescubrimiento ({e})")
        return False
    return _pypex_table(document) is not None


def _config_in_directory(directory: Path) -> Path | None:
    """Primer archivo de configuración de PyPex en ``directory``, o None."""
    candidates = (directory / name for name in CONFIG_FILE_NAMES)
    found = next((candidate for candidate in candidates if candidate.is_file()), None)
    pyproject = directory / PYPROJECT_FILE_NAME
    if found is None and pyproject.is_file() and has_pypex_table(pyproject):
        found = pyproject
    return found


def _search_directories(start: Path) -> Iterator[Path]:
    """``start`` (o su directorio) y sus padres hasta la raíz git o la del sistema.

    La raíz del repositorio (el directorio con ``.git``, que en un worktree es un
    archivo) se incluye y es el último directorio que se recorre.
    """
    directory = start if start.is_dir() else start.parent
    for candidate in (directory, *directory.parents):
        yield candidate
        if (candidate / ".git").exists():
            break


def discover_config_file(start: str | Path) -> Path | None:
    """Busca hacia arriba desde ``start`` el primer archivo de configuración de PyPex.

    En cada directorio se prueban, en orden, ``CONFIG_FILE_NAMES`` y después
    ``pyproject.toml`` si tiene la tabla ``[tool.pypex]``. La búsqueda se detiene en
    la raíz del repositorio git (incluida) o en la raíz del sistema de archivos.

    Returns:
        Ruta del archivo encontrado, o None si no hay ninguno.
    """
    directories = _search_directories(Path(start).resolve())
    found = (_config_in_directory(directory) for directory in directories)
    return next((path for path in found if path is not None), None)


# --- Archivos de configuración -----------------------------------------------------------


class ConfigError(ValueError):
    """Archivo de configuración con un contenido no válido (tipo, valor o estructura)."""


def read_config_file(path: str | Path) -> dict[str, Any]:
    """Contenido de un archivo de configuración como diccionario (sin validar).

    Un YAML vacío equivale a ``{}``; cualquier otro contenido que no sea un
    diccionario (``[]``, ``null`` en JSON, una cadena...) es un error.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ConfigError: Si el contenido no es un diccionario.
        ValueError: Si el archivo no es válido (JSON, TOML o un ``.toml`` sin
            ``[tool.pypex]``) o no está en UTF-8.
        yaml.YAMLError: Si el YAML no es válido.
        OSError: Si no se puede leer.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"El archivo de configuración {path} no existe")
    data = parse_config_file(path)
    is_yaml = path.suffix.lower() not in (".json", ".toml")
    if data is None and is_yaml:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"El archivo de configuración {path} debe contener un diccionario de opciones"
        )
    return data


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_str(value: Any) -> bool:
    return isinstance(value, str)


def _is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def _is_bool(value: Any) -> bool:
    """Solo ``true``/``false`` reales: la cadena ``"false"`` no es un booleano."""
    return isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_score(value: Any) -> bool:
    """Número (no booleano) finito entre 0 y 100."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    return is_number and math.isfinite(value) and 0 <= value <= 100


STR_CONFIG_KEYS = (
    "output_path",
    "output",
    "output_format",
    "format",
    "thresholds_profile",
    "verbosity",
    "log_file",
    "fail_on",
    "sarif_min_level",
    "junit_min_level",
)
STR_LIST_CONFIG_KEYS = ("ignore_patterns", "metrics", "exclude_metrics")
BOOL_CONFIG_KEYS = ("strict_parse", "verbose", "no_progress_bar")

# (clave, tipo esperado para el mensaje, comprobación), en el orden en que se validan
CONFIG_TYPE_RULES: tuple[tuple[str, str, Callable[[Any], bool]], ...] = (
    ("max_file_size", "un entero positivo", _is_positive_int),
    ("jobs", "un entero positivo", _is_positive_int),
    *((key, "una lista de cadenas", _is_str_list) for key in STR_LIST_CONFIG_KEYS),
    *((key, "una cadena de texto", _is_str) for key in STR_CONFIG_KEYS),
    ("min_score", "un número entre 0 y 100", _is_score),
    *((key, "un booleano (true/false)", _is_bool) for key in BOOL_CONFIG_KEYS),
    ("cache_dir", "una ruta de directorio (cadena no vacía)", _is_non_empty_str),
    ("thresholds", "un diccionario", _is_dict),
    ("logging", "un diccionario", _is_dict),
)

# Claves de primer nivel que reconoce PyPex; el resto se avisa (posibles erratas)
KNOWN_CONFIG_KEYS = frozenset(
    {key for key, _, _ in CONFIG_TYPE_RULES} | {"verbose", "no_progress_bar"}
)

# Claves admitidas en la sección ``logging`` del archivo de configuración
LOGGING_LEVEL_KEYS = ("console_level", "file_level")
LOGGING_KEYS = (*LOGGING_LEVEL_KEYS, "format", "date_format")

# Claves de umbral de una métrica, en orden creciente
THRESHOLD_KEYS = ("low", "medium", "high")

# Claves con rutas que, si son relativas, se resuelven desde el directorio del archivo
PATH_CONFIG_KEYS = ("cache_dir", "output_path", "output", "log_file")


def threshold_value_error(key: str, value: Any) -> str | None:
    """Motivo por el que ``value`` no es un umbral válido para ``key``, o None si lo es."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"El umbral '{key}' debe ser numérico, no {type(value).__name__}"
    return None if math.isfinite(value) else f"El umbral '{key}' debe ser un número finito"


def threshold_levels_error(thresholds: Any) -> str | None:
    """Motivo por el que ``thresholds`` no es un dict ``{low, medium, high}`` válido.

    Exige las tres claves con números finitos (los ``bool`` no cuentan) y
    ``low <= medium <= high``. Devuelve None si es válido.
    """
    if not isinstance(thresholds, dict):
        return "Los umbrales deben ser un diccionario"
    if any(key not in thresholds for key in THRESHOLD_KEYS):
        return "El diccionario de umbrales debe contener las claves 'low', 'medium' y 'high'"
    value_errors = (threshold_value_error(key, thresholds[key]) for key in THRESHOLD_KEYS)
    error = next((error for error in value_errors if error is not None), None)
    if error is None and not thresholds["low"] <= thresholds["medium"] <= thresholds["high"]:
        error = "Los umbrales deben cumplir low <= medium <= high"
    return error


def _logging_entry_error(key: Any, value: Any, valid_levels: dict[str, int]) -> str | None:
    """Motivo por el que una entrada de la sección ``logging`` no es válida, o None."""
    if key not in LOGGING_KEYS:
        error = f"clave desconocida {key!r} (claves válidas: {', '.join(LOGGING_KEYS)})"
    elif value is None:
        error = None
    elif not isinstance(value, str):
        error = f"'{key}' debe ser una cadena de texto (recibido {type(value).__name__})"
    elif key in LOGGING_LEVEL_KEYS and value.upper() not in valid_levels:
        error = f"'{key}' no es un nivel de logging válido: {value!r}"
    else:
        error = None
    return error


def logging_section_error(section: dict[Any, Any]) -> str | None:
    """Motivo por el que la sección ``logging`` no es válida, o None si lo es.

    Solo admite las claves de ``LOGGING_KEYS`` con valores de texto (o nulos); los
    niveles deben ser nombres de nivel de ``logging`` (``DEBUG``, ``INFO``...).
    """
    valid_levels = logging.getLevelNamesMapping()
    errors = (_logging_entry_error(key, value, valid_levels) for key, value in section.items())
    return next((error for error in errors if error is not None), None)


def thresholds_section_error(section: dict[Any, Any]) -> str | None:
    """Motivo por el que la sección ``thresholds`` no es válida, o None si lo es.

    Cada métrica debe tener un diccionario ``{low, medium, high}`` numérico y
    ordenado; un valor nulo equivale a no definir la métrica.
    """
    for metric_name, levels in section.items():
        if levels is None:
            continue
        error = threshold_levels_error(levels)
        if error is not None:
            return f"métrica {metric_name!r}: {error}"
    return None


def validate_config(config: dict[str, Any], source: str | Path) -> None:
    """Valida los tipos y la estructura de un archivo de configuración.

    Los valores nulos se consideran "no definidos" y se aceptan. Los booleanos son
    estrictos (la cadena ``"false"`` se rechaza en lugar de tomarse como verdadera).

    Raises:
        ConfigError: Con un mensaje ``Configuración inválida en <source>: ...``.
    """
    for key, expected, is_valid in CONFIG_TYPE_RULES:
        value = config.get(key)
        if value is not None and not is_valid(value):
            raise ConfigError(
                f"Configuración inválida en {source}: '{key}' debe ser {expected} "
                f"(recibido {type(value).__name__}: {value!r})"
            )
    sections = (
        ("logging", logging_section_error),
        ("thresholds", thresholds_section_error),
    )
    for name, section_error in sections:
        section = config.get(name)
        error = section_error(section) if section is not None else None
        if error is not None:
            raise ConfigError(f"Configuración inválida en {source}: sección '{name}': {error}")


def _known_metric_names() -> set[str]:
    """Nombres de métricas válidos para ``thresholds`` (registradas + opt-in)."""
    known = {"maintainability_index"}
    try:
        from pypex.metrics.registry import get_registry

        known.update(get_registry().get_available_metrics())
    except Exception:
        pass
    return known


def unknown_config_keys(config: dict[str, Any], source: str | Path) -> list[str]:
    """Claves desconocidas en ``config`` (y métricas desconocidas en ``thresholds``); avisa.

    No es un error (puede haber claves de otras herramientas o versiones), pero una
    errata como ``threshold_profile`` o ``cyclomatic_complexty`` se ignoraría en
    silencio: el aviso sugiere la clave o métrica válida más parecida.
    """
    unknown = sorted(str(key) for key in config if key not in KNOWN_CONFIG_KEYS)
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(KNOWN_CONFIG_KEYS), n=1)
        hint = f" ¿Quisiste decir '{close[0]}'?" if close else ""
        _logger.warning(
            f"Clave de configuración desconocida en {source}: '{key}'; se ignora.{hint}"
        )
    thresholds = config.get("thresholds")
    if isinstance(thresholds, dict):
        known_metrics = _known_metric_names()
        for metric_name in sorted(str(name) for name in thresholds if name not in known_metrics):
            close = difflib.get_close_matches(metric_name, sorted(known_metrics), n=1)
            hint = f" ¿Quisiste decir '{close[0]}'?" if close else ""
            _logger.warning(
                f"Métrica desconocida en 'thresholds' de {source}: '{metric_name}'; "
                f"se ignora.{hint}"
            )
            unknown.append(f"thresholds.{metric_name}")
    return unknown


def resolve_config_paths(config: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    """Copia de ``config`` con las rutas relativas resueltas desde el archivo.

    ``cache_dir``, ``output_path``/``output`` y ``log_file`` se interpretan igual:
    ``~`` se expande y una ruta relativa se toma desde el directorio del archivo de
    configuración (no desde el directorio de trabajo), de modo que un mismo archivo
    produce las mismas rutas se ejecute desde donde se ejecute.
    """
    resolved = dict(config)
    base = Path(config_path).parent
    for key in PATH_CONFIG_KEYS:
        value = resolved.get(key)
        if isinstance(value, str) and value.strip():
            path = Path(value).expanduser()
            resolved[key] = str(path if path.is_absolute() else base / path)
    return resolved


def load_config_data(path: str | Path) -> dict[str, Any]:
    """Lee, valida y normaliza un archivo de configuración.

    Es la carga común de la CLI y ``ConfigService.load_from_file``: parseo
    (``read_config_file``), validación (``validate_config``), aviso de claves
    desconocidas y resolución de rutas relativas (``resolve_config_paths``).

    Raises:
        FileNotFoundError, ConfigError, ValueError, yaml.YAMLError, OSError: Como
            ``read_config_file`` y ``validate_config``.
    """
    data = read_config_file(path)
    validate_config(data, path)
    unknown_config_keys(data, path)
    return resolve_config_paths(data, path)


def _sync_threshold_profile(profile: Any) -> None:
    """Activa ``profile`` en ``ThresholdConfig`` si es un perfil válido.

    ``ThresholdConfig.active_profile`` es la única fuente de verdad del perfil (la
    usan ``ResultsProcessor`` y los umbrales); así, fijar ``thresholds_profile`` en la
    configuración también lo activa.
    """
    try:
        from pypex.metrics.thresholds import THRESHOLD_PROFILES, get_threshold_config
    except ImportError:  # pragma: no cover - solo si el paquete de métricas no existe
        return
    if not (isinstance(profile, str) and profile in THRESHOLD_PROFILES):
        return
    # Sincronización de mejor esfuerzo: si el servicio de umbrales no está disponible
    # (o se ha sustituido, p. ej. en pruebas) la configuración sigue funcionando
    try:
        threshold_config = get_threshold_config()
        if threshold_config.active_profile != profile:
            threshold_config.set_active_profile(profile)
    except Exception as e:
        _logger.debug(f"No se pudo sincronizar el perfil de umbrales '{profile}': {e}")


def _detached(value: Any) -> Any:
    """Copia profunda de ``value`` si es un contenedor mutable; si no, el propio valor."""
    return copy.deepcopy(value) if isinstance(value, dict | list | set) else value


# Singleton para el servicio de configuración
class ConfigService:
    """Servicio de configuración centralizado con patrón Singleton."""

    _instance = None

    def __new__(cls):
        """Implementación del patrón Singleton."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Inicializa el servicio de configuración si no está inicializado."""
        if getattr(self, "_initialized", False):
            return

        self._set_defaults()
        self._initialized = True

    def _set_defaults(self) -> None:
        """Restablece la configuración a sus valores predeterminados."""
        # Configuración por defecto
        self._config: dict[str, Any] = {
            # Configuración general
            "verbose": False,
            "log_file": None,
            "output_format": "console",
            "thresholds_profile": "normal",
            # Configuración de análisis
            "max_file_size": 1024 * 1024,  # 1MB exactamente
            "ignore_patterns": list(DEFAULT_IGNORE_PATTERNS),
            # Configuración de logging (la consola solo muestra avisos por defecto)
            "logging": {
                "console_level": "WARNING",
                "file_level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "date_format": "%Y-%m-%d %H:%M:%S",
            },
            # Umbrales de métricas - Se obtienen dinámicamente de cada métrica
            # Los usuarios pueden personalizar estos valores via configuración
            "thresholds": {},
        }

    def load_from_file(self, file_path: str | Path) -> None:
        """Carga la configuración desde un archivo JSON, YAML o TOML.

        Usa la misma carga que la CLI (``load_config_data``): valida tipos, booleanos
        estrictos y umbrales, avisa de claves desconocidas y resuelve las rutas
        relativas (``cache_dir``, ``output_path``, ``log_file``) desde el directorio
        del archivo. Los valores nulos se ignoran.

        Args:
            file_path: Ruta al archivo de configuración (.json, .yaml, .yml o un
                ``.toml`` como ``pyproject.toml``, del que se lee ``[tool.pypex]``).

        Raises:
            FileNotFoundError: Si el archivo no existe.
            json.JSONDecodeError: Si el archivo .json no es un JSON válido.
            tomllib.TOMLDecodeError: Si el archivo .toml no es un TOML válido.
            ConfigError: Si el contenido no es un diccionario o no es válido.
            ValueError: Si un ``.toml`` no tiene la tabla ``[tool.pypex]``.
        """
        config_data = load_config_data(file_path)
        self._update_config(_without_nulls(config_data))

    def update_from_dict(self, config_dict: dict[str, Any]) -> None:
        """Actualiza la configuración desde un diccionario.

        Args:
            config_dict: Diccionario con valores de configuración.
        """
        self._update_config(config_dict)

    def _update_config(self, new_config: dict[str, Any]) -> None:
        """Actualización recursiva de la configuración.

        Args:
            new_config: Nuevos valores de configuración.
        """
        self._update_config_dict(self._config, new_config)
        if "thresholds_profile" in new_config:
            _sync_threshold_profile(new_config["thresholds_profile"])

    def _update_config_dict(self, target: dict[str, Any], source: dict[str, Any]) -> None:
        """Actualiza un diccionario de configuración de forma recursiva.

        Los valores mutables (listas, diccionarios...) se copian para que modificar
        después el diccionario de origen no altere la configuración.

        Args:
            target: Diccionario destino.
            source: Diccionario origen.
        """
        for key, value in source.items():
            if isinstance(value, dict) and key in target and isinstance(target[key], dict):
                self._update_config_dict(target[key], value)
            else:
                target[key] = copy.deepcopy(value)

    def get(self, key: str, default: Any = None) -> Any:
        """Obtiene un valor de configuración.

        Args:
            key: Clave de configuración (puede usar notación con puntos).
            default: Valor por defecto si la clave no existe.

        Returns:
            Any: Valor de configuración o default si no existe. Los contenedores
                mutables (listas, diccionarios, conjuntos) se devuelven como copia: para
                cambiar la configuración hay que usar ``set()``.
        """
        # Soporte para notación con puntos (ej: "thresholds.cyclomatic_complexity.high")
        value: Any = self._config
        for part in key.split(".") if "." in key else (key,):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return _detached(value)

    def set(self, key: str, value: Any) -> None:
        """Establece un valor de configuración.

        Args:
            key: Clave de configuración (puede usar notación con puntos).
            value: Valor a establecer (los contenedores mutables se guardan como copia).
        """
        # Soporte para notación con puntos
        if "." in key:
            parts = key.split(".")
            config: dict[str, Any] = self._config

            # Navegar hasta el último nivel
            for part in parts[:-1]:
                if part not in config or not isinstance(config[part], dict):
                    config[part] = {}
                config = config[part]

            # Establecer el valor en el último nivel
            config[parts[-1]] = _detached(value)
        else:
            self._config[key] = _detached(value)
        if key == "thresholds_profile":
            _sync_threshold_profile(value)

    def get_all(self) -> dict[str, Any]:
        """Obtiene toda la configuración.

        Returns:
            Dict[str, Any]: Diccionario con toda la configuración.
        """
        return copy.deepcopy(self._config)

    def reset_for_testing(self) -> None:
        """Reinicia la configuración a sus valores predeterminados.

        Este método solo debe utilizarse durante las pruebas para
        asegurarse de que cada test tenga un estado limpio.
        """
        self.reset()

    def reset(self) -> None:
        """Vuelve a los valores predeterminados (y al perfil de umbrales ``normal``).

        La CLI lo usa al empezar cada invocación para que dos ejecuciones en el mismo
        proceso no compartan configuración.
        """
        self._set_defaults()
        _sync_threshold_profile("normal")


def _without_nulls(config: dict[str, Any]) -> dict[str, Any]:
    """Copia de ``config`` sin valores nulos, también en los diccionarios anidados."""
    return {
        key: _without_nulls(value) if isinstance(value, dict) else value
        for key, value in config.items()
        if value is not None
    }


# Función para obtener la instancia del servicio
def get_config() -> ConfigService:
    """Obtiene la instancia del servicio de configuración.

    Returns:
        ConfigService: Instancia del servicio de configuración.
    """
    return ConfigService()
