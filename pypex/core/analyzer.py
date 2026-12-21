"""Analizador principal para el cálculo de métricas de complejidad en código Python.

Este módulo contiene la implementación principal del analizador PyPex, que coordina
todo el proceso de análisis de código Python. Maneja tanto archivos individuales
como proyectos completos, integrando parseo AST con cálculo de métricas.

Los pasos concretos viven en módulos internos: ``_file_analysis`` (lectura, parseo y
resultado de un archivo) y ``_project_analysis`` (resultado, progreso y métricas de un
proyecto). ``Analyzer`` los orquesta.

Con ``max_workers > 1`` los archivos de un proyecto se analizan en paralelo en
procesos independientes (``ProcessPoolExecutor``). Cada proceso recibe el perfil de
umbrales activo, la configuración (con los umbrales personalizados) y las métricas
registradas en este proceso (también las opcionales o propias), y devuelve el
``FileAnalysisResult`` (serializable) de su archivo; los resultados se registran en el
orden de los archivos y las métricas de proyecto se calculan en el proceso principal,
así que el resultado es idéntico al del análisis secuencial con cualquier perfil. Los
procesos no abren el ``--log-file`` (solo el proceso principal escribe en él).

Con ``cache_dir`` los resultados de los archivos de un proyecto se guardan en una caché
en disco (``_cache.AnalysisCache``) por hash de su contenido y del de los archivos que
importan. En el siguiente análisis solo se vuelven a analizar los archivos que cambiaron
(o que dependen de uno que cambió); las métricas de proyecto se reutilizan si no cambió
ninguno (y solo se guardan si todos los archivos se analizaron sin errores y todas sus
entidades de módulo se pudieron construir). El resultado es idéntico al de un análisis
sin caché.

Classes:
    Analyzer: Coordinador principal del proceso de análisis

Note:
    Utiliza estrategia de fallback: Astroid para análisis avanzado, AST estándar
    como alternativa si Astroid falla.
"""

from __future__ import annotations

import atexit
import dataclasses
import gc
import importlib
import multiprocessing
import pickle
import sys
import sysconfig
import time
import warnings
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

import astroid

from pypex.core import _file_analysis, _project_analysis
from pypex.core._cache import AnalysisCache, ProjectCacheSession, analysis_fingerprint
from pypex.core.interfaces import (
    FileAnalysisResult,
    IAnalyzer,
    IASTParser,
    IFileProcessor,
    InvalidProjectError,
    ProjectAnalysisResult,
)
from pypex.core.project import Project
from pypex.core.results import ErrorSeverity
from pypex.metrics.thresholds import THRESHOLD_PROFILES, get_threshold_config
from pypex.parser.code_entities import Module as ModuleEntity
from pypex.services.config_service import get_config
from pypex.services.logging_service import configure_logging, get_logger

if TYPE_CHECKING:
    from pypex.metrics.base import IMetric
    from pypex.metrics.engine import MetricsEngine

logger = get_logger(__name__)


# Entidad de módulo de un archivo del proyecto, o su ruta si su resultado vino de la
# caché (la entidad se construye después, solo si hace falta)
_ModuleSlot = ModuleEntity | Path

# Centinela para distinguir "sin entrada en caché" de "Astroid falló" (None)
_MISSING = object()

# Directorios de la biblioteca estándar y de los paquetes instalados: sus módulos se
# conservan en la caché de Astroid entre análisis porque no cambian.
_LIBRARY_DIRS = tuple(
    {sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")}
)


def _elapsed_ms(start_time: float) -> float:
    """Milisegundos transcurridos desde ``start_time`` (``time.perf_counter()``)."""
    return (time.perf_counter() - start_time) * 1000


def _profile_scope(config: dict[str, Any] | None) -> AbstractContextManager[None]:
    """Ámbito con el ``thresholds_profile`` de ``config`` (si es válido) como perfil.

    Honra el perfil de la configuración pasada a ``analyze_file``/``analyze_project``
    sin cambiar el perfil activo global (``ThresholdConfig.profile_scope``).
    """
    profile = (config or {}).get("thresholds_profile")
    if isinstance(profile, str) and profile in THRESHOLD_PROFILES:
        return get_threshold_config().profile_scope(profile)
    return nullcontext()


def _new_metrics_engine(metrics: list[IMetric] | None) -> MetricsEngine:
    """Crea el motor de métricas (importado en tiempo de ejecución por imports circulares)."""
    from pypex.metrics.engine import MetricsEngine

    return MetricsEngine(specific_metrics=metrics)


class AnalyzerOptions(TypedDict, total=False):
    """Opciones de ``Analyzer``, que se pasan por nombre.

    Attributes:
        max_workers: Procesos con los que se analizan los archivos de un proyecto. Con 1
            (por defecto) el análisis es secuencial; con más, los archivos se analizan
            en paralelo con el mismo resultado.
        cache_dir: Directorio de la caché en disco de los resultados de los archivos de
            un proyecto. Con None (por defecto) no se usa caché.
    """

    max_workers: int
    cache_dir: Path | str | None


def _max_workers(options: AnalyzerOptions) -> int:
    """Número de procesos de ``options`` (1 por defecto), validando las opciones.

    Raises:
        TypeError: Si hay una opción desconocida.
        ValueError: Si ``max_workers`` es menor que 1.
    """
    unknown = sorted(set(options) - AnalyzerOptions.__optional_keys__)
    if unknown:
        raise TypeError(f"Opciones de Analyzer desconocidas: {', '.join(unknown)}")
    max_workers = options.get("max_workers", 1)
    if max_workers < 1:
        raise ValueError(f"max_workers debe ser >= 1 (recibido: {max_workers})")
    return max_workers


def _new_cache(options: AnalyzerOptions) -> AnalysisCache | None:
    """Caché en disco del directorio ``cache_dir`` de ``options``, o None si no se pide."""
    cache_dir = options.get("cache_dir")
    return AnalysisCache(cache_dir) if cache_dir is not None else None


class Analyzer(IAnalyzer):
    """Analizador principal para código Python con cálculo de métricas de complejidad.

    Esta clase coordina todo el proceso de análisis de código Python, desde la carga
    de archivos hasta el cálculo de métricas. Implementa la interfaz IAnalyzer y
    proporciona funcionalidades robustas para análisis tanto de archivos individuales
    como de proyectos completos.

    El analizador utiliza una estrategia de fallback que intenta primero usar Astroid
    para análisis avanzado y, si falla, utiliza el módulo AST estándar de Python.

    Attributes:
        config: Configuración del analizador obtenida del ConfigService
        file_processor: Procesador de archivos utilizado
        parser: Parser AST utilizado
        project_class: Clase utilizada para crear proyectos
        reporters: Lista de reporteros configurados
        metrics: Lista de métricas a calcular
        metrics_engine: Motor de métricas inicializado

    Example:
        >>> from pypex.core import Analyzer, FileProcessor
        >>> from pypex.parser.ast_parser import ASTParser
        >>>
        >>> analyzer = Analyzer(
        ...     file_processor=FileProcessor(),
        ...     parser=ASTParser()
        ... )
        >>> result = analyzer.analyze_file("mi_archivo.py")
        >>> print(f"Métricas calculadas: {len(result.entities)}")
    """

    def __init__(
        self,
        parser: IASTParser,
        file_processor: IFileProcessor,
        specific_metrics: list[IMetric] | None = None,
        **options: Unpack[AnalyzerOptions],
    ):
        """Inicializa el analizador con sus dependencias.

        Args:
            parser: Parser de código a utilizar
            file_processor: Procesador de archivos a utilizar
            specific_metrics: Lista opcional de métricas específicas a usar
            **options: ``max_workers`` (procesos de análisis, 1 por defecto) y
                ``cache_dir`` (directorio de la caché en disco, sin caché por defecto);
                ver ``AnalyzerOptions``.

        Raises:
            TypeError: Si se pasa una opción desconocida.
            ValueError: Si ``max_workers`` es menor que 1.

        Note:
            Si no se especifican métricas, se utilizarán todas las disponibles.
        """
        logger.debug("Inicializando analizador de código")
        self.max_workers = _max_workers(options)
        self.parser = parser
        self.file_processor = file_processor
        self.config = get_config()  # Configuración centralizada
        self.reporters: list[Any] = []

        # Configurar clase de proyecto desde configuración o usar por defecto
        self.project_class = Project
        # Métricas específicas (None: todas las registradas); set_metrics las reemplaza
        self.metrics: list[IMetric] | None = specific_metrics
        self._specific_metrics = specific_metrics
        self.metrics_engine = _new_metrics_engine(specific_metrics)

        # Caché de entidades de módulo activa solo durante analyze_project
        # para evitar parsear dos veces cada archivo.
        self._module_cache: dict[Path, ModuleEntity | None] | None = None
        # Raíz del proyecto en análisis (None fuera de analyze_project): da nombre a
        # los módulos fuera de un paquete clásico (PEP 420) para resolver sus imports.
        self._project_root: Path | None = None
        # Caché en disco (opcional) y su sesión, activa solo durante analyze_project
        self.cache = _new_cache(options)
        self._cache_session: ProjectCacheSession | None = None
        # False si alguna entidad de módulo no se pudo construir durante el análisis
        # del proyecto: sus métricas de proyecto no se guardan en la caché
        self._module_entities_complete = True
        logger.debug("Analizador inicializado correctamente")

    def set_reporters(self, reporters: list[Any]) -> None:
        """Configura los generadores de informes a utilizar.

        Args:
            reporters: Lista de reporteros a utilizar
        """
        self.reporters = reporters

    def set_metrics(self, metrics: list[IMetric]) -> None:
        """Configura las métricas a calcular durante el análisis.

        Args:
            metrics: Lista de métricas a utilizar
        """
        self.metrics = metrics
        self._specific_metrics = metrics
        self.metrics_engine = _new_metrics_engine(metrics)
        logger.debug(f"Motor de métricas configurado con {len(metrics)} métricas específicas")

    def _ensure_metrics_engine(self) -> MetricsEngine:
        """Asegura que el motor de métricas esté inicializado y lo devuelve."""
        if self.metrics_engine is None:
            logger.debug("Motor de métricas no inicializado, creando instancia por defecto.")
            self.metrics_engine = _new_metrics_engine(self.metrics)
        return self.metrics_engine

    def _effective_config(self, config: dict[str, Any] | None) -> dict[str, Any]:
        """Configuración del análisis: la indicada (aunque esté vacía) o, si es None, la global."""
        return config if config is not None else self.config.get_all()

    # --- Archivos --------------------------------------------------------------------

    def analyze_file(
        self,
        file_path: str | Path,
        config: dict[str, Any] | None = None,
    ) -> FileAnalysisResult:
        """Analiza un archivo Python y calcula sus métricas.

        Args:
            file_path: Ruta al archivo a analizar.
            config: Configuración opcional para el análisis. Su ``thresholds_profile``
                (si lo tiene) es el perfil con el que se calculan las métricas que
                dependen de los umbrales, sin cambiar el perfil activo global.

        Returns:
            FileAnalysisResult: Resultados del análisis. Si el archivo no existe o no es
            Python, el resultado contiene un error crítico (y el archivo no se lee).
        """
        start_time = time.perf_counter()
        path = Path(file_path)

        validation_error = _file_analysis.file_validation_error(path)
        if validation_error is None:
            result, source = _file_analysis.new_file_result(self.parser, path, self._project_root)
            with _profile_scope(config):
                self._analyze_valid_file(path, source, result)
        else:
            result = _file_analysis.failed_file_result(path, validation_error, "file_analyzer")

        result.analysis_time_ms = _elapsed_ms(start_time)
        return result

    def _analyze_valid_file(
        self, path: Path, source: str | None, result: FileAnalysisResult
    ) -> None:
        """Analiza un archivo Python existente; un fallo inesperado es un error crítico."""
        logger.debug(f"Analizando archivo: {path}")
        try:
            module_entity = self._analyze_module(path, source, result)
            if self._module_cache is not None:
                self._module_cache[path.resolve()] = module_entity
        except Exception as e_critical:
            logger.error(f"Error crítico al analizar {path}: {e_critical}")
            _file_analysis.add_file_error(
                result, f"Critical error: {e_critical}", ErrorSeverity.CRITICAL, "file_analyzer"
            )

    def _analyze_module(
        self, path: Path, source: str | None, result: FileAnalysisResult
    ) -> ModuleEntity | None:
        """Calcula las métricas del módulo con Astroid o, si falla, con AST estándar.

        Un fallo al parsear con Astroid se registra con el componente
        ``astroid_parser``; uno del motor de métricas sobre el árbol ya construido, con
        ``metrics_engine``. En ambos casos se extraen métricas básicas con AST estándar.

        Returns:
            La entidad de módulo construida por Astroid (aunque fallen sus métricas), o
            None si Astroid no pudo construirla.
        """
        try:
            logger.debug(f"Intentando análisis con astroid para {path}")
            _scrub_foreign_astroid_attrs()
            module_entity = _file_analysis.build_module_entity(
                self.parser, path, source, self._project_root
            )
        except Exception as e_astroid:
            _file_analysis.apply_ast_fallback(self.parser, source, result, e_astroid)
            return None
        if module_entity:
            try:
                _file_analysis.apply_module_metrics(
                    self._ensure_metrics_engine(), module_entity, result
                )
            except Exception as e_metrics:
                _file_analysis.apply_ast_fallback(
                    self.parser, source, result, e_metrics, component="metrics_engine"
                )
                return module_entity
        logger.debug(f"Análisis con astroid completado para {path}")
        return module_entity

    # --- Proyectos -------------------------------------------------------------------

    def analyze_project(
        self,
        path: str | Path,
        config: dict[str, Any] | None = None,
    ) -> ProjectAnalysisResult:
        """Analiza un proyecto completo en la ruta especificada.

        Args:
            path: Ruta al directorio del proyecto
            config: Configuración opcional para el análisis (None: la global). Su
                ``thresholds_profile`` se usa en todos los archivos (también en los
                procesos de análisis), sin cambiar el perfil activo global.

        Returns:
            ProjectAnalysisResult: Resultados completos del análisis. Si la ruta no es un
            directorio o no contiene archivos Python válidos, el resultado contiene un
            error crítico.
        """
        start_time = time.perf_counter()
        path_obj = Path(path)
        result = _project_analysis.directory_result(path_obj)

        if path_obj.exists() and path_obj.is_dir():
            project_config = self._effective_config(config)
            with _profile_scope(project_config):
                self._analyze_project_directory(path_obj, project_config, result)
        else:
            _project_analysis.add_critical_error(
                result,
                f"El directorio del proyecto {path_obj} no existe o no es un directorio.",
                "project_analyzer",
            )

        result.analysis_time_ms = _elapsed_ms(start_time)
        return result

    def _analyze_project_directory(
        self, path_obj: Path, project_config: dict[str, Any], result: ProjectAnalysisResult
    ) -> None:
        """Analiza los archivos del proyecto en ``path_obj`` y sus métricas de proyecto."""
        logger.info(f"Analizando proyecto en: {path_obj}")
        project_manager = self._create_project_manager(path_obj, result)
        if project_manager is None:
            return
        _forget_project_modules(result.root_path)
        python_files = project_manager.python_files
        with _silence_astroid_warnings(), _project_on_sys_path(result.root_path):
            self._cache_session = _open_cache_session(self, python_files, result)
            try:
                module_entities = self._analyze_project_files(python_files, project_config, result)
                self._calculate_project_metrics(result, module_entities)
            finally:
                self._cache_session = None

    def _calculate_project_metrics(
        self, result: ProjectAnalysisResult, module_entities: list[ModuleEntity]
    ) -> None:
        """Calcula las métricas de proyecto o las toma de la caché."""
        session = self._cache_session
        if session is not None and session.restore_project_metrics(result):
            return
        if module_entities:
            _forget_project_modules(result.root_path)
            for mod in module_entities:
                node = getattr(mod, "astroid_node", None)
                mod_name = getattr(mod, "name", None)
                if (
                    isinstance(node, astroid.nodes.Module)
                    and isinstance(mod_name, str)
                    and mod_name
                ):
                    astroid.MANAGER.astroid_cache[mod_name] = node
            _project_analysis.calculate_project_metrics(
                self._ensure_metrics_engine(), result, module_entities
            )
        if session is not None:
            session.store_project_metrics(result, complete=self._module_entities_complete)

    def _create_project_manager(
        self, path_obj: Path, result: ProjectAnalysisResult
    ) -> Project | None:
        """Crea el gestor del proyecto; None (con el error registrado) si no es válido."""
        try:
            project_manager = self.project_class(
                path=path_obj,
                file_processor=self.file_processor,
                ast_parser=self.parser,
            )
            if project_manager.python_files:
                return project_manager
            message = f"El directorio {path_obj} no contiene archivos Python válidos."
        except InvalidProjectError as ipe:
            message = str(ipe)
        except Exception as e_proj_init:
            message = f"Error al inicializar el gestor de proyecto: {e_proj_init}"
        _project_analysis.add_critical_error(result, message, "project_manager")
        return None

    def _analyze_project_files(
        self,
        python_files: list[Path],
        project_config: dict[str, Any],
        result: ProjectAnalysisResult,
    ) -> list[ModuleEntity]:
        """Analiza cada archivo del proyecto y devuelve las entidades de módulo obtenidas.

        Con ``max_workers > 1`` y varios archivos, el análisis se reparte entre procesos.
        """
        result.total_files = len(python_files)
        to_analyze = self._files_to_analyze(python_files)
        setup = self._parallel_setup(to_analyze, project_config, result.root_path)

        self._module_cache = {}
        self._module_entities_complete = True
        self._project_root = result.root_path
        try:
            if setup is None:
                modules = self._analyze_files_sequentially(python_files, project_config, result)
            else:
                modules = self._analyze_files_in_parallel(
                    python_files, project_config, result, setup
                )
            module_entities = self._resolve_cached_modules(modules)
        finally:
            self._module_cache = None
            self._project_root = None
        return module_entities

    # --- Caché de resultados -----------------------------------------------------------

    def _files_to_analyze(self, python_files: list[Path]) -> list[Path]:
        """Archivos sin resultado en caché (todos si no hay caché)."""
        session = self._cache_session
        return python_files if session is None else session.misses(python_files)

    def _record_cached_result(
        self, file_path: Path, result: ProjectAnalysisResult, modules: list[_ModuleSlot]
    ) -> bool:
        """Registra el resultado en caché de ``file_path``; False si no lo hay.

        Su entidad de módulo queda pendiente (la ruta en ``modules``): solo se construye
        si las métricas de proyecto no están también en caché.
        """
        session = self._cache_session
        cached = session.cached(file_path) if session is not None else None
        if cached is None:
            return False
        _project_analysis.record_file_result(result, file_path, cached)
        if cached.was_successful:
            modules.append(file_path)
        return True

    def _store_in_cache(self, file_path: Path, file_result: FileAnalysisResult) -> None:
        """Guarda en la caché (si la hay) el resultado recién calculado de ``file_path``."""
        if self._cache_session is not None:
            self._cache_session.store(file_path, file_result)

    def _resolve_cached_modules(self, modules: list[_ModuleSlot]) -> list[ModuleEntity]:
        """Entidades de módulo en orden, construyendo las de los archivos en caché.

        Si las métricas de proyecto están en caché no se construyen (no hacen falta).
        """
        session = self._cache_session
        skip_cached = session is not None and session.has_project_metrics()
        module_entities: list[ModuleEntity] = []
        for module in modules:
            if isinstance(module, ModuleEntity):
                module_entities.append(module)
            elif not skip_cached:
                rebuilt = _file_analysis.rebuild_module_entity(
                    self.parser, module, self._project_root
                )
                if rebuilt:
                    module_entities.append(rebuilt)
                else:
                    self._module_entities_complete = False
        return module_entities

    # --- Análisis secuencial -----------------------------------------------------------

    def _analyze_files_sequentially(
        self,
        python_files: list[Path],
        project_config: dict[str, Any],
        result: ProjectAnalysisResult,
    ) -> list[_ModuleSlot]:
        """Analiza los archivos uno a uno en este proceso."""
        module_entities: list[_ModuleSlot] = []
        _project_analysis.analyze_with_progress(
            python_files,
            _shows_progress_bar(project_config),
            lambda file_path: self._analyze_project_file(
                file_path, project_config, result, module_entities
            ),
        )
        return module_entities

    # --- Análisis en paralelo ----------------------------------------------------------

    def _parallel_setup(
        self, python_files: list[Path], project_config: dict[str, Any], project_root: Path
    ) -> _WorkerSetup | None:
        """Preparación de los procesos, o None si el análisis debe ser secuencial.

        ``python_files`` son los archivos a analizar (los que no están en caché). Es
        secuencial con ``max_workers=1``, con un solo archivo o si las dependencias
        del analizador (parser, métricas, configuración) no se pueden serializar.
        """
        workers = min(self.max_workers, len(python_files))
        if workers < 2:
            return None
        setup = _WorkerSetup(
            workers=workers,
            parser=self.parser,
            file_processor=self.file_processor,
            specific_metrics=self._specific_metrics,
            config=self.config.get_all(),
            project_root=project_root,
            threshold_profile=get_threshold_config().active_profile,
            registry_metrics=_registered_metric_instances(),
        )
        try:
            pickle.dumps((setup, project_config))
        except Exception as e:
            logger.warning(f"Análisis paralelo no disponible ({e}); se analiza secuencialmente")
            return None
        return setup

    def _analyze_files_in_parallel(
        self,
        python_files: list[Path],
        project_config: dict[str, Any],
        result: ProjectAnalysisResult,
        setup: _WorkerSetup,
    ) -> list[_ModuleSlot]:
        """Analiza los archivos en procesos y registra los resultados en su orden.

        Los procesos devuelven la entidad de módulo sin sus nodos de Astroid (que no se
        pueden enviar entre procesos); aquí se vuelven a asignar, en orden, para las
        métricas de proyecto, que se calculan en este proceso. Los archivos en caché no
        se envían a los procesos.
        """
        module_entities: list[_ModuleSlot] = []
        with _new_worker_pool(setup) as executor:
            futures = _submit_files(executor, self._files_to_analyze(python_files), project_config)
            _project_analysis.analyze_with_progress(
                python_files,
                _shows_progress_bar(project_config),
                lambda file_path: self._record_worker_result(
                    file_path, futures, result, module_entities
                ),
            )
        return module_entities

    def _record_worker_result(
        self,
        file_path: Path,
        futures: Iterator[Future[_WorkerOutput]],
        result: ProjectAnalysisResult,
        module_entities: list[_ModuleSlot],
    ) -> None:
        """Registra el resultado de un proceso y recopila la entidad de su módulo.

        Si ``file_path`` está en caché se registra ese resultado y no consume futuro.
        """
        if self._record_cached_result(file_path, result, module_entities):
            return
        file_result, payload = _worker_output(file_path, next(futures))
        self._store_in_cache(file_path, file_result)
        _project_analysis.record_file_result(result, file_path, file_result)
        if not file_result.was_successful:
            return
        detached = _file_analysis.unpack_module_entity(payload)
        if detached is not None:
            self._attach_module_entity(file_path, file_result, detached, module_entities)
        elif payload is not None:
            # La entidad llegó pero no se pudo leer: se reconstruye en este proceso
            self._collect_module_entity(file_path, file_result, module_entities)

    def _attach_module_entity(
        self,
        file_path: Path,
        file_result: FileAnalysisResult,
        detached: _file_analysis.DetachedModule,
        module_entities: list[_ModuleSlot],
    ) -> None:
        """Añade la entidad que envió un proceso con sus nodos de Astroid ya asignados.

        Si no se pueden asignar (p. ej. el archivo cambió entre medias) se reconstruye.
        """
        module_entity = _file_analysis.attach_module_entity(
            self.parser, file_path, detached, self._project_root
        )
        if module_entity is None:
            self._collect_module_entity(file_path, file_result, module_entities)
        else:
            module_entities.append(module_entity)

    def _analyze_project_file(
        self,
        file_path: Path,
        project_config: dict[str, Any],
        result: ProjectAnalysisResult,
        module_entities: list[_ModuleSlot],
    ) -> None:
        """Analiza un archivo del proyecto y acumula su resultado en ``result``.

        Si el archivo está en caché se reutiliza su resultado sin analizarlo.
        """
        if self._record_cached_result(file_path, result, module_entities):
            return
        file_result = self.analyze_file(file_path, project_config)
        self._store_in_cache(file_path, file_result)
        _project_analysis.record_file_result(result, file_path, file_result)
        if file_result.was_successful:
            self._take_module_entity(file_path, file_result, module_entities)

    def _take_module_entity(
        self,
        file_path: Path,
        file_result: FileAnalysisResult,
        module_entities: list[_ModuleSlot],
    ) -> None:
        """Añade la entidad de módulo ya parseada en ``analyze_file`` para las métricas de proyecto."""
        cache = self._module_cache if self._module_cache is not None else {}
        cached_module = cache.pop(file_path.resolve(), _MISSING)
        if cached_module is _MISSING:
            # analyze_file sustituido (p. ej. en tests o subclases): reparsear
            self._collect_module_entity(file_path, file_result, module_entities)
        elif cached_module is not None:
            module_entities.append(cast("ModuleEntity", cached_module))

    def _collect_module_entity(
        self,
        file_path: Path,
        file_result: FileAnalysisResult,
        module_entities: list[_ModuleSlot],
    ) -> None:
        """Recopila entidades de módulo para el análisis de proyecto.

        Si no se puede construir, las métricas de proyecto quedan incompletas y no se
        guardan en la caché.
        """
        module_entity = _file_analysis.rebuild_module_entity(
            self.parser, file_path, self._project_root
        )
        if module_entity:
            module_entities.append(module_entity)
        else:
            self._module_entities_complete = False

    # --- Punto de entrada --------------------------------------------------------------

    def analyze(
        self, path: str | Path, config: dict[str, Any] | None = None
    ) -> ProjectAnalysisResult:
        """Analiza la ruta especificada, que puede ser un archivo o directorio.

        Args:
            path: Ruta al archivo o directorio a analizar.
            config: Configuración opcional para el análisis.

        Returns:
            ProjectAnalysisResult: Resultados del análisis. Si la ruta no existe o no es
            un archivo ni un directorio, el resultado contiene un error crítico.
        """
        path_obj = Path(path)
        if not path_obj.exists():
            result = _project_analysis.invalid_path_result(
                path_obj, f"La ruta {path_obj} no existe."
            )
        elif path_obj.is_file():
            result = self._analyze_single_file(path_obj, self._effective_config(config))
        elif path_obj.is_dir():
            result = self.analyze_project(path_obj, self._effective_config(config))
        else:
            result = _project_analysis.invalid_path_result(
                path_obj, f"La ruta {path_obj} no es un archivo o directorio analizable."
            )
        return result

    def _analyze_single_file(self, path_obj: Path, config: dict[str, Any]) -> ProjectAnalysisResult:
        """Analiza un archivo suelto como un proyecto de un solo archivo.

        Igual que ``analyze_project``: la raíz (el directorio del archivo) se resuelve
        sin resolver el propio archivo (un enlace simbólico conserva su nombre lógico,
        como en el recorrido de un directorio), se olvidan los módulos de usuario de la
        caché de Astroid, la raíz y el directorio padre de su paquete (si lo es) se
        añaden a ``sys.path`` y se usa la caché en disco si la hay.
        """
        result = _project_analysis.single_file_result(path_obj)
        exclusion_reason = _file_analysis.single_file_exclusion(self.file_processor, path_obj)
        if exclusion_reason is not None:
            _project_analysis.add_exclusion_warning(result, path_obj, exclusion_reason)
            return result
        root = path_obj.parent.resolve()
        file_path = root / path_obj.name
        result.root_path = root
        _forget_project_modules(root)
        with _profile_scope(config), _silence_astroid_warnings(), _project_on_sys_path(root):
            self._cache_session = _open_cache_session(self, [file_path], result)
            try:
                file_result = self._single_file_result(file_path, config)
            finally:
                self._cache_session = None
        _project_analysis.record_file_result(result, file_path, file_result)
        result.analysis_time_ms = file_result.analysis_time_ms
        return result

    def _single_file_result(self, file_path: Path, config: dict[str, Any]) -> FileAnalysisResult:
        """Resultado del archivo suelto: de la caché si está, o analizándolo (y guardándolo)."""
        session = self._cache_session
        cached = session.cached(file_path) if session is not None else None
        if cached is not None:
            return cached
        file_result = self.analyze_file(file_path, config)
        self._store_in_cache(file_path, file_result)
        return file_result


def _open_cache_session(
    analyzer: Analyzer, python_files: list[Path], result: ProjectAnalysisResult
) -> ProjectCacheSession | None:
    """Sesión de caché del proyecto de ``result``; None sin caché o si no se puede usar.

    La huella del análisis incluye el parser y las métricas del analizador, en orden.
    """
    cache = analyzer.cache
    if cache is None:
        return None
    metrics = analyzer._ensure_metrics_engine()._get_metrics_to_apply()
    try:
        return cache.open_project(
            analysis_fingerprint(analyzer.parser, metrics), result, python_files
        )
    except Exception as e:
        logger.warning(f"Caché de análisis no disponible ({e}); se analiza sin caché")
        return None


_SITE_PACKAGE_DIRS = tuple(
    {sysconfig.get_path(name) for name in ("purelib", "platlib") if sysconfig.get_path(name)}
)


def _import_roots(project_root: Path) -> list[str]:
    """Entradas de ``sys.path`` con las que se importan los módulos del proyecto.

    Si ``project_root`` es un paquete (tiene ``__init__.py``), sus módulos se importan
    desde el directorio padre del paquete de más alto nivel (``from flask.typing ...``);
    nunca se añade el interior del paquete a ``sys.path``, porque submódulos como
    ``flask/typing.py`` o ``flask/logging.py`` sombrearían la biblioteca estándar y
    romperían tanto la inferencia como el arranque de procesos ``spawn``.
    """
    root = project_root.resolve()
    top_package = root
    while (top_package / "__init__.py").is_file() and top_package.parent != top_package:
        top_package = top_package.parent
    return [str(top_package)]


def _sys_path_insert_index() -> int:
    """Posición en ``sys.path`` tras la biblioteca estándar y antes de ``site-packages``.

    Así los paquetes del proyecto tienen prioridad sobre copias instaladas en
    ``site-packages`` (p. ej. analizar ``click`` o ``pypex``), mientras que un archivo
    suelto llamado ``typing.py`` o ``logging.py`` nunca sombrea la biblioteca estándar.
    """
    for index, entry in enumerate(sys.path):
        if any(entry.startswith(site) for site in _SITE_PACKAGE_DIRS) or (
            "site-packages" in entry or "dist-packages" in entry
        ):
            return index
    return len(sys.path)


def _add_import_roots(project_root: Path) -> list[str]:
    """Añade a ``sys.path`` (tras stdlib, antes de ``site-packages``) las raíces que falten.

    Returns:
        Las entradas añadidas (para quitarlas después).
    """
    added = [entry for entry in _import_roots(project_root) if entry not in sys.path]
    if added:
        insert_at = _sys_path_insert_index()
        sys.path[insert_at:insert_at] = added
    return added


@contextmanager
def _silence_astroid_warnings() -> Iterator[None]:
    """Silencia los ``UserWarning`` internos de Astroid (p. ej. transformaciones en AST profundos)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module=r"^astroid\b")
        yield


_ORIGINAL_ASTROID_FILE_FROM_MODULE_NAME: Any = None
_ASTROID_PROJECT_ROOTS: tuple[str, ...] = ()


def _astroid_file_from_module_name_project_first(
    self: Any, modname: str, contextfile: str | None
) -> Any:
    """Resuelve módulos del proyecto antes que la stdlib/site-packages solo para Astroid."""
    roots = _ASTROID_PROJECT_ROOTS
    if roots:
        key = (modname, contextfile)
        if key not in self._mod_file_cache:
            parts = modname.split(".")
            if parts and parts[0] and parts[0] not in sys.builtin_module_names:
                file_info_from_modpath = importlib.import_module(
                    "astroid.modutils"
                ).file_info_from_modpath

                try:
                    spec = file_info_from_modpath(parts, path=roots, context_file=contextfile)
                except ImportError:
                    spec = None
                if spec is not None:
                    self._mod_file_cache[key] = spec
                    return spec
    return _ORIGINAL_ASTROID_FILE_FROM_MODULE_NAME(self, modname, contextfile)


def _install_astroid_project_resolver(import_roots: list[str]) -> tuple[str, ...]:
    """Activa la resolución estática de Astroid priorizando ``import_roots``.

    Solo afecta a ``AstroidManager.file_from_module_name`` (nunca altera el orden
    stdlib-primero de ``sys.path`` en Python, por lo que ``spawn`` y los imports en
    tiempo de ejecución siguen intactos). Devuelve las raíces activas anteriores.
    """
    global _ORIGINAL_ASTROID_FILE_FROM_MODULE_NAME, _ASTROID_PROJECT_ROOTS
    astroid_manager_cls = importlib.import_module("astroid.manager").AstroidManager

    if _ORIGINAL_ASTROID_FILE_FROM_MODULE_NAME is None:
        _ORIGINAL_ASTROID_FILE_FROM_MODULE_NAME = astroid_manager_cls.file_from_module_name
        astroid_manager_cls.file_from_module_name = _astroid_file_from_module_name_project_first
    previous = _ASTROID_PROJECT_ROOTS
    _ASTROID_PROJECT_ROOTS = tuple(import_roots)
    astroid.MANAGER._mod_file_cache.clear()
    _clear_astroid_spec_caches()
    return previous


@contextmanager
def _project_on_sys_path(project_root: Path) -> Iterator[None]:
    """Añade temporalmente las raíces de importación del proyecto a ``sys.path`` y Astroid.

    Ver ``_import_roots``: con un paquete como raíz también se añade su directorio
    padre, para que la inferencia de Astroid resuelva ``from mypkg.x import Y``.
    """
    global _ASTROID_PROJECT_ROOTS
    import_roots = _import_roots(project_root)
    added = _add_import_roots(project_root)
    previous_roots = _install_astroid_project_resolver(import_roots)
    try:
        yield
    finally:
        _ASTROID_PROJECT_ROOTS = previous_roots
        astroid.MANAGER._mod_file_cache.clear()
        for entry in added:
            with suppress(ValueError):
                sys.path.remove(entry)
        _clear_astroid_spec_caches()


def _clear_astroid_spec_caches() -> None:
    """Limpia las cachés de resolución de specs de Astroid tras cambiar ``sys.path``."""
    with suppress(Exception):
        spec = importlib.import_module("astroid.interpreter._import.spec")
        spec._find_spec.cache_clear()
        for finder in spec._SPEC_FINDERS:
            finder.find_module.cache_clear()


def _clear_astroid_inference_caches() -> None:
    """Limpia las cachés de inferencia y búsqueda de atributos de Astroid."""
    with suppress(Exception):
        importlib.import_module("astroid.context")._invalidate_cache()
        importlib.import_module("astroid.inference_tip").clear_inference_tip_cache()
        importlib.import_module("astroid.nodes._base_nodes").LookupMixIn.lookup.cache_clear()
        importlib.import_module(
            "astroid.interpreter.objectmodel"
        ).ObjectModel.attributes.cache_clear()
        importlib.import_module(
            "astroid.nodes.scoped_nodes"
        ).ClassDef._metaclass_lookup_attribute.cache_clear()


def _scrub_scope_mapping(mapping: dict[str, list[Any]], owner: Any) -> bool:
    """Quita entradas inyectadas por módulos de usuario en ``mapping``; True si cambió."""
    mutated = False
    for key, values in list(mapping.items()):
        cleaned = [
            value for value in values if not (hasattr(value, "root") and value.root() is not owner)
        ]
        if len(cleaned) != len(values):
            mutated = True
            if cleaned:
                mapping[key] = cleaned
            else:
                del mapping[key]
    return mutated


def _scrub_module_scopes(mod: Any) -> bool:
    """Limpia monkeypatches de usuario en ``mod`` y sus clases; True si hubo mutación."""
    mutated = False
    scopes = [mod]
    if hasattr(mod, "nodes_of_class"):
        scopes.extend(mod.nodes_of_class(astroid.nodes.ClassDef))
    for scope in scopes:
        for attr in ("locals", "instance_attrs"):
            mapping = getattr(scope, attr, None)
            if isinstance(mapping, dict) and _scrub_scope_mapping(mapping, mod):
                mutated = True
    return mutated


def _scrub_foreign_astroid_attrs() -> None:
    """Elimina de los módulos de biblioteca en caché los monkeypatches de código de usuario.

    Cuando Astroid parsea asignaciones como ``sys.stdout = ...`` o subclases que
    modifican atributos de clases estándar (p. ej. ``_io.TextIOWrapper``), muta
    directamente los nodos en ``astroid_cache``. Evictar los módulos de biblioteca
    mutados y limpiar las cachés de inferencia entre archivos garantiza que el
    análisis sea independiente del orden de parseo (``--jobs 1``, ``--jobs N`` y
    ``--cache-dir`` dan resultados idénticos).
    """
    manager = astroid.MANAGER
    dirty_mods = [
        name
        for name, mod in list(manager.astroid_cache.items())
        if _scrub_module_scopes(mod) and name != "builtins"
    ]
    for name in dirty_mods:
        manager.astroid_cache.pop(name, None)
    _clear_astroid_inference_caches()


def _project_top_level_names(project_root: Path | None) -> set[str]:
    """Nombres de paquetes/módulos de primer nivel del proyecto (para evictar homónimos de site-packages)."""
    if project_root is None:
        return set()
    root = project_root.resolve()
    if (root / "__init__.py").is_file():
        top = root
        while (top.parent / "__init__.py").is_file() and top.parent != top:
            top = top.parent
        return {top.name}
    names: set[str] = set()
    with suppress(OSError):
        for entry in root.iterdir():
            if entry.is_dir() and (entry / "__init__.py").is_file():
                names.add(entry.name)
            elif entry.is_file() and entry.suffix == ".py" and entry.stem != "__init__":
                names.add(entry.stem)
    return names


def _forget_project_modules(project_root: Path | None = None) -> None:
    """Quita de la caché global de Astroid los módulos de código de usuario y sus efectos.

    Astroid guarda por nombre los módulos que carga al inferir y añade en los módulos
    de biblioteca las asignaciones a sus atributos (p. ej. ``sys.stdout = ...``).
    Además, si el proyecto analizado define un paquete homónimo de uno instalado en
    ``site-packages`` (p. ej. analizar ``click`` o ``pypex``), también se evicta su
    copia instalada para que Astroid cargue siempre la del proyecto.
    """
    manager = astroid.MANAGER
    shadowed = _project_top_level_names(project_root)
    for name, module in list(manager.astroid_cache.items()):
        top = name.split(".", 1)[0]
        if not _is_library_module(module) or top in shadowed:
            del manager.astroid_cache[name]
    manager._mod_file_cache.clear()
    _clear_astroid_spec_caches()
    _scrub_foreign_astroid_attrs()


def _is_library_module(module: Any) -> bool:
    """Indica si ``module`` es integrado o está en la biblioteca estándar o instalada."""
    file = getattr(module, "file", None)
    return file is None or str(file).startswith(_LIBRARY_DIRS)


def _shows_progress_bar(project_config: dict[str, Any]) -> bool:
    """Indica si la configuración pide barra de progreso visual."""
    return not project_config.get("no_progress_bar", False)


# --- Procesos de análisis en paralelo --------------------------------------------------


@dataclasses.dataclass
class _WorkerSetup:
    """Lo que necesita cada proceso para analizar archivos igual que este proceso.

    Attributes:
        config: Configuración global (umbrales personalizados incluidos).
        threshold_profile: Perfil activo de ``ThresholdConfig`` en este proceso.
        registry_metrics: Métricas registradas en este proceso, en orden (también las
            opcionales o propias registradas en tiempo de ejecución): el proceso las
            registra igual para que el resultado no dependa del número de procesos.
    """

    workers: int
    parser: IASTParser
    file_processor: IFileProcessor
    specific_metrics: list[IMetric] | None
    config: dict[str, Any]
    project_root: Path
    threshold_profile: str = "normal"
    registry_metrics: list[IMetric] | None = None


# Salida de un proceso: resultado del archivo y su entidad de módulo sin nodos de Astroid,
# ya serializada (``_file_analysis.pack_module_entity``), o None
_WorkerOutput = tuple[FileAnalysisResult, bytes | None]

# Analizador de cada proceso (lo crea ``_init_worker`` al arrancar el proceso)
_worker_analyzer: Analyzer | None = None


def _new_worker_pool(setup: _WorkerSetup) -> ProcessPoolExecutor:
    """Procesos de análisis (``spawn``: no heredan hilos ni estado del proceso actual)."""
    logger.info(f"Analizando archivos con {setup.workers} procesos")
    return ProcessPoolExecutor(
        max_workers=setup.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(setup,),
    )


def _submit_files(
    executor: ProcessPoolExecutor, python_files: list[Path], project_config: dict[str, Any]
) -> Iterator[Future[_WorkerOutput]]:
    """Encola el análisis de todos los archivos; los futuros se recorren en su orden."""
    futures = [
        executor.submit(_analyze_file_in_worker, path, project_config) for path in python_files
    ]
    return iter(futures)


def _registered_metric_instances() -> list[IMetric]:
    """Métricas registradas en este proceso, en el orden del registro."""
    from pypex.metrics import get_registry

    return get_registry().get_all_metrics_instances()


def _mirror_registry(metrics: list[IMetric] | None) -> None:
    """Deja el registro de este proceso igual que el del proceso principal.

    Un proceso nuevo (``spawn``) solo tiene las métricas por defecto: sin esto, las
    registradas en tiempo de ejecución (opcionales como el índice de mantenibilidad o
    propias) no se calcularían, o lo harían con otros umbrales.
    """
    if metrics is None:
        return
    from pypex.metrics import get_registry

    registry = get_registry()
    registry._metrics = {metric.name: metric for metric in metrics}


def _init_worker(setup: _WorkerSetup) -> None:
    """Prepara un proceso: misma configuración, perfil, métricas y raíces de importación.

    El proceso registra en consola (stderr) pero nunca abre el ``--log-file``: varios
    ``FileHandler`` sobre el mismo archivo intercalarían líneas y en Windows fallarían
    con ``PermissionError``. Solo el proceso principal escribe en él.

    Al terminar, el proceso congela el recolector de basura: así no recorre las cachés
    de Astroid al cerrar el intérprete (casi un segundo por proceso).
    """
    global _worker_analyzer
    atexit.register(gc.freeze)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"^astroid\b")
    _add_import_roots(setup.project_root)
    _forget_project_modules(setup.project_root)
    _install_astroid_project_resolver(_import_roots(setup.project_root))
    config = get_config()
    config.update_from_dict(setup.config)
    get_threshold_config().set_active_profile(setup.threshold_profile)
    _mirror_registry(setup.registry_metrics)
    configure_logging(log_file=None)
    _worker_analyzer = Analyzer(setup.parser, setup.file_processor, setup.specific_metrics)
    _worker_analyzer._project_root = setup.project_root


def _analyze_file_in_worker(file_path: Path, config: dict[str, Any]) -> _WorkerOutput:
    """Analiza ``file_path`` en el proceso actual (preparado con ``_init_worker``).

    Returns:
        El resultado del archivo y, si se analizó correctamente con Astroid, su entidad
        de módulo sin nodos de Astroid ya serializada (para las métricas de proyecto).
    """
    analyzer = _worker_analyzer
    if analyzer is None:
        raise RuntimeError("El proceso de análisis no se ha inicializado")
    analyzer._module_cache = {}
    file_result = analyzer.analyze_file(file_path, config)
    module_entity = analyzer._module_cache.pop(Path(file_path).resolve(), None)
    analyzer._module_cache = None
    if module_entity is None or not file_result.was_successful:
        return file_result, None
    return file_result, _file_analysis.pack_module_entity(module_entity)


def _worker_output(file_path: Path, future: Future[_WorkerOutput]) -> _WorkerOutput:
    """Salida de un proceso o, si el proceso falló, un resultado con error crítico."""
    try:
        return future.result()
    except Exception as e:
        logger.error(f"Error crítico en el proceso que analizaba {file_path}: {e}")
        failed = _file_analysis.failed_file_result(
            file_path, f"Critical error: {e}", "parallel_analyzer"
        )
        return failed, None
