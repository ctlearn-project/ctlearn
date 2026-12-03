"""
Unified terminal logging, framework noise suppression, ``ctapipe.core.Tool``
CLI wiring, and concise Rich error panels for CTLearn.

Log messages
------------
Modules log under the ``ctlearn`` logger hierarchy. By default, importing
:mod:`ctlearn.cli` attaches a :class:`~rich.logging.RichHandler` backed by the
shared stderr :data:`~ctlearn.cli.progress.console`, honoring
``CTLEARN_LOG_LEVEL`` (default ``INFO``).

When running a :class:`ctapipe.core.Tool`, :func:`install_tool_cli` replaces
ctapipe's plain console ``StreamHandler`` on the tool logger hierarchy with
Rich logging without duplicating handlers and registers
:func:`restore_tool_cli` on the tool's exit stack so repeated ``Tool.run()``
invocations in persistent workers (such as ``ctlearn_worker.py``) never leak
handlers or emit banners to stdout protocol file descriptors.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any, Self

from ctapipe.core.tool import Tool, ToolConfigurationError
from ctapipe.core.traits import TraitError
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.text import Text

from .banner import print_banner
from .palette import CTLEARN_ORANGE
from .progress import console as default_console

LOGGER_NAME = "ctlearn"
DEFAULT_LOG_LEVEL = logging.INFO

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

_quiet: bool | None = None
_noise_warning_filters: list[tuple[Any, ...]] = []
_saved_framework_logger_levels: dict[str, int] = {}

_handler = RichHandler(
    console=default_console,
    show_path=False,
    markup=False,
    rich_tracebacks=False,
)


def set_quiet(quiet: bool | None) -> None:
    """
    Set process-wide quiet mode for banners, progress bars, and summaries.

    Parameters
    ----------
    quiet : bool or None
        ``True`` to suppress interactive UI chrome, ``False`` to force enable,
        or ``None`` to fall back to ``CTLEARN_QUIET`` and child-process checks.
    """
    global _quiet
    _quiet = None if quiet is None else bool(quiet)


def is_quiet(override: bool | None = None) -> bool:
    """
    Return whether CLI banners, progress bars, and summaries are suppressed.

    Precedence order:
    1. Explicit ``override`` argument when not ``None``.
    2. Process-wide value configured via :func:`set_quiet`.
    3. ``CTLEARN_QUIET`` environment variable.
    4. ``multiprocessing.parent_process() is not None`` (auto-quiet in workers).

    Raises
    ------
    ValueError
        If ``CTLEARN_QUIET`` is set to an unrecognized value.
    """
    if override is not None:
        return bool(override)
    if _quiet is not None:
        return _quiet
    value = os.environ.get("CTLEARN_QUIET", "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    if value:
        raise ValueError(
            f"CTLEARN_QUIET must be one of {sorted(_TRUE | _FALSE)}, got {value!r}."
        )
    return multiprocessing.parent_process() is not None


def _parse_log_level(level: int | str, name: str) -> int:
    """Convert a logging level name or integer to its numeric logging level."""
    if isinstance(level, str):
        text = level.strip()
        resolved: Any = (
            int(text) if text.isdigit() else logging.getLevelName(text.upper())
        )
    else:
        resolved = level
    if type(resolved) is int:
        return resolved
    raise ValueError(
        f"{name} must be a logging level such as 'DEBUG', 'INFO' or 'WARNING', "
        "or its number."
    )


def set_log_level(level: int | str) -> None:
    """
    Set the logging level of the root ``ctlearn`` logger.

    Parameters
    ----------
    level : int or str
        Logging level integer (e.g. ``logging.DEBUG``) or name (e.g. ``"DEBUG"``).
    """
    logging.getLogger(LOGGER_NAME).setLevel(_parse_log_level(level, "level"))


def set_rich_logging(enabled: bool, console: Console | None = None) -> None:
    """
    Enable or disable Rich console logging on the ``ctlearn`` logger.

    Parameters
    ----------
    enabled : bool
        When ``True``, attach the shared :class:`~rich.logging.RichHandler` and
        disable propagation to the root logger. When ``False``, detach it and
        restore propagation.
    console : rich.console.Console, optional
        Optional Rich console for the handler.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if enabled:
        if console is not None and _handler.console is not console:
            _handler.console = console
        if _handler not in logger.handlers:
            logger.addHandler(_handler)
        logger.propagate = False
    else:
        if _handler in logger.handlers:
            logger.removeHandler(_handler)
        logger.propagate = True


def _env_truthy(name: str) -> bool:
    """Return True if environment variable ``name`` holds a truthy flag value."""
    return os.environ.get(name, "").strip().lower() in _TRUE


def _argv_requests_debug(argv: list[str] | None) -> bool:
    """Check CLI arguments for ``-v``, ``--verbose``, or ``--log-level=DEBUG``."""
    args = sys.argv[1:] if argv is None else argv
    for index, token in enumerate(args):
        if token in {"-v", "--verbose"}:
            return True
        if token.startswith("--log-level="):
            _, _, val = token.partition("=")
            if val.strip().upper() == "DEBUG":
                return True
        if (
            token == "--log-level"
            and index + 1 < len(args)
            and args[index + 1].strip().upper() == "DEBUG"
        ):
            return True
    return False


def is_debug_mode(argv: list[str] | None = None) -> bool:
    """
    Return whether debug mode is requested via environment or CLI flags.
    """
    if _env_truthy("CTAPIPE_TOOL_DEBUG"):
        return True
    env_level = os.environ.get("CTLEARN_LOG_LEVEL", "").strip()
    if env_level:
        try:
            if _parse_log_level(env_level, "CTLEARN_LOG_LEVEL") <= logging.DEBUG:
                return True
        except ValueError:
            pass
    return _argv_requests_debug(argv)


def _add_noise_warning_filter(*args: Any, **kwargs: Any) -> None:
    """Register a warning filter and record its exact tuple for later removal."""
    warnings.filterwarnings(*args, **kwargs)
    if warnings.filters:
        _noise_warning_filters.append(warnings.filters[0])


def suppress_framework_noise(debug: bool = False) -> None:
    """
    Quiet chatty TF/Abseil startup and benign PyTables/astropy warnings.

    Uses ``os.environ.setdefault`` for ``TF_CPP_MIN_LOG_LEVEL`` and
    ``ABSL_MIN_LOG_LEVEL`` so explicit user settings are always preserved.
    When ``debug=True``, any previously installed suppression filters and
    framework logger overrides are cleared so full diagnostics remain visible.
    """
    if debug:
        while _noise_warning_filters:
            entry = _noise_warning_filters.pop()
            try:
                warnings.filters.remove(entry)
            except ValueError:
                pass
        for name, level in list(_saved_framework_logger_levels.items()):
            logging.getLogger(name).setLevel(level)
        _saved_framework_logger_levels.clear()
        return

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

    for logger_name in ("absl", "tensorflow"):
        fw_logger = logging.getLogger(logger_name)
        if logger_name not in _saved_framework_logger_levels:
            _saved_framework_logger_levels[logger_name] = fw_logger.level
        if fw_logger.level == logging.NOTSET or fw_logger.level < logging.ERROR:
            fw_logger.setLevel(logging.ERROR)

    _noise_warning_filters[:] = [
        entry for entry in _noise_warning_filters if entry in warnings.filters
    ]
    if not _noise_warning_filters:
        _add_noise_warning_filter(
            "ignore",
            message=r".*not a valid Python identifier.*",
            module=r"tables(\..*)?",
        )
        _add_noise_warning_filter(
            "ignore",
            message=r".*__array__ implementation doesn't accept a copy keyword.*",
            category=DeprecationWarning,
            module=r"keras(\..*)?",
        )
        try:
            import tables

            _add_noise_warning_filter("ignore", category=tables.NaturalNameWarning)
        except ImportError:
            pass
        try:
            from astropy.utils.metadata import MergeConflictWarning

            _add_noise_warning_filter("ignore", category=MergeConflictWarning)
        except ImportError:
            pass


@dataclass
class ToolCliState:
    """Saved logging and quiet state used by :func:`restore_tool_cli`."""

    previous_quiet: bool | None
    logger_states: list[tuple[logging.Logger, list[logging.Handler], int, bool]] = (
        field(default_factory=list)
    )
    added_handlers: list[tuple[logging.Logger, logging.Handler]] = field(
        default_factory=list
    )
    installed: bool = True


class _ToolCliRestorer:
    """Context manager adapter registered on ``Tool._exit_stack``."""

    def __init__(self, state: ToolCliState) -> None:
        self._state = state

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        restore_tool_cli(self._state)


def _trait_explicitly_configured(tool: Any, trait_name: str) -> bool:
    """Return True if ``trait_name`` was explicitly set in ``tool.config``."""
    config = getattr(tool, "config", None)
    if not config:
        return False
    for cls in type(tool).__mro__:
        cls_cfg = config.get(cls.__name__)
        if isinstance(cls_cfg, dict) and trait_name in cls_cfg:
            return True
    return False


def _is_console_stream_handler(handler: logging.Handler) -> bool:
    """Return True for ctapipe console StreamHandlers or RichHandlers."""
    return type(handler) is logging.StreamHandler or isinstance(handler, RichHandler)


def _target_loggers_for_tool(tool: Any) -> list[logging.Logger]:
    """Return the ``ctlearn`` logger and, if separate, the tool root logger."""
    ctlearn_logger = logging.getLogger(LOGGER_NAME)
    loggers = [ctlearn_logger]
    tool_log = getattr(tool, "log", None)
    if isinstance(tool_log, logging.Logger):
        root_name = tool_log.name.split(".", 1)[0]
        if root_name and root_name != LOGGER_NAME:
            tool_root = logging.getLogger(root_name)
            if tool_root not in loggers:
                loggers.append(tool_root)
    return loggers


def install_tool_cli(
    tool: Any,
    quiet: bool | None = None,
    show_banner: bool | None = None,
    console: Console | None = None,
) -> ToolCliState:
    """
    Install Rich logging and banner handling onto a ``ctapipe.core.Tool``.

    Replaces ctapipe's plain console ``StreamHandler`` with a single
    :class:`~rich.logging.RichHandler` (preserving any ``FileHandler`` and
    custom warning handlers), applies ``CTLEARN_QUIET`` / ``CTLEARN_LOG_LEVEL``,
    prints the banner once when appropriate, and registers automatic cleanup
    on ``tool`` so repeated ``Tool.run()`` calls in persistent workers never
    leak logging handlers.
    """
    existing_state = getattr(tool, "_cli_state", None)
    if isinstance(existing_state, ToolCliState) and existing_state.installed:
        restore_tool_cli(existing_state)

    target_console = console if console is not None else default_console

    if quiet is not None:
        quiet_override: bool | None = bool(quiet)
    else:
        tool_quiet = getattr(tool, "quiet", None)
        if tool_quiet is True:
            quiet_override = True
        elif tool_quiet is False and _trait_explicitly_configured(tool, "quiet"):
            quiet_override = False
        else:
            quiet_override = None

    effective_quiet = is_quiet(override=quiet_override)
    console_silent = getattr(tool, "quiet", None) is True

    if _trait_explicitly_configured(tool, "log_level"):
        raw_level: int | str = getattr(tool, "log_level", DEFAULT_LOG_LEVEL)
    else:
        env_level = os.environ.get("CTLEARN_LOG_LEVEL", "").strip()
        raw_level = env_level or getattr(tool, "log_level", DEFAULT_LOG_LEVEL)
    effective_level = _parse_log_level(raw_level, "log_level")

    suppress_framework_noise(debug=(effective_level <= logging.DEBUG))

    state = ToolCliState(previous_quiet=_quiet)
    set_quiet(effective_quiet)

    for target_logger in _target_loggers_for_tool(tool):
        orig_handlers = list(target_logger.handlers)
        orig_level = target_logger.level
        orig_propagate = target_logger.propagate
        state.logger_states.append(
            (target_logger, orig_handlers, orig_level, orig_propagate)
        )

        kept_handlers = [h for h in orig_handlers if not _is_console_stream_handler(h)]
        target_logger.handlers[:] = kept_handlers

        if not console_silent:
            rich_handler = RichHandler(
                console=target_console,
                show_path=False,
                markup=False,
                rich_tracebacks=False,
            )
            rich_handler.setLevel(effective_level)
            target_logger.addHandler(rich_handler)
            state.added_handlers.append((target_logger, rich_handler))

        file_levels = [
            h.level for h in kept_handlers if isinstance(h, logging.FileHandler)
        ]
        target_logger.setLevel(min([effective_level, *file_levels]))
        target_logger.propagate = False

    # Guard against stale console handlers attached directly to tool.log.
    tool_log = getattr(tool, "log", None)
    if isinstance(tool_log, logging.Logger) and tool_log not in [
        entry[0] for entry in state.logger_states
    ]:
        orig_handlers = list(tool_log.handlers)
        orig_level = tool_log.level
        orig_propagate = tool_log.propagate
        state.logger_states.append(
            (tool_log, orig_handlers, orig_level, orig_propagate)
        )
        tool_log.handlers[:] = [
            h for h in orig_handlers if not _is_console_stream_handler(h)
        ]

    tool._cli_state = state
    if hasattr(tool, "enter_context"):
        tool.enter_context(_ToolCliRestorer(state))

    should_show_banner = (
        getattr(tool, "show_banner", True) if show_banner is None else bool(show_banner)
    )
    if should_show_banner and not effective_quiet:
        print_banner(console=target_console)

    return state


def restore_tool_cli(state: ToolCliState | None) -> None:
    """
    Restore logging handlers and quiet state saved by :func:`install_tool_cli`.

    Idempotent: calling multiple times on the same state or with ``None`` is safe.
    """
    if state is None or not state.installed:
        return
    state.installed = False
    global _quiet
    _quiet = state.previous_quiet

    for logger, handler in state.added_handlers:
        if handler in logger.handlers:
            logger.removeHandler(handler)
        handler.close()

    for logger, orig_handlers, orig_level, orig_propagate in state.logger_states:
        logger.handlers[:] = orig_handlers
        logger.setLevel(orig_level)
        logger.propagate = orig_propagate


def format_cli_error(
    exc: BaseException,
    console: Console | None = None,
    *,
    title: str | None = None,
    hint: str | None = None,
) -> Panel:
    """
    Render a compact, readable Rich error panel for user/configuration errors.

    Parameters
    ----------
    exc : BaseException
        The exception to display.
    console : rich.console.Console, optional
        Target console (defaults to the shared stderr console).
    title : str, optional
        Panel title override (defaults to the exception class name).
    hint : str, optional
        Optional guidance line appended below the error message.

    Returns
    -------
    rich.panel.Panel
        The rendered panel.
    """
    exc_name = type(exc).__name__
    message = str(exc).strip() or exc_name
    if hint is None and isinstance(exc, (ToolConfigurationError, TraitError)):
        hint = "Use --help for options, or --log-level=DEBUG for full traceback."

    body = Text(message)
    if hint:
        body.append(f"\n\n{hint}", style="dim")

    panel = Panel(
        body,
        title=f"[bold {CTLEARN_ORANGE}]{title or exc_name}[/]",
        border_style=CTLEARN_ORANGE,
        expand=False,
    )
    target_console = console if console is not None else default_console
    target_console.print(panel)
    return panel


class _SuppressToolRunErrorFilter(logging.Filter):
    """Filter redundant Tool.run() exception/error logs when rendering CLI panels."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.module == "tool"
            and record.funcName == "run"
            and record.levelno >= logging.ERROR
        )


def run_cli(
    tool_cls: type[Tool],
    argv: list[str] | None = None,
    *,
    console: Console | None = None,
    raises: bool | None = None,
) -> int:
    """
    Execute a ``ctapipe.core.Tool`` CLI entry point with Rich error handling.

    Expected configuration and user-input errors (``ToolConfigurationError``,
    ``TraitError``, ``OSError``, ``ValueError``) render as compact Rich error
    panels with exit status ``1`` unless ``DEBUG`` logging or ``raises=True``
    is active.
    """
    target_console = console if console is not None else default_console
    debug = is_debug_mode(argv)
    suppress_framework_noise(debug=debug)

    if raises is None:
        raises = _env_truthy("CTAPIPE_TOOL_DEBUG")

    tool = tool_cls()
    error_filter = _SuppressToolRunErrorFilter() if (not debug and not raises) else None
    filter_loggers = [logging.getLogger(LOGGER_NAME)]
    if isinstance(getattr(tool, "log", None), logging.Logger):
        filter_loggers.append(tool.log)

    if error_filter is not None:
        for logger in filter_loggers:
            logger.addFilter(error_filter)

    try:
        tool.run(argv=argv, raises=True)
    except (ToolConfigurationError, TraitError, OSError, ValueError) as exc:
        if raises:
            raise
        if debug:
            traceback.print_exc(file=target_console.file)
            raise SystemExit(1) from exc
        format_cli_error(exc, console=target_console)
        raise SystemExit(1) from exc
    finally:
        if error_filter is not None:
            for logger in filter_loggers:
                logger.removeFilter(error_filter)

    return 0


set_rich_logging(True)
set_log_level(os.environ.get("CTLEARN_LOG_LEVEL", "").strip() or DEFAULT_LOG_LEVEL)
