"""
Rich console, singleton progress bar, training/prediction progress helpers,
and compact summary panels for CTLearn CLI tools.

All Rich UI elements share a single stderr-backed :class:`~rich.console.Console`
(matching ``ctapipe``'s default stderr logging) so log records emitted through
:class:`~rich.logging.RichHandler` render cleanly above active progress bars
while keeping ``stdout`` unpolluted for pipes and worker protocols such as
``ctlearn-ondemand/pilot/ctlearn_worker.py``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Self

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from .palette import (
    CTLEARN_BLUE,
    CTLEARN_CYAN,
    CTLEARN_DARK,
    CTLEARN_GREEN,
    CTLEARN_GREY,
    CTLEARN_ORANGE,
    CTLEARN_YELLOW,
)

custom_theme = Theme(
    {
        "info": CTLEARN_GREY,
        "warning": CTLEARN_YELLOW,
        "danger": CTLEARN_ORANGE,
        "error": CTLEARN_ORANGE,
        "success": CTLEARN_GREEN,
        "ctlearn.blue": CTLEARN_BLUE,
        "ctlearn.cyan": CTLEARN_CYAN,
        "ctlearn.yellow": CTLEARN_YELLOW,
        "ctlearn.orange": CTLEARN_ORANGE,
        "ctlearn.grey": CTLEARN_GREY,
        "ctlearn.green": CTLEARN_GREEN,
        "ctlearn.dark": CTLEARN_DARK,
        "logging.level.info": CTLEARN_CYAN,
        "logging.level.warning": CTLEARN_YELLOW,
        "logging.level.error": f"bold {CTLEARN_ORANGE}",
        "logging.level.critical": f"bold {CTLEARN_ORANGE}",
        "logging.level.debug": CTLEARN_GREY,
    }
)

# Write Rich terminal output to stderr (resolved dynamically via sys.stderr) so
# stdout remains clean for pipes and line-oriented worker protocols.
_default_width = None if sys.stderr.isatty() else 120
console = Console(theme=custom_theme, stderr=True, width=_default_width)


class ThroughputColumn(ProgressColumn):
    """Render smoothed task throughput when ``speed_unit`` is configured."""

    def render(self, task: Task) -> Text:
        """Format smoothed throughput in ``task.fields['speed_unit']``."""
        unit = task.fields.get("speed_unit")
        if not unit or task.speed is None:
            return Text("")
        return Text(f"{task.speed:,.1f} {unit}", style=CTLEARN_CYAN)


class MetricsColumn(ProgressColumn):
    """Render optional formatted metrics stored in ``task.fields['metrics']``."""

    def render(self, task: Task) -> Text:
        """Return styled metric text when present, otherwise empty text."""
        metrics = task.fields.get("metrics")
        if not metrics:
            return Text("")
        return Text(str(metrics), style=CTLEARN_GREY)


def _is_cli_quiet() -> bool:
    """Lazy wrapper around :func:`ctlearn.cli.output.is_quiet`."""
    from .output import is_quiet

    return is_quiet()


def _should_disable_progress(target_console: Console, force: bool = False) -> bool:
    """Determine whether live progress rendering should be disabled."""
    if _is_cli_quiet():
        return True
    if force:
        return False
    if getattr(target_console, "_force_terminal", None) is True:
        return False
    return not (target_console.is_interactive or target_console.is_jupyter)


def _build_progress(target_console: Console, *, disable: bool) -> Progress:
    """Create the shared Rich ``Progress`` instance with CTLearn columns."""
    return Progress(
        SpinnerColumn(spinner_name="dots", style=CTLEARN_YELLOW),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(
            bar_width=None,
            complete_style=CTLEARN_CYAN,
            finished_style=CTLEARN_GREEN,
            pulse_style=CTLEARN_BLUE,
        ),
        MofNCompleteColumn(),
        ThroughputColumn(),
        MetricsColumn(),
        TimeElapsedColumn(),
        TextColumn("<"),
        TimeRemainingColumn(),
        console=target_console,
        transient=False,
        disable=disable,
    )


class ProgressBarSingleton:
    """
    Reference-counted singleton wrapper around :class:`rich.progress.Progress`.

    Ensures at most one Rich ``Live`` progress display is active in the process
    and automatically becomes a no-op when output is quiet or non-interactive
    (unless explicitly forced for testing via ``Console(force_terminal=True)``
    or ``force=True``).
    """

    _instance: ProgressBarSingleton | None = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._ref_count = 0
            cls._instance._progress = None
            cls._instance._console = console
            cls._instance._force = False
        return cls._instance

    @property
    def ref_count(self) -> int:
        """Current active reference count."""
        return self._ref_count

    @property
    def is_active(self) -> bool:
        """Whether a live, non-disabled progress display is currently running."""
        return (
            self._ref_count > 0
            and self._progress is not None
            and not self._progress.disable
        )

    @property
    def progress(self) -> Progress | None:
        """Underlying :class:`rich.progress.Progress` instance, if started."""
        return self._progress

    def configure(
        self,
        *,
        console: Console | None = None,
        force: bool | None = None,
    ) -> None:
        """Configure console/force options when no progress display is active."""
        if self._ref_count == 0 and self._progress is None:
            if console is not None:
                self._console = console
            if force is not None:
                self._force = bool(force)

    def _ensure_progress(
        self,
        *,
        target_console: Console | None = None,
        force: bool | None = None,
    ) -> Progress:
        if self._progress is None:
            active_console = (
                target_console if target_console is not None else self._console
            )
            active_force = self._force if force is None else bool(force)
            disabled = _should_disable_progress(active_console, force=active_force)
            self._progress = _build_progress(active_console, disable=disabled)
        return self._progress

    def start(
        self,
        *,
        console: Console | None = None,
        force: bool | None = None,
    ) -> None:
        """Start the shared progress bar on the first reference."""
        if self._ref_count == 0:
            self.configure(console=console, force=force)
            progress = self._ensure_progress(target_console=console, force=force)
            progress.start()
        self._ref_count += 1

    def stop(self) -> None:
        """Decrement the reference count and stop the display when it hits zero."""
        if self._ref_count > 0:
            self._ref_count -= 1
        if self._ref_count == 0 and self._progress is not None:
            try:
                self._progress.stop()
            finally:
                self._progress = None
                self._console = console
                self._force = False

    def reset(self) -> None:
        """Force-stop any active progress display and reset singleton state."""
        if self._progress is not None:
            try:
                self._progress.stop()
            finally:
                self._progress = None
        self._ref_count = 0
        self._console = console
        self._force = False

    def add_task(self, *args: Any, **kwargs: Any) -> TaskID:
        """Add a task to the underlying :class:`rich.progress.Progress`."""
        progress = self._ensure_progress()
        return progress.add_task(*args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Update a task on the underlying :class:`rich.progress.Progress`."""
        progress = self._ensure_progress()
        progress.update(*args, **kwargs)

    def remove_task(self, task_id: TaskID) -> None:
        """Remove a task cleanly if present."""
        if self._progress is not None:
            try:
                self._progress.remove_task(task_id)
            except KeyError:
                pass


def create_progress_bar(
    console: Console | None = None,
    *,
    force: bool | None = None,
) -> ProgressBarSingleton:
    """
    Return the process-wide :class:`ProgressBarSingleton`.

    Parameters
    ----------
    console : rich.console.Console, optional
        Custom console to bind when no progress display is currently active.
    force : bool, optional
        If ``True``, render the progress bar even on non-TTY consoles (useful
        in tests), unless quiet mode is enabled.

    Returns
    -------
    ProgressBarSingleton
        Singleton progress manager.
    """
    singleton = ProgressBarSingleton()
    singleton.configure(console=console, force=force)
    return singleton


@contextmanager
def prediction_progress(
    description: str = "Predicting",
    total: int | None = None,
    *,
    speed_unit: str = "ev/s",
    console: Console | None = None,
    force: bool | None = None,
) -> Iterator[tuple[ProgressBarSingleton, TaskID]]:
    """
    Context manager managing a prediction progress bar with event throughput.

    Parameters
    ----------
    description : str, optional
        Task label shown left of the progress bar.
    total : int, optional
        Total number of events/items expected.
    speed_unit : str, optional
        Unit label rendered next to the smoothed throughput (default ``"ev/s"``).
    console : rich.console.Console, optional
        Optional Rich console override.
    force : bool, optional
        Optional override to force live rendering on non-TTY consoles.

    Yields
    ------
    tuple of (ProgressBarSingleton, TaskID)
        The shared progress singleton and the created prediction task ID.
    """
    pb = create_progress_bar(console=console, force=force)
    pb.start()
    task_id = pb.add_task(
        description,
        total=total,
        speed_unit=speed_unit,
        metrics="",
    )
    try:
        yield pb, task_id
    finally:
        # Leave top-level task until pb.stop() so Live renders the final 100% frame.
        if pb.ref_count > 1:
            pb.remove_task(task_id)
        pb.stop()


def format_training_metrics(
    *,
    loss: float | None = None,
    val_loss: float | None = None,
    lr: float | None = None,
    extra: dict[str, float] | None = None,
) -> str:
    """Format training metrics into a compact single-line summary string."""
    parts: list[str] = []
    if loss is not None:
        parts.append(f"loss={loss:.4f}")
    if val_loss is not None:
        parts.append(f"val_loss={val_loss:.4f}")
    if lr is not None:
        parts.append(f"lr={lr:.2e}")
    if extra:
        for name, value in extra.items():
            parts.append(f"{name}={value:.4f}")
    return " ".join(parts)


class TrainingProgress:
    """
    Helper coordinating outer epoch progress and inner per-epoch batch progress.

    Parameters
    ----------
    n_epochs : int
        Total number of training epochs.
    description : str, optional
        Label for the outer epoch progress task.
    console : rich.console.Console, optional
        Optional Rich console override.
    force : bool, optional
        Optional override to force live rendering on non-TTY consoles.
    """

    def __init__(
        self,
        n_epochs: int,
        *,
        description: str = "Training",
        console: Console | None = None,
        force: bool | None = None,
    ) -> None:
        self.n_epochs = n_epochs
        self.description = description
        self._console = console
        self._force = force
        self._pb: ProgressBarSingleton | None = None
        self._epoch_task: TaskID | None = None
        self._batch_task: TaskID | None = None

    def start(self) -> Self:
        """Start the progress display and register the outer epoch task."""
        self._pb = create_progress_bar(console=self._console, force=self._force)
        self._pb.start()
        self._epoch_task = self._pb.add_task(
            self.description,
            total=self.n_epochs,
            speed_unit=None,
            metrics="",
        )
        return self

    def stop(self) -> None:
        """Remove any open tasks and release the progress bar reference."""
        if self._pb is None:
            return
        try:
            if self._batch_task is not None:
                self._pb.remove_task(self._batch_task)
                self._batch_task = None
            if self._epoch_task is not None:
                if self._pb.ref_count > 1:
                    self._pb.remove_task(self._epoch_task)
                self._epoch_task = None
        finally:
            self._pb.stop()
            self._pb = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

    def start_epoch(self, epoch: int, total_batches: int | None = None) -> None:
        """Start or replace the batch progress task for ``epoch`` (0-based)."""
        if self._pb is None:
            return
        if self._batch_task is not None:
            self._pb.remove_task(self._batch_task)
            self._batch_task = None
        self._batch_task = self._pb.add_task(
            f"Epoch {epoch + 1}/{self.n_epochs}",
            total=total_batches,
            speed_unit="batch/s",
            metrics="",
        )

    def update_batch(
        self,
        *,
        advance: int = 1,
        loss: float | None = None,
        lr: float | None = None,
    ) -> None:
        """Advance the current batch task and update live loss / lr metrics."""
        if self._pb is None or self._batch_task is None:
            return
        self._pb.update(
            self._batch_task,
            advance=advance,
            metrics=format_training_metrics(loss=loss, lr=lr),
        )

    def finish_epoch(
        self,
        *,
        loss: float | None = None,
        val_loss: float | None = None,
        lr: float | None = None,
        extra: dict[str, float] | None = None,
    ) -> None:
        """Close the current batch task and advance the outer epoch task."""
        if self._pb is None:
            return
        if self._batch_task is not None:
            self._pb.remove_task(self._batch_task)
            self._batch_task = None
        if self._epoch_task is not None:
            self._pb.update(
                self._epoch_task,
                advance=1,
                metrics=format_training_metrics(
                    loss=loss,
                    val_loss=val_loss,
                    lr=lr,
                    extra=extra,
                ),
            )


@contextmanager
def training_progress(
    n_epochs: int,
    *,
    description: str = "Training",
    console: Console | None = None,
    force: bool | None = None,
) -> Iterator[TrainingProgress]:
    """Context manager yielding a :class:`TrainingProgress` helper."""
    helper = TrainingProgress(
        n_epochs=n_epochs,
        description=description,
        console=console,
        force=force,
    )
    with helper:
        yield helper


def print_summary_panel(
    title: str,
    rows: Sequence[tuple[str, Any]],
    *,
    console: Console | None = None,
    border_style: str = CTLEARN_BLUE,
    quiet: bool | None = None,
) -> Panel | None:
    """
    Render a compact key/value summary table inside a Rich ``Panel``.

    Parameters
    ----------
    title : str
        Panel header title.
    rows : sequence of (str, Any)
        Ordered ``(label, value)`` pairs to display.
    console : rich.console.Console, optional
        Target console (defaults to the shared stderr console).
    border_style : str, optional
        Border color/style for the panel.
    quiet : bool, optional
        Explicit override for quiet mode; defaults to :func:`is_quiet`.

    Returns
    -------
    rich.panel.Panel or None
        The printed panel, or ``None`` if suppressed by quiet mode.
    """
    from .output import is_quiet

    if is_quiet(override=quiet):
        return None

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column(style=f"bold {CTLEARN_CYAN}", no_wrap=True)
    table.add_column(style=CTLEARN_GREY)
    for label, value in rows:
        table.add_row(str(label), str(value))

    panel = Panel(
        table,
        title=f"[bold {CTLEARN_YELLOW}]{title}[/]",
        expand=False,
        border_style=border_style,
    )
    target_console = console if console is not None else globals()["console"]
    target_console.print(panel)
    return panel
