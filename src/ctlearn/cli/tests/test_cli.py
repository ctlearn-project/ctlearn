"""Tests for CTLearn Rich CLI utilities, logging lifecycle, and tool integration."""

from __future__ import annotations

import io
import json
import logging
import multiprocessing
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import ClassVar

import pytest
import tables
from astropy.utils.metadata import MergeConflictWarning
from ctapipe.core import Tool, run_tool
from ctapipe.core.provenance import Provenance
from ctapipe.core.tool import ToolConfigurationError
from ctapipe.core.traits import Bool, TraitError
from rich.console import Console
from traitlets.config import Config

from ctlearn.cli import (
    DEFAULT_TITLE,
    LOGGER_NAME,
    BannerManager,
    ProgressBarSingleton,
    cli_flags,
    create_progress_bar,
    format_cli_error,
    install_tool_cli,
    is_debug_mode,
    is_quiet,
    prediction_progress,
    print_banner,
    print_summary_panel,
    restore_tool_cli,
    run_cli,
    set_log_level,
    set_quiet,
    set_rich_logging,
    suppress_framework_noise,
    training_progress,
)
from ctlearn.cli.banner import DEFAULT_BANNER, SMALL_BANNER
from ctlearn.conftest import MODEL_FILE_FORMATS
from ctlearn.tools import LST1PredictionTool


@pytest.fixture(scope="session", autouse=True)
def _detach_absl_stderr_stream():
    """Keep absl's PythonHandler from closing pytest's captured stderr on dictConfig."""
    absl_logging = sys.modules.get("absl.logging")
    if absl_logging is not None:
        handler = absl_logging.get_absl_handler()
        py_handler = getattr(handler, "python_handler", None)
        if getattr(py_handler, "stream", None) is sys.stderr:
            py_handler.stream = sys.__stderr__


@pytest.fixture(autouse=True)
def _reset_cli_state():
    """Restore shared CLI singletons and quiet/logging state around each test."""
    BannerManager().reset()
    ProgressBarSingleton().reset()
    previous_quiet = None
    ctlearn_logger = logging.getLogger(LOGGER_NAME)
    orig_handlers = list(ctlearn_logger.handlers)
    orig_level = ctlearn_logger.level
    orig_propagate = ctlearn_logger.propagate
    set_quiet(None)
    yield
    BannerManager().reset()
    ProgressBarSingleton().reset()
    set_quiet(previous_quiet)
    suppress_framework_noise(debug=True)
    ctlearn_logger.handlers[:] = orig_handlers
    ctlearn_logger.setLevel(orig_level)
    ctlearn_logger.propagate = orig_propagate


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    """Remove ANSI SGR escape sequences for visible-text assertions."""
    return _ANSI_RE.sub("", text)


def _make_interactive_console(
    width: int = 100, height: int = 25, **kwargs
) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    con = Console(
        file=buf,
        width=width,
        height=height,
        force_terminal=True,
        legacy_windows=False,
        **kwargs,
    )
    return con, buf


class DummyCliTool(Tool):
    name = "dummy-cli-tool"
    show_banner = Bool(default_value=True, allow_none=False).tag(config=True)
    fail_mode = Bool(default_value=False).tag(config=True)
    fail_in_setup = Bool(default_value=False).tag(config=True)

    flags: ClassVar[dict] = {
        **cli_flags("DummyCliTool"),
    }

    def setup(self):
        self._cli_state = install_tool_cli(self, show_banner=self.show_banner)
        if self.fail_in_setup:
            raise ToolConfigurationError("invalid setup configuration")

    def start(self):
        self.log.debug("dummy debug log")
        self.log.info("dummy milestone log")
        self.log.warning("dummy warning log")
        if self.fail_mode:
            raise ToolConfigurationError("invalid dummy setting")

    def finish(self):
        restore_tool_cli(getattr(self, "_cli_state", None))


def test_banner_wide_narrow_non_tty_and_no_color(monkeypatch):
    # Wide interactive terminal renders full ASCII art + full title
    wide_con, wide_buf = _make_interactive_console(width=100)
    print_banner(console=wide_con)
    wide_out = _strip_ansi(wide_buf.getvalue())
    assert DEFAULT_TITLE in wide_out
    assert "====^====" in wide_out

    # Medium-narrow terminal fits DEFAULT_BANNER (27+4=31) but wraps description
    BannerManager().reset()
    med_con, med_buf = _make_interactive_console(width=40)
    print_banner(console=med_con)
    med_out = _strip_ansi(med_buf.getvalue())
    assert "CTLearn" in med_out
    assert "Deep Learning for Cherenkov" in med_out
    assert "====^====" in med_out

    # Narrow terminal switches to SMALL_BANNER (13+4=17 <= 22 < 31)
    BannerManager().reset()
    small_con, small_buf = _make_interactive_console(width=22)
    print_banner(console=small_con)
    small_out = _strip_ansi(small_buf.getvalue())
    assert SMALL_BANNER.strip("\n").splitlines()[-1].strip() in small_out
    assert "====^====" not in small_out

    # Ultra-narrow terminal falls back to single line
    BannerManager().reset()
    tiny_con, tiny_buf = _make_interactive_console(width=12)
    print_banner(console=tiny_con)
    tiny_out = _strip_ansi(tiny_buf.getvalue())
    assert "CTLearn" in tiny_out
    assert "===^===" not in tiny_out

    # Non-TTY pipe prints single-line title without box borders
    BannerManager().reset()
    pipe_buf = io.StringIO()
    pipe_con = Console(file=pipe_buf, width=100, force_terminal=False)
    print_banner(console=pipe_con)
    pipe_out = pipe_buf.getvalue().strip()
    assert pipe_out == DEFAULT_TITLE
    assert "====^====" not in pipe_out

    # TERM=dumb (unforced) also falls back to single-line
    BannerManager().reset()
    dumb_buf = io.StringIO()
    dumb_con = Console(file=dumb_buf, width=100, _environ={"TERM": "dumb"})
    print_banner(console=dumb_con)
    assert dumb_buf.getvalue().strip() == DEFAULT_TITLE

    # NO_COLOR=1 strips all ANSI color escape sequences
    BannerManager().reset()
    nocolor_con, nocolor_buf = _make_interactive_console(
        width=100,
        _environ={"NO_COLOR": "1", "TERM": "xterm-256color"},
    )
    print_banner(console=nocolor_con)
    nocolor_out = nocolor_buf.getvalue()
    assert DEFAULT_TITLE in nocolor_out
    assert not re.search(r"\x1b\[(?:3\d|9\d|38;)", nocolor_out)
    assert DEFAULT_BANNER.strip("\n").splitlines()[-1].strip() in nocolor_out


def test_banner_manager_singleton_print_once_and_reset():
    assert BannerManager() is BannerManager()
    con, buf = _make_interactive_console(width=100)
    BannerManager().print_once(console=con)
    first_len = len(buf.getvalue())
    assert first_len > 0

    # Second call is a no-op until reset()
    BannerManager().print_once(console=con)
    assert len(buf.getvalue()) == first_len

    BannerManager().reset()
    BannerManager().print_once(console=con)
    assert len(buf.getvalue()) == 2 * first_len


def test_quiet_precedence_and_log_level_parsing(monkeypatch):
    # Main process default -> False
    monkeypatch.delenv("CTLEARN_QUIET", raising=False)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    set_quiet(None)
    assert is_quiet() is False

    # Worker child process -> True when nothing overrides
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    assert is_quiet() is True

    # CTLEARN_QUIET overrides worker process
    monkeypatch.setenv("CTLEARN_QUIET", "0")
    assert is_quiet() is False
    monkeypatch.setenv("CTLEARN_QUIET", "yes")
    assert is_quiet() is True

    # set_quiet() overrides CTLEARN_QUIET
    set_quiet(False)
    assert is_quiet() is False
    set_quiet(True)
    assert is_quiet() is True

    # Explicit override beats set_quiet()
    assert is_quiet(override=False) is False
    set_quiet(False)
    assert is_quiet(override=True) is True

    # Invalid CTLEARN_QUIET raises ValueError when reached
    set_quiet(None)
    monkeypatch.setenv("CTLEARN_QUIET", "maybe")
    with pytest.raises(ValueError, match="CTLEARN_QUIET"):
        is_quiet()

    # set_log_level parsing
    set_log_level("DEBUG")
    assert logging.getLogger(LOGGER_NAME).level == logging.DEBUG
    set_log_level("20")
    assert logging.getLogger(LOGGER_NAME).level == logging.INFO
    set_log_level(logging.WARNING)
    assert logging.getLogger(LOGGER_NAME).level == logging.WARNING
    for invalid in ("NOT_A_LEVEL", True):
        with pytest.raises(ValueError, match="logging level"):
            set_log_level(invalid)


def test_set_rich_logging_toggle_and_no_duplicates():
    logger = logging.getLogger(LOGGER_NAME)
    set_rich_logging(False)
    assert logger.propagate is True
    rich_count_off = sum(type(h).__name__ == "RichHandler" for h in logger.handlers)
    assert rich_count_off == 0

    set_rich_logging(True)
    set_rich_logging(True)
    assert logger.propagate is False
    rich_count_on = sum(type(h).__name__ == "RichHandler" for h in logger.handlers)
    assert rich_count_on == 1


def test_suppress_framework_noise_respects_debug_and_user_env(monkeypatch):
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "0")
    monkeypatch.delenv("ABSL_MIN_LOG_LEVEL", raising=False)

    suppress_framework_noise(debug=False)
    # setdefault preserves user override and sets missing vars
    assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "0"
    assert os.environ["ABSL_MIN_LOG_LEVEL"] == "2"

    with warnings.catch_warnings(record=True) as caught:
        warnings.warn("hyphen-name", tables.NaturalNameWarning)
        warnings.warn("merge meta", MergeConflictWarning)
        warnings.warn("real warning", UserWarning)

    categories = [w.category for w in caught]
    assert tables.NaturalNameWarning not in categories
    assert MergeConflictWarning not in categories
    assert UserWarning in categories

    # Debug mode clears noise filters
    suppress_framework_noise(debug=True)
    with warnings.catch_warnings(record=True) as caught_debug:
        warnings.warn("hyphen-name", tables.NaturalNameWarning)
    assert any(w.category is tables.NaturalNameWarning for w in caught_debug)


def test_progress_bar_singleton_ref_count_quiet_and_interactive():
    assert ProgressBarSingleton() is create_progress_bar()

    # Non-TTY is a clean no-op
    pipe_buf = io.StringIO()
    pipe_con = Console(file=pipe_buf, width=100, force_terminal=False)
    pb = create_progress_bar(console=pipe_con)
    pb.start()
    assert pb.ref_count == 1
    assert pb.is_active is False
    tid = pb.add_task("Pipe task", total=5)
    pb.update(tid, advance=5)
    pb.remove_task(tid)
    pb.stop()
    assert pb.ref_count == 0
    assert pipe_buf.getvalue() == ""

    # Quiet mode suppresses even forced-terminal console
    set_quiet(True)
    quiet_con, quiet_buf = _make_interactive_console(width=100)
    pb_quiet = create_progress_bar(console=quiet_con)
    pb_quiet.start()
    assert pb_quiet.is_active is False
    tid_q = pb_quiet.add_task("Quiet task", total=4)
    pb_quiet.update(tid_q, advance=4)
    pb_quiet.stop()
    assert quiet_buf.getvalue() == ""

    # Interactive console: ref-counting + prediction_progress + training_progress
    set_quiet(False)
    tty_con, tty_buf = _make_interactive_console(width=110)
    pb_tty = create_progress_bar(console=tty_con)
    pb_tty.start()
    first_progress = pb_tty.progress
    assert pb_tty.ref_count == 1
    assert pb_tty.is_active is True

    pb_tty.start()
    assert pb_tty.ref_count == 2
    assert pb_tty.progress is first_progress

    pb_tty.stop()
    assert pb_tty.ref_count == 1
    assert pb_tty.is_active is True

    pb_tty.stop()
    assert pb_tty.ref_count == 0
    assert pb_tty.progress is None
    # Extra stop is a safe no-op
    pb_tty.stop()
    assert pb_tty.ref_count == 0

    # Prediction context manager renders task description
    tty_buf.truncate(0)
    tty_buf.seek(0)
    with prediction_progress("Predicting test", total=4, console=tty_con) as (
        bar,
        task_id,
    ):
        bar.update(task_id, advance=2)
        bar.update(task_id, advance=2)
    pred_out = tty_buf.getvalue()
    assert "Predicting test" in pred_out
    assert "4/4" in pred_out

    # Training context manager renders epoch + batch metrics
    tty_buf.truncate(0)
    tty_buf.seek(0)
    with training_progress(2, description="Training test", console=tty_con) as tp:
        tp.start_epoch(0, total_batches=2)
        tp.update_batch(advance=1, loss=0.5, lr=1e-3)
        tp.update_batch(advance=1, loss=0.4, lr=1e-3)
        tp.finish_epoch(loss=0.45, val_loss=0.42, lr=1e-3)
    train_out = tty_buf.getvalue()
    assert "Training test" in train_out
    assert "loss=0.4500" in train_out
    assert "val_loss=0.4200" in train_out


def test_print_summary_panel_and_quiet(monkeypatch):
    set_quiet(False)
    con, buf = _make_interactive_console(width=100)
    panel = print_summary_panel(
        "Summary", [("Events", 42), ("Throughput", "120.0 ev/s")], console=con
    )
    assert panel is not None
    out = buf.getvalue()
    assert "Summary" in out
    assert "Events" in out
    assert "120.0 ev/s" in out

    set_quiet(True)
    buf.truncate(0)
    buf.seek(0)
    suppressed = print_summary_panel("Summary", [("Events", 42)], console=con)
    assert suppressed is None
    assert buf.getvalue() == ""


def test_zero_handler_leakage_and_stdout_isolation(capsys):
    root_logger = logging.getLogger()
    ctapipe_logger = logging.getLogger("ctapipe")
    ctlearn_logger = logging.getLogger(LOGGER_NAME)

    # 1) Five consecutive install_tool_cli / restore_tool_cli cycles
    tool = DummyCliTool()
    before_root = list(root_logger.handlers)
    before_ctapipe = list(ctapipe_logger.handlers)
    before_ctlearn = list(ctlearn_logger.handlers)
    before_tool = list(tool.log.handlers)

    con, _ = _make_interactive_console(width=100)
    for _ in range(5):
        BannerManager().reset()
        state = install_tool_cli(tool, console=con)
        # Never duplicates RichHandler
        assert (
            sum(
                type(h).__name__ == "RichHandler"
                for h in logging.getLogger(LOGGER_NAME).handlers
            )
            == 1
        )
        restore_tool_cli(state)
        restore_tool_cli(state)  # Idempotent

    assert list(root_logger.handlers) == before_root
    assert list(ctapipe_logger.handlers) == before_ctapipe
    assert list(ctlearn_logger.handlers) == before_ctlearn
    assert list(tool.log.handlers) == before_tool

    # 2) Five consecutive ctapipe run_tool invocations
    for _ in range(5):
        BannerManager().reset()
        assert run_tool(DummyCliTool(), argv=["--no-banner"], raises=True) == 0

    assert list(root_logger.handlers) == before_root
    assert list(ctapipe_logger.handlers) == before_ctapipe
    assert list(ctlearn_logger.handlers) == before_ctlearn

    # Also test ctlearn.* logger hierarchy and ctlearn_worker-style stdout protocol isolation
    ctlearn_child_tool = DummyCliTool()
    ctlearn_child_tool.log = logging.getLogger(f"{LOGGER_NAME}.worker_probe")
    baseline_ctlearn = list(ctlearn_logger.handlers)
    for _ in range(5):
        BannerManager().reset()
        st = install_tool_cli(ctlearn_child_tool, console=con)
        assert (
            sum(type(h).__name__ == "RichHandler" for h in ctlearn_logger.handlers) == 1
        )
        ctlearn_child_tool.log.info("worker probe log")
        restore_tool_cli(st)
    assert list(ctlearn_logger.handlers) == baseline_ctlearn

    # Everything went to stderr/console, keeping stdout clean for worker protocols
    captured = capsys.readouterr()
    assert captured.out == ""


def test_keras_rich_progress_callback_unit():
    from ctlearn.tools.keras.train_model import RichProgressCallback

    test_logger = logging.getLogger(f"{LOGGER_NAME}.keras_cb_test")
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler()
    prev_level = test_logger.level
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)
    try:
        cb = RichProgressCallback(
            n_epochs=2, steps_per_epoch=2, logger=test_logger, initial_lr=1e-3
        )
        cb.params = {"steps": 2}
        cb.on_train_begin()
        cb.on_epoch_begin(0)
        cb.on_train_batch_end(0, logs={"loss": 0.8})
        cb.on_train_batch_end(1, logs={"loss": 0.6})
        cb.on_epoch_end(0, logs={"loss": 0.7, "val_loss": 0.5, "learning_rate": 1e-3})
        cb.on_epoch_begin(1)
        cb.on_train_batch_end(0, logs={"loss": 0.4})
        cb.on_epoch_end(1, logs={"loss": 0.4, "val_loss": 0.45, "learning_rate": 5e-4})
        cb.on_train_end()
        cb.on_train_end()  # Idempotent
    finally:
        test_logger.removeHandler(handler)
        test_logger.setLevel(prev_level)

    assert cb.epochs_completed == 2
    assert cb.best_val_loss == pytest.approx(0.45)
    assert cb.final_lr == pytest.approx(5e-4)
    assert cb.final_logs["loss"] == pytest.approx(0.4)
    assert len(records) == 2
    assert "Epoch 1/2" in records[0].getMessage()
    assert "Epoch 2/2" in records[1].getMessage()


def test_format_cli_error_and_run_cli_behavior(monkeypatch, tmp_path):
    con, buf = _make_interactive_console(width=100)
    panel = format_cli_error(ToolConfigurationError("bad path"), console=con)
    assert panel is not None
    rendered = buf.getvalue()
    assert "ToolConfigurationError" in rendered
    assert "bad path" in rendered
    assert "--help" in rendered

    # run_cli catches ToolConfigurationError -> renders compact panel + SystemExit(2)
    buf.truncate(0)
    buf.seek(0)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        run_cli(
            DummyCliTool,
            argv=["--DummyCliTool.fail_mode=True", "--no-banner"],
            console=con,
        )
    assert exc_info.value.code == 2
    cli_out = buf.getvalue()
    assert "ToolConfigurationError" in cli_out
    assert "invalid dummy setting" in cli_out
    assert "Traceback (most recent call last)" not in cli_out

    # Under --log-level=DEBUG, full traceback is printed with exit code 2
    buf.truncate(0)
    buf.seek(0)
    with pytest.raises(SystemExit) as debug_exc:
        run_cli(
            DummyCliTool,
            argv=["--DummyCliTool.fail_mode=True", "--no-banner", "--log-level=DEBUG"],
            console=con,
        )
    assert debug_exc.value.code == 2
    assert "Traceback (most recent call last)" in buf.getvalue()

    # Under CTLEARN_LOG_LEVEL=DEBUG, full traceback is also printed with exit code 2
    buf.truncate(0)
    buf.seek(0)
    monkeypatch.setenv("CTLEARN_LOG_LEVEL", "DEBUG")
    with pytest.raises(SystemExit) as env_debug_exc:
        run_cli(
            DummyCliTool,
            argv=["--DummyCliTool.fail_mode=True", "--no-banner"],
            console=con,
        )
    assert env_debug_exc.value.code == 2
    assert "Traceback (most recent call last)" in buf.getvalue()
    monkeypatch.delenv("CTLEARN_LOG_LEVEL")

    # Under ctapipe.core.run_tool(..., raises=True), exception propagates directly
    with pytest.raises(ToolConfigurationError, match="invalid dummy setting"):
        run_tool(
            DummyCliTool(),
            argv=["--DummyCliTool.fail_mode=True", "--no-banner"],
            cwd=tmp_path,
            raises=True,
        )

    # Under run_cli(..., raises=True), exception propagates directly too
    with pytest.raises(ToolConfigurationError, match="invalid dummy setting"):
        run_cli(
            DummyCliTool,
            argv=["--DummyCliTool.fail_mode=True", "--no-banner"],
            console=con,
            raises=True,
        )

    # TraitError -> exit code 2; OSError / ValueError / unexpected RuntimeError -> exit code 1;
    # KeyboardInterrupt -> exit code 130.
    def _make_raising_tool(exc_type, message=None):
        class RaisingTool(DummyCliTool):
            def start(self):
                raise (exc_type() if message is None else exc_type(message))

        return RaisingTool

    buf.truncate(0)
    buf.seek(0)
    with pytest.raises(SystemExit) as trait_exc:
        run_cli(
            _make_raising_tool(TraitError, "bad trait value"),
            argv=["--no-banner"],
            console=con,
        )
    assert trait_exc.value.code == 2
    trait_out = buf.getvalue()
    assert "TraitError" in trait_out
    assert "bad trait value" in trait_out
    assert "--help" in trait_out

    for exc_cls, msg in (
        (FileNotFoundError, "missing file.h5"),
        (ValueError, "bad value"),
        (RuntimeError, "unexpected failure"),
    ):
        buf.truncate(0)
        buf.seek(0)
        with pytest.raises(SystemExit) as err_exc:
            run_cli(
                _make_raising_tool(exc_cls, msg),
                argv=["--no-banner"],
                console=con,
            )
        assert err_exc.value.code == 1
        out = buf.getvalue()
        assert exc_cls.__name__ in out
        assert msg in out
        assert "Traceback (most recent call last)" not in out

    with pytest.raises(SystemExit) as ki_exc:
        run_cli(
            _make_raising_tool(KeyboardInterrupt),
            argv=["--no-banner"],
            console=con,
        )
    assert ki_exc.value.code == 130


def test_run_cli_error_finalizes_provenance_log(monkeypatch, tmp_path):
    from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel

    monkeypatch.chdir(tmp_path)
    con, _ = _make_interactive_console(width=100)

    # 1) ToolConfigurationError in setup() writes non-empty error provenance with exit_code=2
    Provenance().clear()
    prov_file = tmp_path / "error.provenance.json"
    with pytest.raises(SystemExit) as exc_info:
        run_cli(
            DummyCliTool,
            argv=[
                "--DummyCliTool.fail_in_setup=True",
                "--no-banner",
                f"--provenance-log={prov_file}",
            ],
            console=con,
        )
    assert exc_info.value.code == 2
    assert Provenance().active_activity_names == []
    data = json.loads(prov_file.read_text())
    assert len(data) == 1
    assert data[0]["activity_name"] == "dummy-cli-tool"
    assert data[0]["status"] == "error"
    assert data[0]["exit_code"] == 2

    # 2) Unexpected RuntimeError writes exit_code=1 provenance without leaving open activity
    class RuntimeFailTool(DummyCliTool):
        def start(self):
            raise RuntimeError("boom")

    Provenance().clear()
    prov_rt = tmp_path / "runtime.provenance.json"
    with pytest.raises(SystemExit) as rt_exc:
        run_cli(
            RuntimeFailTool,
            argv=["--no-banner", f"--provenance-log={prov_rt}"],
            console=con,
        )
    assert rt_exc.value.code == 1
    assert Provenance().active_activity_names == []
    rt_data = json.loads(prov_rt.read_text())
    assert len(rt_data) == 1
    assert rt_data[0]["status"] == "error"
    assert rt_data[0]["exit_code"] == 1

    # 3) KeyboardInterrupt writes interrupted provenance with exit_code=130
    class InterruptTool(DummyCliTool):
        def start(self):
            raise KeyboardInterrupt

    Provenance().clear()
    prov_ki = tmp_path / "interrupt.provenance.json"
    with pytest.raises(SystemExit) as ki_exc:
        run_cli(
            InterruptTool,
            argv=["--no-banner", f"--provenance-log={prov_ki}"],
            console=con,
        )
    assert ki_exc.value.code == 130
    assert Provenance().active_activity_names == []
    ki_data = json.loads(prov_ki.read_text())
    assert len(ki_data) == 1
    assert ki_data[0]["status"] == "interrupted"
    assert ki_data[0]["exit_code"] == 130

    # 4) TrainCTLearnPyTorchModel failing in setup() writes provenance even when sig_dir has no files
    Provenance().clear()
    sig_dir = tmp_path / "sig"
    sig_dir.mkdir()
    missing_sig_out = tmp_path / "missing_sig_out"
    prov_train = tmp_path / "train_fail.provenance.json"
    with pytest.raises(SystemExit) as train_exc:
        run_cli(
            TrainCTLearnPyTorchModel,
            argv=[
                f"--signal={sig_dir}",
                f"--output={missing_sig_out}",
                "--reco=energy",
                f"--provenance-log={prov_train}",
            ],
            console=con,
        )
    assert train_exc.value.code == 2
    assert Provenance().active_activity_names == []
    train_data = json.loads(prov_train.read_text())
    assert len(train_data) == 1
    assert train_data[0]["activity_name"] == "ctlearn-train-pytorch-model"
    assert train_data[0]["status"] == "error"
    assert train_data[0]["exit_code"] == 2
    assert not (missing_sig_out / prov_train.name).exists()


def test_is_debug_mode_recognizes_ctapipe_flags_and_argv_none(monkeypatch):
    monkeypatch.delenv("CTAPIPE_TOOL_DEBUG", raising=False)
    monkeypatch.delenv("CTLEARN_LOG_LEVEL", raising=False)

    for argv in (
        ["-v"],
        ["--verbose"],
        ["--debug"],
        ["--log-level=DEBUG"],
        ["--log-level=10"],
        ["--log-level", "DEBUG"],
        ["--log-level", "10"],
        ["--Application.log_level=DEBUG"],
        ["--Application.log_level=10"],
        ["--Tool.log_level=10"],
    ):
        assert is_debug_mode(argv) is True, f"Expected debug mode for {argv!r}"

    for argv in (
        [],
        ["--log-level=INFO"],
        ["--log-level=30"],
        ["--log-level", "WARN"],
        ["--Application.log_level=INFO"],
        ["--", "--debug"],
    ):
        assert is_debug_mode(argv) is False, f"Unexpected debug mode for {argv!r}"

    monkeypatch.setattr(sys, "argv", ["ctlearn-train-keras-model", "--debug"])
    assert is_debug_mode(None) is True
    monkeypatch.setattr(sys, "argv", ["ctlearn-train-keras-model", "--log-level=10"])
    assert is_debug_mode(None) is True
    monkeypatch.setattr(sys, "argv", ["ctlearn-train-keras-model", "--reco=energy"])
    assert is_debug_mode(None) is False


def test_install_tool_cli_default_info_and_explicit_log_levels(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv("CTLEARN_LOG_LEVEL", raising=False)
    monkeypatch.delenv("CTLEARN_QUIET", raising=False)
    monkeypatch.chdir(tmp_path)

    # 1) Default Tool.log_level (30) must NOT silence INFO logs
    capsys.readouterr()
    assert run_tool(DummyCliTool(), argv=["--no-banner"], cwd=tmp_path) == 0
    default_err = capsys.readouterr().err
    assert "dummy milestone log" in default_err
    assert "dummy warning log" in default_err
    assert "dummy debug log" not in default_err

    # 2) Explicit --log-level=WARN / 30 suppresses INFO while keeping WARNING
    for flag_val in ("WARN", "30"):
        capsys.readouterr()
        assert (
            run_tool(
                DummyCliTool(),
                argv=["--no-banner", f"--log-level={flag_val}"],
                cwd=tmp_path,
            )
            == 0
        )
        warn_err = capsys.readouterr().err
        assert "dummy milestone log" not in warn_err
        assert "dummy warning log" in warn_err

    # 3) Explicit Application.log_level="WARNING" in cli_config suppresses INFO
    con, buf = _make_interactive_console(width=100)
    tool_cfg = DummyCliTool()
    tool_cfg.cli_config = Config({"Application": {"log_level": "WARNING"}})
    state = install_tool_cli(tool_cfg, show_banner=False, console=con)
    try:
        tool_cfg.log.info("info suppressed")
        tool_cfg.log.warning("warning shown")
    finally:
        restore_tool_cli(state)
    cfg_out = buf.getvalue()
    assert "info suppressed" not in cfg_out
    assert "warning shown" in cfg_out

    # 4) Explicit CTLEARN_LOG_LEVEL=WARNING suppresses INFO while keeping WARNING
    monkeypatch.setenv("CTLEARN_LOG_LEVEL", "WARNING")
    capsys.readouterr()
    assert run_tool(DummyCliTool(), argv=["--no-banner"], cwd=tmp_path) == 0
    env_warn_err = capsys.readouterr().err
    assert "dummy milestone log" not in env_warn_err
    assert "dummy warning log" in env_warn_err
    monkeypatch.delenv("CTLEARN_LOG_LEVEL")

    # 5) Explicit --debug enables DEBUG logs
    capsys.readouterr()
    assert run_tool(DummyCliTool(), argv=["--no-banner", "--debug"], cwd=tmp_path) == 0
    debug_err = capsys.readouterr().err
    assert "dummy debug log" in debug_err
    assert "dummy milestone log" in debug_err

    # 6) -q and --quiet silence console output, while --log-file still records INFO
    for qflag in ("-q", "--quiet"):
        log_file = tmp_path / f"tool_{qflag.strip('-')}.log"
        capsys.readouterr()
        assert (
            run_tool(
                DummyCliTool(),
                argv=[qflag, f"--log-file={log_file}"],
                cwd=tmp_path,
            )
            == 0
        )
        q_err = capsys.readouterr().err
        assert "dummy milestone log" not in q_err
        assert "dummy warning log" not in q_err
        assert DEFAULT_TITLE not in q_err
        assert "dummy milestone log" in log_file.read_text()

    # 7) CTLEARN_QUIET=1 suppresses INFO, and --no-quiet restores INFO + banner
    monkeypatch.setenv("CTLEARN_QUIET", "1")
    capsys.readouterr()
    assert run_tool(DummyCliTool(), argv=[], cwd=tmp_path) == 0
    env_quiet_err = capsys.readouterr().err
    assert "dummy milestone log" not in env_quiet_err
    assert DEFAULT_TITLE not in env_quiet_err

    BannerManager().reset()
    capsys.readouterr()
    assert run_tool(DummyCliTool(), argv=["--no-quiet"], cwd=tmp_path) == 0
    no_quiet_err = capsys.readouterr().err
    assert "dummy milestone log" in no_quiet_err
    assert DEFAULT_TITLE in no_quiet_err


def test_help_has_single_quiet_option_and_does_not_crash(capsys):
    from ctlearn.tools.keras.train_model import TrainCTLearnKerasModel
    from ctlearn.tools.predict_mono_model import MonoPredictCTLearnModel
    from ctlearn.tools.predict_stereo_model import StereoPredictCTLearnModel
    from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel

    for tool_cls in (
        DummyCliTool,
        TrainCTLearnKerasModel,
        TrainCTLearnPyTorchModel,
        MonoPredictCTLearnModel,
        StereoPredictCTLearnModel,
        LST1PredictionTool,
    ):
        capsys.readouterr()
        with pytest.raises(SystemExit) as help_exc:
            run_cli(tool_cls, argv=["--help"])
        assert help_exc.value.code == 0
        help_out = capsys.readouterr().out
        assert help_out.count("--quiet") == 1, tool_cls.__name__
        assert help_out.count("--no-quiet") == 1, tool_cls.__name__
        assert "-q, --quiet" in help_out
        assert "Disable console logging." not in help_out


def test_no_banner_printed_on_failed_setup(monkeypatch, tmp_path, capsys):
    from ctlearn.tools.pytorch.train_model import TrainCTLearnPyTorchModel

    monkeypatch.delenv("CTLEARN_QUIET", raising=False)
    monkeypatch.chdir(tmp_path)
    con, buf = _make_interactive_console(width=100)

    # 1) DummyCliTool failing in setup() prints error panel WITHOUT banner
    BannerManager().reset()
    capsys.readouterr()
    with pytest.raises(SystemExit) as setup_exc:
        run_cli(
            DummyCliTool,
            argv=["--DummyCliTool.fail_in_setup=True"],
            console=con,
        )
    assert setup_exc.value.code == 2
    assert DEFAULT_TITLE not in capsys.readouterr().err
    assert "ToolConfigurationError" in buf.getvalue()
    assert DEFAULT_TITLE not in buf.getvalue()
    assert "====^====" not in buf.getvalue()

    # 2) TrainCTLearnPyTorchModel failing in setup() prints error panel WITHOUT banner
    sig_dir = tmp_path / "sig"
    sig_dir.mkdir()
    new_out = tmp_path / "out_missing_sig"
    buf.truncate(0)
    buf.seek(0)
    BannerManager().reset()
    capsys.readouterr()
    with pytest.raises(SystemExit) as train_exc:
        run_cli(
            TrainCTLearnPyTorchModel,
            argv=[
                f"--signal={sig_dir}",
                f"--output={new_out}",
                "--reco=energy",
            ],
            console=con,
        )
    assert train_exc.value.code == 2
    assert DEFAULT_TITLE not in capsys.readouterr().err
    assert "ToolConfigurationError" in buf.getvalue()
    assert "No signal files found" in buf.getvalue()
    assert DEFAULT_TITLE not in buf.getvalue()

    # 3) Valid run after setup() succeeds DOES print the banner before start()
    BannerManager().reset()
    capsys.readouterr()
    with pytest.raises(SystemExit) as ok_exc:
        run_cli(DummyCliTool, argv=[], console=con)
    assert ok_exc.value.code == 0
    ok_err = capsys.readouterr().err
    assert DEFAULT_TITLE in ok_err
    assert "dummy milestone log" in ok_err
    assert ok_err.index(DEFAULT_TITLE) < ok_err.index("dummy milestone log")


def test_tool_cli_flags_no_quiet_overrides_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CTLEARN_QUIET", "1")
    monkeypatch.chdir(tmp_path)

    # Without --no-quiet, CTLEARN_QUIET=1 suppresses banner and summary
    tool_quiet = DummyCliTool()
    assert run_tool(tool_quiet, argv=[], raises=True) == 0

    # With --no-quiet, interactive banner/summary are re-enabled inside run
    seen_quiet_in_start: list[bool] = []

    class InspectQuietTool(DummyCliTool):
        def start(self):
            seen_quiet_in_start.append(is_quiet())

    assert (
        run_tool(InspectQuietTool(), argv=["--no-quiet", "--no-banner"], raises=True)
        == 0
    )
    assert seen_quiet_in_start == [False]
    # And restored after run!
    assert is_quiet() is True


def test_lst1_prediction_tool_quiet_and_rich_end_to_end(
    tmp_path, ctlearn_trained_dl1_mono_models, mock_lst1_dl1_file, capsys
):
    framework = "PyTorch"
    ext = MODEL_FILE_FORMATS[framework]
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for task in ("type", "energy", "cameradirection"):
        shutil.copy(
            ctlearn_trained_dl1_mono_models[f"{framework}_LST_{task}"],
            model_dir / f"model_{task}.{ext}",
        )

    base_argv = [
        f"--input_url={mock_lst1_dl1_file}",
        "--LST1PredictionTool.batch_size=2",
        "--LST1PredictionTool.channels=cleaned_image",
        "--LST1PredictionTool.channels=cleaned_relative_peak_time",
        "--LST1PredictionTool.image_mapper_type=BilinearMapper",
        f"--type_model={model_dir / f'model_type.{ext}'}",
        f"--energy_model={model_dir / f'model_energy.{ext}'}",
        f"--cameradirection_model={model_dir / f'model_cameradirection.{ext}'}",
        "--overwrite",
    ]

    # 1) --quiet suppresses banner, summary panel, and console logs
    capsys.readouterr()
    quiet_out: Path = tmp_path / "quiet.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[*base_argv, f"--output={quiet_out}", "--quiet"],
            cwd=tmp_path,
        )
        == 0
    )
    assert quiet_out.exists()
    captured_quiet = capsys.readouterr()
    assert captured_quiet.out == ""
    assert "LST-1 Prediction Summary" not in captured_quiet.err
    assert DEFAULT_TITLE not in captured_quiet.err

    # 2) Rich enabled: prints banner, milestone INFO, summary panel; moves per-table spam to DEBUG
    BannerManager().reset()
    rich_out: Path = tmp_path / "rich.dl2.h5"
    assert (
        run_tool(
            LST1PredictionTool(),
            argv=[*base_argv, f"--output={rich_out}"],
            cwd=tmp_path,
        )
        == 0
    )
    assert rich_out.exists()
    captured_rich = capsys.readouterr()
    assert captured_rich.out == ""
    assert DEFAULT_TITLE in captured_rich.err
    assert "LST-1 Prediction Summary" in captured_rich.err
    assert "ev/s" in captured_rich.err
    assert "DL2 prediction data was stored" not in captured_rich.err
