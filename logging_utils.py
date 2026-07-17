"""Structured logging for the Mini GPT-2 project (Phase 2).

Provides a single project logger (``"minigpt"``) with:

* timestamped, level-tagged console output
* optional ANSI color when the console supports it (auto-disabled when output
  is redirected to a file/pipe, so captured logs stay clean)
* an optional plain-text file handler (never colored) for ``logs/``

This is pure engineering scaffolding -- it changes *how* progress is reported,
never the training numerics. The metric values logged are identical to what the
notebook printed; only timestamps/formatting are added.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

LOGGER_NAME = "minigpt"

# ANSI color codes keyed by log level.
_LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",     # cyan
    logging.INFO: "\033[32m",      # green
    logging.WARNING: "\033[33m",   # yellow
    logging.ERROR: "\033[31m",     # red
    logging.CRITICAL: "\033[1;31m",  # bold red
}
_RESET = "\033[0m"
_DIM = "\033[2m"


def _enable_windows_vt() -> bool:
    """Try to enable ANSI/VT processing on a Windows console. Returns success."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def _supports_color(stream) -> bool:
    """Whether ``stream`` is an interactive terminal that can render ANSI."""
    if os.environ.get("NO_COLOR"):
        return False
    if not hasattr(stream, "isatty") or not stream.isatty():
        return False
    if os.name == "nt":
        return _enable_windows_vt()
    return True


class _ColorFormatter(logging.Formatter):
    """Formatter that optionally colorizes the level name and timestamp."""

    def __init__(self, use_color: bool) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        if not self.use_color:
            return super().format(record)
        color = _LEVEL_COLORS.get(record.levelno, "")
        asctime = self.formatTime(record, self.datefmt)
        level = f"{color}{record.levelname:-7s}{_RESET}"
        msg = record.getMessage()
        return f"{_DIM}{asctime}{_RESET} | {level} | {msg}"


def setup_logging(
    log_file: Optional[str | Path] = None,
    level: int = logging.INFO,
    use_color: Optional[bool] = None,
) -> logging.Logger:
    """Configure and return the project logger.

    Safe to call more than once: existing handlers are cleared first so repeated
    entry-point invocations don't duplicate log lines.

    Args:
        log_file: If given, also write plain-text logs here (parent dirs created).
        level: Minimum level for both handlers.
        use_color: Force color on/off. ``None`` auto-detects from the console.

    Returns:
        The configured ``"minigpt"`` logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    if use_color is None:
        use_color = _supports_color(sys.stdout)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(level)
    console.setFormatter(_ColorFormatter(use_color=use_color))
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(_ColorFormatter(use_color=False))
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    """Return the project logger (configured by :func:`setup_logging`)."""
    return logging.getLogger(LOGGER_NAME)
