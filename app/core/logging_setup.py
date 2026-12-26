# -*- coding: utf-8 -*-
"""File logging for the packaged app.

Why this module exists (v1.22.3): the app ships as a *windowed* PyInstaller
exe, where ``sys.stdout`` is ``None``. Every ``print()`` in the worker
threads therefore vanished, so a user report of "this image didn't get
censored" arrived with zero evidence -- no traceback, no file list, nothing
to reproduce from.

``setup_logging`` is called once from ``app.main`` before anything else can
fail, and keeps a small rotating file next to the config (``app.log``,
~1MB x 3). Errors use ``log.exception`` so the traceback is captured.

Nothing here imports Qt or the app config, so it is safe to import from any
layer (``core.config`` uses it too, and a failed config write must not
depend on the config module having loaded successfully).
"""
from __future__ import annotations

import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOGGER_NAME = "unified_image_tool"
_LOG_FILE: Path | None = None
_CONFIGURED = False

_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"


def log_path() -> Path | None:
    """Path of the active log file, or None when logging is not set up."""
    return _LOG_FILE


def setup_logging(config_dir, filename: str = "app.log",
                  level: int = logging.INFO,
                  max_bytes: int = 1_000_000,
                  backup_count: int = 3) -> Path | None:
    """Install a rotating file handler under ``config_dir``.

    Returns the log path, or None when the directory/file cannot be written
    (a read-only install location must not stop the app from starting).
    Idempotent: a second call is ignored.
    """
    global _LOG_FILE, _CONFIGURED
    if _CONFIGURED:
        return _LOG_FILE
    _CONFIGURED = True

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    try:
        directory = Path(config_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / filename
        handler = RotatingFileHandler(
            target, maxBytes=max_bytes, backupCount=backup_count,
            encoding="utf-8", delay=False,
        )
    except Exception:
        # No log file available: keep the app usable, just without evidence.
        return None

    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    _LOG_FILE = target

    # Uncaught exceptions in the GUI thread or in a worker must land in the
    # file; in a windowed build nobody sees the default stderr output.
    def _hook(exc_type, exc_value, exc_tb):
        logger.critical("未捕获的异常", exc_info=(exc_type, exc_value, exc_tb))

    def _thread_hook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        logger.critical(
            "线程 %s 未捕获的异常",
            getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook

    logger.info("日志已启用: %s", target)
    return target


def get_logger(name: str = "") -> logging.Logger:
    """Child logger of the app logger (``get_logger(__name__)``)."""
    base = logging.getLogger(_LOGGER_NAME)
    return base.getChild(name) if name else base
