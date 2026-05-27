"""Structured logging setup: console + rotating file handler.

We log to a per-run file so that resuming a run keeps a contiguous log.
"""
from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from .config import LoggingConfig

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
)


def setup_logging(cfg: LoggingConfig, run_name: str) -> Path:
    """Initialize root logger. Returns the path to the log file."""
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.log_dir / f"{run_name}.log"

    root = logging.getLogger()
    # Clear any pre-existing handlers (important if called twice in tests)
    for h in list(root.handlers):
        root.removeHandler(h)

    root.setLevel(getattr(logging, cfg.level.upper(), logging.INFO))
    formatter = logging.Formatter(_LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=cfg.file_max_bytes,
        backupCount=cfg.backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Silence noisy third-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    return log_path
