"""Loguru setup. Call setup() once at startup, then use `logger` anywhere.

    from logger import logger, setup

    setup()
    logger.warning_low("minor hiccup")
    logger.warning_recovery("plan b failed")

    with logger.contextualize(run_id="abc123"):
        logger.info("run_id is stored under record.extra in the JSON files")

Set LOG_DIAGNOSE=1 to include variable values in tracebacks (development only,
as it can leak secrets).
"""

import inspect
import logging
import os
import sys
import threading
from functools import partialmethod
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from loguru import logger

NOISY_LOGGERS = [
    "sqlalchemy.engine",
    "sqlalchemy.dialects",
    "sqlalchemy.pool",
    "sqlalchemy.orm",
    "httpcore",
    "httpx",
    "apscheduler",
    "h5py",
    "pylast",
    "spotipy",
    "musicbrainz",
    "spotdl",
    "huggingface",
    "urllib3.connectionpool",
]

__all__ = ["logger", "setup"]

CUSTOM_LEVELS = {
    "WARNING_LOW": (27, "<yellow>"),
    "WARNING_RECOVERY": (35, "<magenta><bold>"),
}

for _name, (_no, _color) in CUSTOM_LEVELS.items():
    try:
        logger.level(_name)
    except ValueError:
        logger.level(_name, no=_no, color=_color)
    setattr(type(logger), _name.lower(), partialmethod(type(logger).log, _name))


class InterceptHandler(logging.Handler):
    """Route stdlib `logging` records into loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = inspect.currentframe(), 0
        while frame:
            filename = frame.f_code.co_filename
            is_logging = filename == logging.__file__
            is_frozen = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_frozen):
                break
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def _excepthook(exc_type, exc_value, exc_traceback) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.opt(exception=(exc_type, exc_value, exc_traceback)).critical("Uncaught exception")


def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
    if issubclass(args.exc_type, SystemExit):
        return
    name = args.thread.name if args.thread else "unknown"
    logger.opt(exception=(args.exc_type, args.exc_value, args.exc_traceback)).critical(
        "Uncaught exception in thread {}", name
    )


def setup(
    log_level: str = "INFO",
    log_dir: str | None = None,
) -> None:
    """Configure all sinks. Safe to call more than once.

    log_dir defaults to os.environ["LOGGING_DIR"], read at call time.
    """
    directory = Path(os.environ["LOGGING_DIR"] if log_dir is None else log_dir)
    min_no = logger.level(log_level.upper()).no
    error_no = logger.level("ERROR").no
    diagnose = os.environ.get("LOG_DIAGNOSE") == "1"

    logger.remove()

    logger.add(
        sys.stdout,
        level=min_no,
        filter=lambda record: record["level"].no < error_no,
        diagnose=diagnose,
    )
    logger.add(sys.stderr, level=max(min_no, error_no), diagnose=diagnose)

    file_options = {
        "serialize": True,
        "rotation": "00:00",
        "compression": "gz",
        "enqueue": True,
        "diagnose": diagnose,
        "encoding": "utf-8",
    }
    logger.add(
        directory / "app.log",
        level=min_no,
        retention="14 days",
        **file_options,
    )
    logger.add(
        directory / "error.log",
        level=max(min_no, error_no),
        retention="90 days",
        **file_options,
    )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    sys.excepthook = _excepthook
    threading.excepthook = _threading_excepthook
