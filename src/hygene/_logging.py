"""Logging setup for the hyGENE convergence analysis module.

Configures a file handler that writes to ``hygene.log`` inside the output
directory and a console handler that prints INFO+ messages to stdout.
"""

import logging
from pathlib import Path

_LOGGER_NAME = "hygene"
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_FILE_HANDLER_ATTR = "_hygene_file_handler"


def setup_logging(output_dir: Path) -> None:
    """Configure hyGENE logging with file and console handlers.

    Safe to call multiple times — replaces the previous file handler if the
    output directory changes, and only adds the console handler once.

    Args:
        output_dir: Directory where ``hygene.log`` will be written.
    """
    root = logging.getLogger(_LOGGER_NAME)
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    # File handler — replace if output_dir changed.
    old_fh = getattr(root, _FILE_HANDLER_ATTR, None)
    if old_fh is not None:
        root.removeHandler(old_fh)

    output_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(output_dir / "hygene.log", mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    root.addHandler(fh)
    setattr(root, _FILE_HANDLER_ATTR, fh)

    # Console handler — add only once.
    if not any(
        isinstance(h, logging.StreamHandler)
        for h in root.handlers
        if not isinstance(h, logging.FileHandler)
    ):
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        root.addHandler(ch)
