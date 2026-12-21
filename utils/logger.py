"""Application-wide logging setup.

Usage::

    from utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Something happened: %s", detail)

The log level can be changed with the ``MOVIE_APP_LOG_LEVEL`` environment
variable (DEBUG, INFO, WARNING, ERROR). The default is INFO.
"""

from __future__ import annotations

import logging
import os
import sys

ROOT_NAME = "movie_app"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _configure_root() -> logging.Logger:
    """Create the shared application logger once and return it."""
    root = logging.getLogger(ROOT_NAME)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        root.addHandler(handler)
    level_name = os.environ.get("MOVIE_APP_LOG_LEVEL", "INFO").upper()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a logger that belongs to the application's logger tree.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger`.
    """
    _configure_root()
    return logging.getLogger(f"{ROOT_NAME}.{name.removeprefix('utils.')}")
