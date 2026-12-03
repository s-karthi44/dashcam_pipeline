"""Logging helpers for pipeline stages."""

import logging
import sys


def get_logger(name: str = "dashcam_pipeline", level: int = logging.INFO) -> logging.Logger:
    """Return a configured stream logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
