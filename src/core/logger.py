import logging
from logging.handlers import RotatingFileHandler

from config.config import LOGS


def get_logger():
    logger = logging.getLogger("smartlabel")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            LOGS / "smartlabel.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s.%(msecs)03d [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(handler)
    return logger
