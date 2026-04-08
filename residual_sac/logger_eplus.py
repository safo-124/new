import logging
import sys


def _setup_eplus_logger(name: str = "residual_sac",
                        log_file: str | None = "residual_sac.log",
                        level: int = logging.DEBUG) -> logging.Logger:
    _logger = logging.getLogger(name)
    _logger.setLevel(level)
    if _logger.handlers:
        return _logger
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    _logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        _logger.addHandler(fh)
    return _logger


logger = _setup_eplus_logger()
