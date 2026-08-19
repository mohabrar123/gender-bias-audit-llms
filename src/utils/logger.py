"""
src/utils/logger.py
===================
Centralised logging configuration for the Gender Exclusion Audit project.

Every module calls:
    from src.utils.logger import get_logger
    log = get_logger(__name__)

Logs go to both:
  • Console  (INFO and above, coloured)
  • File     (DEBUG and above, plain text) → logs/audit.log
"""

import logging
import sys
from pathlib import Path

# Project root is three levels up from this file
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_LOG_FILE = _PROJECT_ROOT / "logs" / "audit.log"
_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# ── Colour formatter for console output ──────────────────────────────────────
try:
    from colorama import Fore, Style, init as _cinit
    _cinit(autoreset=True)
    _COLOURS = {
        "DEBUG":    Fore.CYAN,
        "INFO":     Fore.GREEN,
        "WARNING":  Fore.YELLOW,
        "ERROR":    Fore.RED    + Style.BRIGHT,
        "CRITICAL": Fore.RED    + Style.BRIGHT,
    }
    _RESET = Style.RESET_ALL
except ImportError:
    _COLOURS = {}
    _RESET = ""


class _ColourFormatter(logging.Formatter):
    FMT = "%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s"
    DATEFMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelname, "")
        msg = super().format(record)
        return f"{colour}{msg}{_RESET}" if colour else msg


_PLAIN_FMT = logging.Formatter(
    fmt="%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ── Module-level flag so handlers are only added once ────────────────────────
_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console handler — INFO+
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(_ColourFormatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s",
        datefmt="%H:%M:%S",
    ))
    root.addHandler(ch)

    # File handler — DEBUG+
    fh = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_PLAIN_FMT)
    root.addHandler(fh)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, configuring root handlers on first call."""
    _configure_root()
    return logging.getLogger(name)
