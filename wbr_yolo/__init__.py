"""WBR-YOLO modules and Ultralytics registration."""

from .mca import MCA
from .legacy import install_legacy_aliases
from .register import register_wbr
from .wbr import WBR

install_legacy_aliases()
register_wbr()

__all__ = ["MCA", "WBR", "install_legacy_aliases", "register_wbr"]
