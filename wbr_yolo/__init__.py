"""WBR-YOLO modules and Ultralytics registration."""

from .register import register_wbr
from .wbr import WBR

register_wbr()

__all__ = ["WBR", "register_wbr"]
