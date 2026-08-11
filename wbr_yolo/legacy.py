"""Non-shadowing aliases for loading archived experiment checkpoints.

The source experiment tree stored custom modules under ``nmv_ext`` and
``nmv.modules``.  Those implementation-only names are absent from the public
package, but PyTorch needs them while unpickling full-model checkpoints.  Importing
``wbr_yolo`` installs the aliases below only when the corresponding module cannot
already be imported, so an available source implementation always takes precedence.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Mapping
from importlib.machinery import PathFinder

from .attention import EMA
from .mca import MCA, _CoordinateAttention
from .wbr import WBR, _AxialCrossAttention, _AxialGate


class FSCA(WBR):
    """Pickle-compatible name for the archived implementation now called WBR."""

    def __init__(
        self,
        c1: int,
        c2: int,
        r: int = 8,
        mode: str = "full",
    ) -> None:
        super().__init__(c1, c2, reduction=r, mode=mode)
        self.c = self.channels

    def __setstate__(self, state: Mapping[str, object]) -> None:
        """Accept either the archived ``c`` or public ``channels`` attribute."""
        super().__setstate__(state)
        if "channels" not in self.__dict__ and "c" in self.__dict__:
            self.channels = self.__dict__["c"]
        if "c" not in self.__dict__ and "channels" in self.__dict__:
            self.c = self.__dict__["channels"]


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return True
    # ``importlib.util.find_spec`` imports parent packages for dotted names.  Walk
    # their search locations directly instead so this availability check cannot
    # execute an archived package merely by importing the public one.
    search_path = None
    qualified = []
    for component in name.split("."):
        qualified.append(component)
        spec = PathFinder.find_spec(".".join(qualified), search_path)
        if spec is None:
            return False
        search_path = spec.submodule_search_locations
    return True


def _ensure_package(name: str) -> types.ModuleType:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    try:
        imported = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name and not name.startswith(f"{exc.name}."):
            raise
    else:
        return imported

    package = types.ModuleType(name)
    package.__package__ = name
    package.__path__ = []
    sys.modules[name] = package
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = _ensure_package(parent_name)
        if not hasattr(parent, child_name):
            setattr(parent, child_name, package)
    return package


def _install_module(name: str, attributes: Mapping[str, object]) -> bool:
    if name in sys.modules:
        return False
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = _ensure_package(parent_name)
    else:
        parent = None
        child_name = ""

    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    module.__dict__.update(attributes)
    module.__all__ = [key for key in attributes if not key.startswith("_")]
    sys.modules[name] = module
    if parent is not None and not hasattr(parent, child_name):
        setattr(parent, child_name, module)
    return True


def install_legacy_aliases() -> tuple[str, ...]:
    """Install aliases needed by archived checkpoints without shadowing real modules."""
    aliases = {
        "nmv_ext": {
            "FSCA": FSCA,
            "_AxialCrossAttn": _AxialCrossAttention,
            "_AxialGate": _AxialGate,
        },
        "nmv.modules.mca": {
            "MCA": MCA,
            "_CoordAtt": _CoordinateAttention,
        },
        "nmv.modules.attention": {"EMA": EMA},
    }
    unavailable = {
        name: not _module_available(name)
        for name in aliases
    }
    installed = []
    for name, attributes in aliases.items():
        if unavailable[name] and _install_module(name, attributes):
            installed.append(name)
    return tuple(installed)


__all__ = ["FSCA", "install_legacy_aliases"]
