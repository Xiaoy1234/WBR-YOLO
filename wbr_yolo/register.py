"""Register manuscript modules as Ultralytics YAML base modules."""

from __future__ import annotations

import ast
import inspect

from .mca import MCA
from .wbr import WBR


_REGISTERED = False


def register_wbr() -> None:
    """Install WBR and the V08 comparator into Ultralytics 8.4.37's parser."""
    global _REGISTERED
    if _REGISTERED:
        return

    import ultralytics.nn.tasks as tasks

    tasks.WBR = WBR
    tasks.MCA = MCA
    source_path = inspect.getsourcefile(tasks)
    if source_path is None:
        raise RuntimeError("Unable to locate ultralytics.nn.tasks source")
    source = open(source_path, encoding="utf-8").read()
    parse_source = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "parse_model":
            parse_source = ast.get_source_segment(source, node)
            break
    if parse_source is None:
        raise RuntimeError("Unable to locate Ultralytics parse_model")

    anchor = "base_modules = frozenset(\n        {\n            Classify,"
    replacement = (
        "base_modules = frozenset(\n        {\n"
        "            WBR,\n            MCA,\n            Classify,"
    )
    if anchor not in parse_source:
        raise RuntimeError(
            "Ultralytics parse_model layout has changed; use ultralytics==8.4.37"
        )

    namespace = vars(tasks)
    namespace["WBR"] = WBR
    namespace["MCA"] = MCA
    exec(parse_source.replace(anchor, replacement), namespace)
    _REGISTERED = True
