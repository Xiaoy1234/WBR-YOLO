"""Register WBR as an Ultralytics YAML base module."""

from __future__ import annotations

import ast
import inspect

from .wbr import WBR


_REGISTERED = False


def register_wbr() -> None:
    """Install WBR into Ultralytics 8.4.37's model parser."""
    global _REGISTERED
    if _REGISTERED:
        return

    import ultralytics.nn.tasks as tasks

    tasks.WBR = WBR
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
    replacement = "base_modules = frozenset(\n        {\n            WBR,\n            Classify,"
    if anchor not in parse_source:
        raise RuntimeError(
            "Ultralytics parse_model layout has changed; use ultralytics==8.4.37"
        )

    namespace = vars(tasks)
    namespace["WBR"] = WBR
    exec(parse_source.replace(anchor, replacement), namespace)
    _REGISTERED = True
