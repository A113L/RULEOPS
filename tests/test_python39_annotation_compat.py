"""Keep PEP 604 annotations importable on the project's Python 3.9 baseline."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _annotation_nodes(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.annotation is not None:
                    yield arg.annotation
            if node.args.vararg and node.args.vararg.annotation is not None:
                yield node.args.vararg.annotation
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                yield node.args.kwarg.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def _uses_pep604_union(annotation):
    return any(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)
        for node in ast.walk(annotation)
    )


def test_pep604_annotations_are_postponed_for_python39():
    offenders = []
    for path in ROOT.rglob("*.py"):
        if any(part in {".git", ".venv", "venv", "__pycache__"} for part in path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if not any(_uses_pep604_union(annotation) for annotation in _annotation_nodes(tree)):
            continue
        has_future_annotations = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body[:5]
        )
        if not has_future_annotations:
            offenders.append(str(path.relative_to(ROOT)))

    assert offenders == [], (
        "PEP 604 union annotations must use 'from __future__ import annotations' "
        "to keep the Python 3.9 baseline importable: " + ", ".join(offenders)
    )
