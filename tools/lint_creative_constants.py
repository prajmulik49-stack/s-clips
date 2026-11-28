"""No-creative-constants lint (spec v3 section 0): AST scan of ``engine/creative/**`` and ``catalog/grammars/**``.

Flags numeric literals and ``#rrggbb`` colour strings unless they are
  * inside a ``P(...)`` / ``P.hue(...)`` / ``P.flag(...)`` call (a sampled, logged, range-declared parameter), or
  * one of a handful of structural values: 0, 1, 2, 3, 0.5 (axes, halves, vector sizes) and their negatives.
Tessellation resolutions, π and similar structural numbers live in ``engine/core/consts.py`` and are imported by name.

    python tools/lint_creative_constants.py [paths...]      exit code 1 on any violation
"""
from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = ("engine/creative", "catalog/grammars")
ALLOWED = {0, 1, 2, 3, 0.5}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


@dataclass
class Violation:
    file: str
    line: int
    what: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: creative constant {self.what} - wrap it in P((lo, hi), 'name')"


def _is_p_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Name):
        return f.id == "P"
    return isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "P"


class _Scan(ast.NodeVisitor):
    def __init__(self, fname: str):
        self.fname, self.out, self.depth = fname, [], 0

    def visit_Call(self, node: ast.Call) -> None:
        if _is_p_call(node):
            return                                                   # everything inside P(...) is a declared parameter
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        v = node.value
        if isinstance(v, bool) or v is None or isinstance(v, bytes):
            return
        if isinstance(v, (int, float)):
            if abs(v) not in ALLOWED:
                self.out.append(Violation(self.fname, node.lineno, repr(v)))
        elif isinstance(v, str) and HEX.match(v):
            self.out.append(Violation(self.fname, node.lineno, repr(v)))

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:                # f-string format specs are not constants
        for v in node.values:
            if isinstance(v, ast.FormattedValue):
                self.visit(v.value)


def scan_file(path: Path) -> list[Violation]:
    tree = ast.parse(path.read_text("utf-8"), filename=str(path))
    s = _Scan(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    # docstrings are strings (never numeric), annotations contain no numbers: a plain visit is enough
    s.visit(tree)
    return s.out


def scan(paths: list[Path] | None = None) -> list[Violation]:
    files: list[Path] = []
    for p in paths or [ROOT / d for d in DEFAULT_DIRS]:
        p = Path(p)
        files += sorted(p.rglob("*.py")) if p.is_dir() else [p]
    out: list[Violation] = []
    for f in files:
        out += scan_file(f)
    return out


def main() -> int:
    paths = [Path(a) for a in sys.argv[1:]] or None
    v = scan(paths)
    for x in v[:200]:
        print(x)
    print(f"{len(v)} violation(s)" if v else "creative-constants lint: clean")
    return 1 if v else 0


if __name__ == "__main__":
    raise SystemExit(main())
