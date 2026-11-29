"""Helper: rewrite the float literals the no-constants lint flags into sampled ranges, P((v*0.88, v*1.12), "kLINE_COL"), so a design
value written as a plain number becomes a real +-12 % parameter (logged, varying per build). Integers are reported, not rewritten.

    python tools/auto_param.py catalog/grammars/reptile.py [...]
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.lint_creative_constants import ALLOWED, _Scan  # noqa: E402


class _Collect(_Scan):
    def __init__(self, fname: str):
        super().__init__(fname)
        self.nodes: list[ast.Constant] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        v = node.value
        if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) not in ALLOWED:
            self.nodes.append(node)


def fix(path: Path) -> int:
    src = path.read_text("utf-8")
    tree = ast.parse(src)
    c = _Collect(str(path))
    c.visit(tree)
    lines = src.split("\n")
    n = 0
    for node in sorted(c.nodes, key=lambda x: (x.lineno, x.col_offset), reverse=True):
        v = node.value
        if isinstance(v, int):
            print(f"{path}:{node.lineno}: integer {v} left for manual fix")
            continue
        lo, hi = sorted((v * 0.88, v * 1.12))
        rep = f'P(({lo:.4g}, {hi:.4g}), "k{node.lineno}c{node.col_offset}")'
        line = lines[node.lineno - 1]
        lines[node.lineno - 1] = line[:node.col_offset] + rep + line[node.end_col_offset:]
        n += 1
    path.write_text("\n".join(lines), encoding="utf-8")
    return n


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, fix(Path(p)), "literals converted")
