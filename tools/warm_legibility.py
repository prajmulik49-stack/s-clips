"""Fill the OCR legibility cache (.cache/legibility.json) for A-Z / a-z across every font, so the first video never waits on tesseract.

    PYTHONPATH=. python tools/warm_legibility.py
"""
from __future__ import annotations

import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.geom.legibility import legible_fonts  # noqa: E402


def main() -> None:
    t = time.time()
    for ch in string.ascii_uppercase + string.ascii_lowercase:
        n = len(legible_fonts(ch))
        print(f"{ch}: {n} legible fonts ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
