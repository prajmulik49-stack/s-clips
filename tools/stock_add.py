"""Add YOUR OWN footage for a word:  python tools/stock_add.py <word_id> <video file> [--author NAME]
Picks the best-motion 2.6 s window, pre-cuts it to 1080p/30 fps, stores it under assets/stock/<word_id>/ and marks it
approved in catalog/words.yaml (you are the reviewer). Example: python tools/stock_add.py i_igloo C:/clips/igloo.mp4"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

from engine.config import ROOT
from engine.stock import library


def main(word_id: str, src: str, author: str = "own footage") -> None:
    srcp = Path(src)
    wp = ROOT / "catalog/words.yaml"
    data = yaml.safe_load(wp.read_text("utf-8"))
    w = next(x for x in data["words"] if x["id"] == word_id)
    raw = ROOT / "assets/stock" / word_id / "raw" / f"own_{srcp.stem}{srcp.suffix}"
    raw.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(srcp, raw)
    start, score, dur = library.best_window(raw)
    cutp = ROOT / "assets/stock" / word_id / f"own_{srcp.stem}_cut.mp4"
    library.cut(raw, start, cutp)
    w.setdefault("stock_clips", []).append({
        "path": str(cutp.relative_to(ROOT)).replace("\\", "/"), "src": "own", "id": f"own_{srcp.stem}",
        "start": round(start, 2), "score": round(score, 3), "approved": True, "author": author, "page_url": "",
        "duration": round(dur, 1), "review": "human"})
    wp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    library.write_credits(data)
    print(f"added {cutp} (window starts at {start:.1f}s) to {word_id}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "own footage")
