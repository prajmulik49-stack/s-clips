"""Find extra stock for words that have no approved clip: wider queries, skips every clip already reviewed.
New clips are stored approved=false (review: pending) until a human/reviewer looks at them."""
from __future__ import annotations

import subprocess
import sys

import yaml

from engine.config import ROOT
from engine.stock import clients, library

QUERIES = {
    "i_igloo": ["igloo", "snow igloo", "igloo winter arctic", "ice house snow"],
    "o_octopus": ["octopus", "octopus underwater", "octopus swimming", "octopus tentacles"],
    "q_quilt": ["quilt", "patchwork quilt", "quilting sewing", "quilt blanket"],
    "u_unicorn": ["unicorn", "unicorn toy", "rainbow unicorn", "unicorn figurine"],
    "z_zipper": ["zipper", "zipper close up", "zip jacket", "zipper bag"],
}


def main(ids: list[str]) -> None:
    wp = ROOT / "catalog/words.yaml"
    data = yaml.safe_load(wp.read_text("utf-8"))
    for wid in ids:
        w = next(x for x in data["words"] if x["id"] == wid)
        known = {str(c["id"]) for c in w.get("stock_clips", [])}
        cands = []
        for q in QUERIES[wid]:
            for fn in (clients.pexels, clients.pixabay):
                try:
                    cands += [c for c in fn(q, 10) if str(c.id) not in known]
                except Exception as e:  # noqa: BLE001
                    print(f"  ! {fn.__name__} '{q}': {type(e).__name__}")
        chosen = library.pick(w["word"], w["category"], cands, 4)
        print(f"[{wid}] {len(cands)} new candidates -> {len(chosen)} chosen "
              f"({[('M' if c.matched else '-') + c.src + c.id for c in chosen]})")
        for c in chosen:
            raw = ROOT / "assets/stock" / wid / "raw" / f"{c.src}_{c.id}.mp4"
            try:
                clients.download(c, raw)
                start, score, dur = library.best_window(raw)
                cutp = ROOT / "assets/stock" / wid / f"{c.src}_{c.id}_cut.mp4"
                library.cut(raw, start, cutp)
            except (subprocess.CalledProcessError, Exception) as e:  # noqa: BLE001
                print(f"  ! {c.src}:{c.id} failed: {type(e).__name__}")
                continue
            w.setdefault("stock_clips", []).append({
                "path": str(cutp.relative_to(ROOT)).replace("\\", "/"), "src": c.src, "id": str(c.id),
                "start": round(start, 2), "score": round(score, 3), "approved": False, "author": c.author,
                "page_url": c.page, "duration": round(dur, 1), "review": "pending",
                "matched": bool(c.matched), "tags": (c.tags or "")[:120]})
            print(f"  + {c.src}:{c.id} matched={c.matched} tags={(c.tags or '')[:70]!r}")
    wp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or list(QUERIES))
