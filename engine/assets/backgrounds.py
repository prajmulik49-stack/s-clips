"""Driver: render all catalog background plates via Blender (resumable)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from engine.config import ROOT, cfg, rel
from engine.models import load_backgrounds


def build_backgrounds(engine: str = "eevee", samples: int = 32, force: bool = False,
                      log=print) -> int:
    bgs = load_backgrounds(rel("catalog/backgrounds.yaml"))
    out = rel(cfg()["paths"]["assets"]) / "backgrounds"
    out.mkdir(parents=True, exist_ok=True)
    todo = [b for b in bgs.backgrounds if force or not (out / f"{b.id}.png").exists()]
    if not todo:
        log("[backgrounds] all plates present")
        return 0
    jf = out / "_catalog.json"
    jf.write_text(json.dumps({"backgrounds": [b.model_dump() for b in todo]}), encoding="utf-8")
    cmd = [cfg()["paths"]["blender"], "-b", "--factory-startup", "-P",
           str(ROOT / "blender/render_backgrounds.py"), "--", "--catalog", str(jf.resolve()),
           "--out", str(out.resolve()), "--engine", engine, "--samples", str(samples)]
    if force:
        cmd.append("--force")
    r = subprocess.run(cmd, capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("[abc]"):
            log("  " + ln)
    if r.returncode:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-800:])
    return len(todo)


def plate_path(bg_id: str) -> Path:
    return rel(cfg()["paths"]["assets"]) / "backgrounds" / f"{bg_id}.png"
