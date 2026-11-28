"""Driver for M1 letter assets: anchors (pure Python) → Blender render → pack → meta.json.

Resumable and overnight-safe: finished views are skipped, a progress manifest
(``assets/letters/_progress.json``) is rewritten after every Blender batch, and each (font) goes in
its own Blender process so a crash loses at most one font's current glyph.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from engine.assets import anchors as A
from engine.assets.pack import pack_view
from engine.config import ROOT, cfg, rel
from engine.models import load_fonts

ALL_GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
ALL_VIEWS = ("front", "yaw-15", "yaw+15")


def glyph_dir(g: str) -> str:
    """Case-safe directory (Windows is case-insensitive: 'A' and 'a' would collide)."""
    return f"U_{g}" if g.isupper() else f"L_{g}"


def letters_root() -> Path:
    return rel(cfg()["paths"]["assets"]) / "letters"


def sprite_path(font_id: str, glyph: str, view: str = "front") -> Path:
    return letters_root() / font_id / glyph_dir(glyph) / f"{view}.png"


def _job(font, glyph: str, views, overrides: dict) -> dict:
    fp = str(rel("assets") / font.file)
    geom = A.geometry(fp, glyph, drop_dot=True)
    anc = A.compute_anchor(fp, glyph, font.id, overrides)
    return {
        "font_id": font.id, "font_path": fp, "glyph": glyph, "dir": glyph_dir(glyph),
        "views": list(views),
        "geom": {"xmin": geom.xmin, "xmax": geom.xmax, "ymin": geom.ymin, "ymax": geom.ymax,
                 "x_height": geom.x_height},
        "anchor": anc.to_json(),
    }


def build_letters(font_ids: list[str], glyphs: str = ALL_GLYPHS, views=ALL_VIEWS,
                  engine: str | None = None, samples: int = 48, force: bool = False,
                  look: str = "", out_root: Path | None = None, log=print) -> dict:
    c = cfg()
    fonts = load_fonts(rel("catalog/fonts.yaml"))
    overrides = A.load_overrides(rel("catalog/eye_anchor_overrides.json"))
    engine = engine or _default_engine()
    root = letters_root()
    raw = root / "_raw"
    stats = {"rendered": 0, "packed": 0, "skipped": 0, "seconds": 0.0}
    t_all = time.time()
    for fid in font_ids:
        font = fonts.get(fid)
        todo = []
        for g in glyphs:
            if font.legible and font.legible.get(g) is False:
                continue                      # failed the OCR gate / human review: never rendered
            need = [v for v in views if force or not sprite_path(fid, g, v).exists()]
            if not need:
                stats["skipped"] += len(views)
                continue
            todo.append(_job(font, g, need, overrides))
        if not todo:
            continue
        jobs_file = raw / f"jobs_{fid}.json"
        jobs_file.parent.mkdir(parents=True, exist_ok=True)
        jobs_file.write_text(json.dumps({"jobs": todo}), encoding="utf-8")
        cmd = [c["paths"]["blender"], "-b", "--factory-startup", "-P",
               str(ROOT / "blender/render_letters.py"), "--", "--jobs", str(jobs_file),
               "--out", str(raw), "--engine", engine, "--samples", str(samples), "--look", look]
        if force:
            cmd.append("--force")
        log(f"[letters] {fid}: {len(todo)} glyphs via Blender ({engine})")
        for attempt in range(1, 5):          # Blender can crash on a busy iGPU: retry, work is resumable
            r = subprocess.run(cmd, capture_output=True, text=True)
            for line in r.stdout.splitlines():
                if line.startswith("[abc]"):
                    log("  " + line)
            if r.returncode == 0:
                break
            log(f"  ! Blender exit {r.returncode} for {fid} (attempt {attempt}/4); resuming")
        else:
            log(r.stdout[-1500:] + r.stderr[-1500:])
            raise RuntimeError(f"Blender failed for {fid} (exit {r.returncode})")
        for job in todo:
            meta = {"font": fid, "glyph": job["glyph"], "anchor": job["anchor"],
                    "geom": job["geom"], "views": {}}
            for v in job["views"]:
                dest = sprite_path(fid, job["glyph"], v)
                meta["views"][v] = pack_view(raw / fid / job["dir"], v, dest)
                stats["packed"] += 1
            mp = dest.parent / "meta.json"
            if mp.exists():
                old = json.loads(mp.read_text("utf-8"))
                old["views"].update(meta["views"])
                meta["views"] = old["views"]
            mp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        stats["rendered"] += sum(len(j["views"]) for j in todo)
        _write_progress(root, stats)
    stats["seconds"] = round(time.time() - t_all, 1)
    _write_progress(root, stats)
    return stats


def _default_engine() -> str:
    mj = ROOT / "machine.json"
    if mj.exists():
        return json.loads(mj.read_text("utf-8"))["defaults"]["blender_engine"]
    return "eevee"


def _write_progress(root: Path, stats: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    done = {}
    for fdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        done[fdir.name] = sorted(p.name for p in fdir.iterdir() if (p / "meta.json").exists())
    (root / "_progress.json").write_text(json.dumps({"stats": stats, "done": done}, indent=1),
                                         encoding="utf-8")
