"""Object builder driver (spec §4.4): word entry -> builder -> Blender turntable sprites. Resumable."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from engine.assets.emoji_svg import clean_svg, noto_path
from engine.config import ROOT, cfg
from engine.models import WordEntry

FACE_Z = {"animal": 0.66, "vehicle": 0.58, "food": 0.55, "person": 0.7}
PROCEDURAL = {"jelly": "jelly", "quilt": "quilt", "zipper": "zipper"}
POLY_QUERIES = {"igloo": ["igloo"], "waterfall": ["waterfall"]}
LATHE_RECIPES = {"fruit_round", "jelly", "quilt", "zipper"}
LATHE_VARIANT = {"apple": "apple", "orange": "orange", "tomato": "tomato", "lemon": "lemon"}


def object_dir(word_id: str) -> Path:
    return ROOT / "assets/objects" / word_id


def is_built(word_id: str) -> bool:
    m = object_dir(word_id) / "meta.json"
    if not m.exists():
        return False
    meta = json.loads(m.read_text("utf-8"))
    return all((object_dir(word_id) / f"frame_{i:02d}.png").exists() for i in range(meta["frames"]))


def build_object(w: WordEntry, force: bool = False, samples: int = 40, frames: int = 24,
                 log=print) -> bool:
    """Returns True if built (or already built). False if this word's builder is not available."""
    if is_built(w.id) and not force:
        return True
    out = object_dir(w.id).resolve()
    cmd = [cfg()["paths"]["blender"], "-b", "--factory-startup", "-P",
           str(ROOT / "blender/objects/render_object.py"), "--", "--word", w.id, "--out", str(out),
           "--samples", str(samples), "--frames", str(frames)]
    if w.model_source == "lathe_kit" and (w.word in LATHE_VARIANT or w.model_ref in LATHE_RECIPES):
        known = LATHE_RECIPES
        cmd += ["--recipe", w.model_ref if w.model_ref in known else "fruit_round", "--variant",
                LATHE_VARIANT.get(w.word, "apple")]
    elif w.model_source == "emoji_toy" and w.model_ref and noto_path(w.model_ref).exists():
        svg = ROOT / "cache/svg" / f"{w.id}.svg"
        clean_svg(w.model_ref, svg)
        cmd += ["--recipe", "emoji_toy", "--svg", str(svg.resolve()), "--face-z",
                str(FACE_Z.get(w.category, 0.62))]
    elif w.word in PROCEDURAL:
        cmd += ["--recipe", PROCEDURAL[w.word]]
    elif w.word in POLY_QUERIES:
        from engine.assets import polypizza
        glb = polypizza.fetch(w.word, POLY_QUERIES[w.word], log=log)
        if glb is None:
            log(f"[object] {w.id}: no usable Poly Pizza model")
            return False
        cmd += ["--recipe", "glb", "--glb", str(glb.resolve()), "--face-z", "0.55"]
    else:
        log(f"[object] {w.id}: builder '{w.model_source}' unavailable for this word")
        return False
    if force:
        cmd.append("--force")
    for _ in range(3):                      # Blender can crash on a busy iGPU; frames are resumable
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and is_built(w.id):
            break
        if "--force" in cmd:
            cmd.remove("--force")
    ok = r.returncode == 0 and is_built(w.id)
    log(f"[object] {w.id}: {'ok' if ok else 'FAILED'} "
        f"{[ln for ln in r.stdout.splitlines() if ln.startswith('[abc]')][-1:]}")
    if not ok:
        log(r.stdout[-600:] + r.stderr[-400:])
    return ok
