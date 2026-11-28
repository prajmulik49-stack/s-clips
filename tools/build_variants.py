"""Extra 3D model variants per word, so the same word is not the same toy every video.

    PYTHONPATH=. python tools/build_variants.py [N] [word ...]      (N variants per word, default 3)

Each variant is a Poly Pizza model (CC0 / CC-BY only, <= 30k triangles, the word in its title) rendered by Blender into
``assets/objects/<word_id>__v<k>/`` (same sprite format as the base object) with ``source.json`` (credit line).
The planner picks among the variants that exist at plan time, so the library can keep growing between runs. Resumable.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time

import requests
import yaml

from engine.assets import polypizza as P
from engine.assets.objects import FACE_Z, is_built, object_dir
from engine.config import ROOT, cfg

SONG = ["apple", "butterfly", "car", "dinosaur", "eagle", "frog", "guitar", "horse", "igloo", "kangaroo", "lemon",
        "motorcycle", "nose", "octopus", "parrot", "rocket", "snake", "turtle", "unicorn", "volcano", "waterfall"]
BAD_TITLE = re.compile(r"\b(pie|cake|tart|slice|sliced|cut|half|bitten|juice|jam|sandwich|tree|logo|icon|pack|set|bundle|"
                       r"collection|scene|house|island|kit|chess|piece|skeleton|bones?|fossil|statue|head|face|mask|"
                       r"cup|mug|plate|bowl|emoji|sign|toy ?block|puzzle|map|world|city|village|town|forest|diorama)\b",
                       re.I)


def candidates(word: str, taken: set[str]) -> list[dict]:
    w = word.lower()
    res = []
    for q in (word, f"{word} cartoon", f"low poly {word}"):
        for attempt in range(4):                               # the connection drops now and then
            try:
                res += P.search(q, 32)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  ! search '{q}': {type(e).__name__}, retry {attempt + 1}", flush=True)
                time.sleep(10 * (attempt + 1))
    seen, out = set(), []
    for m in res:
        mid = m.get("ID")
        lic = (m.get("Licence") or "").upper()
        tris = int(m.get("Tri Count") or 0)
        title = (m.get("Title") or "").lower()
        if (not mid or mid in seen or mid in taken or not m.get("Download") or tris > 30000
                or not ("CC0" in lic or "CC-BY" in lic or "CC BY" in lic) or w not in title or BAD_TITLE.search(title)):
            continue
        seen.add(mid)
        exact = 0 if title.strip() in (w, f"{w}s") else 1
        out.append((exact, (0 if "CC0" in lic else 1), abs(tris - 2500), mid, m))
    out.sort(key=lambda t: t[:4])
    return [t[4] for t in out]


REJECTED = ROOT / "assets/models/rejected_variants.json"


def rejected_ids() -> set[str]:
    return set(json.loads(REJECTED.read_text("utf-8"))) if REJECTED.exists() else set()


def reject(model_id: str) -> None:
    ids = rejected_ids() | {model_id}
    REJECTED.parent.mkdir(parents=True, exist_ok=True)
    REJECTED.write_text(json.dumps(sorted(ids)), encoding="utf-8")


def shape_ok(vdir) -> tuple[bool, str]:
    """Automatic quality gate on the still the show uses most (frame 0): the object must be a sensible shape on screen -
    not a hairline, not edge-on, not lying flat - judged by the alpha silhouette."""
    import cv2
    im = cv2.imread(str(vdir / "frame_00.png"), cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[-1] != 4:
        return False, "no frame"
    a = im[..., 3] > 40
    ys, xs = a.nonzero()
    if not len(xs):
        return False, "empty"
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    aspect, cover = w / h, float(a.sum()) / (w * h)
    ok = 0.36 <= aspect <= 2.5 and cover >= 0.30
    return ok, f"aspect {aspect:.2f}, fill {cover:.2f}"


def build_variant(word_id: str, category: str, k: int, m: dict, log=print) -> bool:
    vid = f"{word_id}__v{k}"
    out = object_dir(vid)
    if is_built(vid):
        return True
    dest = P.MODELS / f"{m['ID']}.glb"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):                               # the connection drops now and then
            try:
                r = requests.get(m["Download"], timeout=90)
                r.raise_for_status()
                dest.write_bytes(r.content)
                break
            except Exception as e:  # noqa: BLE001
                log(f"  ! download {m['ID']} ({type(e).__name__}), retry {attempt + 1}")
                time.sleep(5 * (attempt + 1))
        else:
            return False
    cmd = [cfg()["paths"]["blender"], "-b", "--factory-startup", "-P", str(ROOT / "blender/objects/render_object.py"),
           "--", "--word", vid, "--out", str(out.resolve()), "--samples", "40", "--frames", "24", "--recipe", "glb",
           "--glb", str(dest.resolve()), "--face-z", str(FACE_Z.get(category, 0.62))]
    for _ in range(3):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and is_built(vid):
            break
    ok = r.returncode == 0 and is_built(vid)
    if ok:
        good, why = shape_ok(out)
        if not good:                                            # unusable silhouette: throw it away, try the next one
            import shutil
            shutil.rmtree(out, ignore_errors=True)
            reject(m["ID"])
            log(f"[variant] {vid}: rejected ({m.get('Title')}: {why})")
            return False
        creator = m.get("Creator")
        (out / "source.json").write_text(json.dumps({
            "id": m["ID"], "title": m.get("Title"), "licence": m.get("Licence"),
            "creator": creator.get("Username") if isinstance(creator, dict) else creator,
            "attribution": m.get("Attribution") or f"\"{m.get('Title')}\" via Poly Pizza (https://poly.pizza/m/{m['ID']})",
            "source": "poly.pizza"}, ensure_ascii=False), encoding="utf-8")
    log(f"[variant] {vid}: {'ok' if ok else 'FAILED'} ({m.get('Title')}, {m.get('Licence')})")
    return ok


def main(n: int, words: list[str]) -> None:
    cat = {w["word"]: w for w in yaml.safe_load((ROOT / "catalog/words.yaml").read_text("utf-8"))["words"]}
    for word in words:
        w = cat[word]
        base_dir = ROOT / "assets/objects"
        have = sorted(base_dir.glob(f"{w['id']}__v*"))
        taken = {json.loads((d / "source.json").read_text("utf-8"))["id"] for d in have if (d / "source.json").exists()}
        for c in (ROOT / "assets/models/credits.json",):
            if c.exists():
                taken |= {k for k, v in json.loads(c.read_text("utf-8")).items() if v.get("word") == word}
        need = n - len([d for d in have if is_built(d.name)])
        if need <= 0:
            continue
        cands = candidates(word, taken | rejected_ids())
        print(f"[{word}] {len(have)} variants, need {need} more, {len(cands)} candidates", flush=True)
        k = 2
        for m in cands:
            if need <= 0:
                break
            while object_dir(f"{w['id']}__v{k}").exists() and is_built(f"{w['id']}__v{k}"):
                k += 1
            try:
                done = build_variant(w["id"], w["category"], k, m, log=lambda s: print(s, flush=True))
            except Exception as e:  # noqa: BLE001 - one bad model must never stop the whole build
                print(f"  ! {m.get('ID')} failed: {type(e).__name__}", flush=True)
                done = False
            if done:
                need -= 1
                k += 1


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[0]) if a and a[0].isdigit() else 3
    main(n, [x for x in a if not x.isdigit()] or SONG)
