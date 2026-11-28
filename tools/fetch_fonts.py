"""Download the 10 OFL letter fonts (spec §3) + licence files; pin variable fonts to static Bold.

Blender's text objects only use a variable font's *default* instance (Fredoka → wght 400), so
variable families are instanced to wght=700 with fontTools and saved as static TTFs.
Idempotent: skips files already present.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = "https://github.com/google/fonts/raw/main/ofl"
# id, family, google dir, remote file, variable?, single-storey a/g
FONTS = [
    ("fredoka", "Fredoka", "fredoka", "Fredoka[wdth,wght].ttf", True, False),
    ("baloo2", "Baloo 2", "baloo2", "Baloo2[wght].ttf", True, False),
    ("nunito", "Nunito", "nunito", "Nunito[wght].ttf", True, False),
    ("lilita", "Lilita One", "lilitaone", "LilitaOne-Regular.ttf", False, False),
    ("titan", "Titan One", "titanone", "TitanOne-Regular.ttf", False, False),
    ("chango", "Chango", "chango", "Chango-Regular.ttf", False, False),
    ("paytone", "Paytone One", "paytoneone", "PaytoneOne-Regular.ttf", False, False),
    ("rubik", "Rubik", "rubik", "Rubik[wght].ttf", True, False),
    ("sniglet", "Sniglet", "sniglet", "Sniglet-ExtraBold.ttf", False, False),
    ("andika", "Andika", "andika", "Andika-Bold.ttf", False, True),
]


def curl(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-sS", "-L", "-m", "90", "-f", "-o", str(dest), url],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("  FAIL", url, r.stderr.strip()[:120])
        dest.unlink(missing_ok=True)
    return r.returncode == 0


WEIGHT = {"fredoka": 700.0, "baloo2": 800.0, "nunito": 1000.0, "rubik": 900.0}


def instance_bold(src: Path, dest: Path, weight: float = 700.0) -> None:
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    f = TTFont(src)
    axes = {a.axisTag: a for a in f["fvar"].axes}
    loc = {"wght": weight}
    if "wdth" in axes:
        loc["wdth"] = 100.0
    inst = instantiateVariableFont(f, loc, inplace=False)
    inst.save(dest)


def remove_overlaps(path: Path) -> bool:
    """Blender's curve fill breaks on overlapping contours (common in variable-font instances).
    Union them with skia-pathops. Returns True if the file was rewritten."""
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.removeOverlaps import removeOverlaps

    f = TTFont(path)
    if "glyf" not in f or getattr(f, "_abc_clean", False):
        return False
    marker = f["name"].getDebugName(5) or ""
    if "abc-nooverlap" in marker:
        return False
    removeOverlaps(f)
    # tag so we don't redo it
    for rec in f["name"].names:
        if rec.nameID == 5:
            rec.string = (rec.toUnicode() + " abc-nooverlap")
    f.save(path)
    return True


def main() -> int:
    out = ROOT / "assets/fonts"
    lic = ROOT / "assets/licenses/fonts"
    ok = True
    for fid, family, gdir, remote, variable, _ in FONTS:
        final = out / f"{fid}.ttf"
        if not final.exists():
            tmp = out / f"_{fid}_src.ttf"
            print(f"fetching {family} ...")
            if not curl(f"{BASE}/{gdir}/{quote(remote, safe='')}", tmp):
                ok = False
                continue
            if variable:
                instance_bold(tmp, final, WEIGHT.get(fid, 700.0))
                tmp.unlink()
            else:
                tmp.replace(final)
        if remove_overlaps(final):
            print(f"  overlaps removed: {final.name}")
        if not (lic / f"{fid}_OFL.txt").exists():
            curl(f"{BASE}/{gdir}/OFL.txt", lic / f"{fid}_OFL.txt")
        print(f"  ok  {final.name}  ({final.stat().st_size // 1024} KB)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
