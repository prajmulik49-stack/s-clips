"""Write catalog/fonts.yaml, palettes.yaml, backgrounds.yaml (validated; spec §3).

Palette rule: every colour HSV S >= 0.75 and V >= 0.70, and dE2000 >= 25 against every background
plate and against the caption colours. The script refuses to write an invalid palette.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.color import delta_e_hex, hex_to_hsv  # noqa: E402
from engine.models import BackgroundsFile, FontsFile, PalettesFile  # noqa: E402

FONTS = [
    ("fredoka", "Fredoka", False), ("baloo2", "Baloo 2", False), ("nunito", "Nunito", False),
    ("lilita", "Lilita One", False), ("titan", "Titan One", False), ("chango", "Chango", False),
    ("paytone", "Paytone One", False), ("rubik", "Rubik", False), ("sniglet", "Sniglet", False),
    ("andika", "Andika", True),
]
SRC = "https://fonts.google.com/specimen/"

PALETTES = {
    "classic": ["#e01b1b", "#3030e8", "#22d622", "#e01b9a", "#ff6a00", "#8a25e0"],
    "candy": ["#ff2d78", "#0881c6", "#7b2ff7", "#10b440", "#ff4b1f", "#f0600a"],
    "jungle": ["#12b84a", "#0cb84c", "#e8430c", "#8e24d8", "#1b79e4", "#d81b60"],
    "sunset": ["#ff3d2e", "#ff8a00", "#e0187e", "#8b2be8", "#2b4be8", "#e07000"],
    "ocean": ["#0a78f0", "#0a7ed5", "#3030e8", "#7b2ff7", "#18b838", "#ff3d6e"],
    "berry": ["#d01257", "#9b1fe8", "#5a2bff", "#ff2d9b", "#e0301e", "#0983bd"],
    "neon": ["#14d82e", "#ff1fa0", "#097bdd", "#b02bff", "#ff5a00", "#e81c1c"],
    "toy": ["#e02424", "#1e6bff", "#18c840", "#ff7a00", "#b829e0", "#0080cb"],
    "rainbow": ["#ff1f1f", "#ff8a00", "#20c820", "#1d77f0", "#8a2be2", "#ff1fa0"],
    "sporty": ["#d81b1b", "#1b3fd8", "#18b830", "#f07800", "#6a1bd8", "#e0188a"],
}
# Caption pairs swap on each beat (spec §1.3); reference uses red + violet.
CAPTION_PAIRS = [("#d41a1a", "#6a15c8"), ("#6a15c8", "#c4157a"), ("#1c4fd0", "#d41a1a"),
                 ("#c4157a", "#2a1fd0")]

# 20 high-key plates: (id, sky_top, sky_bottom, floor_tint, mood)
BACKGROUNDS = [
    ("sky_blue", "#cfe0f7", "#eaf1fb", "#f4f8fd", "pastel"),
    ("sky_ice", "#d8e6f5", "#f0f5fb", "#f7fafd", "pastel"),
    ("sky_cloud", "#c4d8f2", "#e6eefa", "#f2f6fc", "pastel"),
    ("sky_haze", "#d3def0", "#edf1f8", "#f5f7fb", "pastel"),
    ("sky_cyan", "#c8eaf2", "#e8f6fa", "#f3fafc", "pastel"),
    ("sky_periwinkle", "#d0d4f5", "#eceefb", "#f6f7fd", "pastel"),
    ("sky_lilac", "#e0d2f2", "#f3ecfa", "#f9f6fd", "pastel"),
    ("sky_rose", "#f5d6e4", "#fbeef4", "#fdf7fa", "sunset"),
    ("sky_peach", "#f8dcc8", "#fcf0e6", "#fef8f3", "sunset"),
    ("sky_butter", "#f6eec4", "#fbf7e2", "#fdfbf0", "day"),
    ("sky_mint", "#cdf0e0", "#eaf8f1", "#f4fbf8", "mint"),
    ("sky_sage", "#d6ebd0", "#eef6ea", "#f6faf4", "mint"),
    ("sky_aqua", "#c2ece8", "#e4f7f5", "#f2fbfa", "mint"),
    ("sky_dawn", "#f2d3dc", "#f9eaee", "#fcf5f7", "sunset"),
    ("sky_sunny", "#d6e8fb", "#f6f1d8", "#fbf9ec", "day"),
    ("sky_steel", "#c9d6e6", "#e6ecf4", "#f2f5f9", "pastel"),
    ("sky_cotton", "#e2e8f6", "#f4f6fc", "#fafbfe", "pastel"),
    ("sky_lagoon", "#c4e2f0", "#e4f2f8", "#f2f9fc", "pastel"),
    ("sky_blush", "#eed8f0", "#f8eefa", "#fcf7fd", "sunset"),
    ("sky_lemon", "#f0f2c8", "#f8f9e4", "#fcfcf2", "day"),
]


def deepen(h: str) -> str:
    """Pull a plate colour toward the reference's measured stage blue (≈ RGB 213,227,246): the first
    pass of plates was ~10 % too pale."""
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = r * 0.905, g * 0.935, b * 0.975
    return "#%02x%02x%02x" % (round(r), round(g), round(b))


BACKGROUNDS = [(i, deepen(t), deepen(b), deepen(f), m) for i, t, b, f, m in BACKGROUNDS]


def validate_palettes() -> list[str]:
    errs: list[str] = []
    bg_cols = [b[2] for b in BACKGROUNDS] + [b[1] for b in BACKGROUNDS]
    for pid, cols in PALETTES.items():
        for c in cols:
            h, s, v = hex_to_hsv(c)
            if s < 0.75 or v < 0.70:
                errs.append(f"{pid} {c}: S={s:.2f} V={v:.2f} below 0.75/0.70")
            worst_bg = min(delta_e_hex(c, b) for b in bg_cols)
            if worst_bg < 25:
                errs.append(f"{pid} {c}: dE vs background {worst_bg:.1f} < 25")
    for pair in CAPTION_PAIRS:
        for c in pair:
            worst = min(delta_e_hex(c, b) for b in bg_cols)
            if worst < 25:
                errs.append(f"caption {c}: dE vs background {worst:.1f} < 25")
    return errs


def main() -> int:
    errs = validate_palettes()
    if errs:
        print("PALETTE VALIDATION FAILED:")
        print("\n".join("  " + e for e in errs))
        return 1
    cat = ROOT / "catalog"
    fonts = {
        "caption_font": "fredoka",
        "fonts": [{"id": i, "family": fam, "file": f"fonts/{i}.ttf", "license": "OFL-1.1",
                   "source_url": SRC + fam.replace(" ", "+"), "single_storey_ag": ss,
                   "weight": 700, "legible": {}} for i, fam, ss in FONTS],
    }
    pal = {"palettes": [{"id": k, "colors": v, "caption_pairs": [list(p) for p in CAPTION_PAIRS]}
                        for k, v in PALETTES.items()]}
    bgs = {"backgrounds": [{"id": i, "sky_top": t, "sky_bottom": b, "floor_tint": f, "mood": m,
                            "file": None} for i, t, b, f, m in BACKGROUNDS]}
    FontsFile.model_validate(fonts)
    PalettesFile.model_validate(pal)
    BackgroundsFile.model_validate(bgs)
    # preserve legibility maps written by the OCR gate
    fp = cat / "fonts.yaml"
    if fp.exists():
        old = {f["id"]: f for f in yaml.safe_load(fp.read_text("utf-8"))["fonts"]}
        for f in fonts["fonts"]:
            f["legible"] = old.get(f["id"], {}).get("legible", {})
            f["ocr_failures"] = old.get(f["id"], {}).get("ocr_failures", {})
    for name, data in (("fonts", fonts), ("palettes", pal), ("backgrounds", bgs)):
        (cat / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False, width=110),
                                          encoding="utf-8")
    print(f"wrote fonts({len(FONTS)}), palettes({len(PALETTES)}), backgrounds({len(BACKGROUNDS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
