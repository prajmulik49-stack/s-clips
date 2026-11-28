"""Resumable overnight job: render every legible glyph x view for the good fonts.
Re-run any time; finished sprites are skipped. Progress: assets/letters/_progress.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.assets.letters import build_letters  # noqa: E402

FONTS = ["nunito", "lilita", "rubik", "paytone", "fredoka", "baloo2", "andika"]

if __name__ == "__main__":
    for f in FONTS:
        print(f, build_letters([f], samples=48, log=lambda *a: print(*a, flush=True)), flush=True)
