"""Render the 3D letter sprites for the extra catalog fonts (Titan One, Chango, Sniglet) - resumable.
    PYTHONPATH=. python tools/more_fonts.py"""
from engine.assets.letters import build_letters

if __name__ == "__main__":
    for f in ("titan", "chango", "sniglet"):
        print(f, build_letters([f], samples=48, log=lambda *a: print(*a, flush=True)), flush=True)
