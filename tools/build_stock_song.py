"""Build the stock library for the 26 words of the user's song (resumable: cached API + downloads)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.stock import library  # noqa: E402

tl = json.loads(Path("manifests/timeline.json").read_text("utf-8"))
ids = []
for b in tl["blocks"]:
    if b["pass_index"] == 0:
        ids.append(f"{b['letter'].lower()}_{b['word'].replace(' ', '_').replace('-', '_')}")
for wid in ids:
    try:
        library.build_word(wid, k=2, log=lambda *a: print(*a, flush=True))
    except Exception as e:  # noqa: BLE001
        print("FAILED", wid, type(e).__name__, e, flush=True)
print("DONE", flush=True)
