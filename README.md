# abc-engine

Deterministic Python + Blender pipeline for kids' ABC phonics videos. Blender renders sprite-sized
assets once (letters as light passes, eyes, objects, plates); a numpy/OpenCV compositor does all
motion in 2-D and streams frames to ffmpeg. Specs: `ABC_ENGINE_SPEC.md`, `CLAUDE_CODE_PROMPT.md`;
choices and open questions: `DECISIONS.md`; status/timings: `PROGRESS.md`.

## Setup (Windows, no GPU needed)
* Python 3.11, Blender 4.5 (path in `config.yaml`), ffmpeg, Tesseract. `pip install -e .[dev]`
* Keys go in `.env` (never committed): `PEXELS_API_KEY`, `PIXABAY_API_KEY`, `POLY_PIZZA_KEY`
  (alias `POLY_PIZZA` accepted), `SKETCHFAB_API_TOKEN`.
* `python cli.py check-machine` picks EEVEE vs Cycles and QSV vs x264.

## Workflow
```
python cli.py analyze-track                       # song -> manifests/timeline.json (ASR + tempo drift)
python tools/overnight_letters.py                 # resumable: every legible glyph x 3 views, 7 fonts
python cli.py build-assets --what eyes
python cli.py build-assets --what backgrounds
python cli.py build-object --song                 # emoji toys / lathe / GLB / procedural for the song words
python cli.py stock-build --words song            # Pexels+Pixabay -> best 2.6 s window -> 1080p cut
python cli.py render --target song --letters ABC  # native 2-bar song blocks with the song's own audio
python cli.py render --target block --letter A    # spec 4-bar template
python cli.py render --target parade
python cli.py verify                              # determinism checks
python cli.py qa out/song_ABC.mp4 ; python cli.py sheet out/song_ABC.mp4 --ref reference/block_B_5fps.jpg
```

## Determinism contract
Same manifest + same assets => identical pixels.
* All randomness is an explicit seeded `np.random.Generator(PCG64)` (`engine/config.py: sub_rng`);
  no `random`, no wall-clock, no `hash()`. Blink/wink/saccade schedules are drawn *up front*.
* Scenes are pure in the frame number; stateful eye physics is re-simulated from frame 0 on random
  access, so shuffled == sequential rendering.
* Every render writes `<video>.hashes.json` (blake2b of each pre-encode frame).
* `python cli.py verify` proves: sequential == shuffled, fresh scenes agree, OpenCV 1 thread == N
  threads, SFX/audio mix bit-identical. `pytest` includes golden frame hashes (regenerate with
  `ABC_UPDATE_GOLDEN=1` after an *intended* visual change).
* Stock is chosen from the local, approved library recorded in `catalog/words.yaml` — never live
  API results. Tie-breaks sort by (source, id).
* Hardware H.264 encoding (QSV) is not bit-reproducible across driver versions: compare the pixel
  hashes, not the mp4 bytes.

## Licences / credits
OFL fonts (`assets/licenses/fonts`), Noto emoji Apache-2.0 (`assets/licenses`), Poly Pizza models
(`assets/models/credits.json`, CC0/CC-BY with attribution), stock clips (`assets/stock/credits.json`
with source ids + authors), synthesised SFX (owned).
