# Prompt for Claude Code — ABC Phonics Video Engine (laptop-only edition)

> Put `ABC_ENGINE_SPEC.md` and the `reference/` folder in the repo root, then paste everything below into Claude Code.

---

You are building **abc-engine**: a deterministic Python + Blender pipeline that produces 8-minute ABC phonics videos for kids. It must match a reference YouTube video's look and motion: glossy 3D letters with googly eyes drop in on a bright stage, "A is for apple", a 3D apple character pops in, then a real stock clip of apples. Then it must **beat** that reference on animation craft, sound design and teaching value (spec §13). It must generate thousands of genuinely different videos from seeded permutations.

**Read `ABC_ENGINE_SPEC.md` fully before writing code.** It is the source of truth: measured timings, layout fractions, animation frame counts, eye-anchor algorithm, object builders, data schemas, audio math, repo layout, quality playbook. Look at every image in `reference/`. If the spec and your instinct disagree, follow the spec and note it in `DECISIONS.md`.

## Hard constraints
- **Everything runs on my laptop:** Windows, Intel i5, 8 GB RAM, Intel integrated graphics, **no dedicated GPU**. No Colab, no cloud GPU, no paid APIs, no subscriptions.
- **No AI/ML models for 3D characters, rendering or animation.** No image-to-3D, no auto-rigging models, no diffusion. Objects come only from the five builders in spec §4.4: Emoji Toy Forge (Noto/Fluent emoji SVG extrusion), Lathe Kit, CC0 libraries, Poly Pizza/Sketchfab, primitives. The only ML allowed is the light, optional, switchable-off CPU tools in spec §12.3.
- **Blender:** EEVEE on the iGPU by default, Cycles CPU + OIDN fallback (`--engine`).
  - Render **sprite-sized** assets only, never full frames.
  - Every asset script is **resumable** (skips finished files, writes a progress manifest) so it can run overnight and survive a restart.
  - First, write `tools/check_machine.py`: it reports Blender version, whether EEVEE renders on this iGPU, ffmpeg `h264_qsv` availability, CPU cores and RAM. Pick defaults from the result.
- **Compositor:**
  - stream frames to an ffmpeg subprocess (`h264_qsv` if available, else `libx264 -preset veryfast -crf 18`) and never hold a whole video in RAM
  - peak RSS < 3 GB
  - blend only sprite bounding boxes (ROI), cache the static background per block, use OpenCV `warpAffine` for transforms, and use premultiplied alpha
  - default 2 worker processes
  - `--draft` mode at 960×540
  - Target: an 8-min 1080p video in ≤ 30 min on my laptop. Measure it and report it.
- **Deterministic:** same manifest + same assets = identical frames. All randomness comes from a seeded `np.random.Generator(PCG64)` passed explicitly. No `random` module, no time-based values. Add a golden-frame test.
- 30 fps, 120 BPM default, so 15 frames per beat. Assert `fps*60/bpm` is an integer.
- Python 3.11, type hints, `ruff` clean, `pytest`. Blender scripts run via `blender -b -P script.py -- --args`. Keep pure-Python helpers (SVG parsing, geometry, anchors, easing, springs) importable and testable outside Blender.
- Don't use moviepy in the render loop.
- Only OFL fonts, Apache-2.0/MIT emoji SVGs (keep the licence files), CC0/CC-BY models with recorded licence, and Pexels/Pixabay clips with recorded source IDs. Never put API keys in code or commits.

## Build order — do M0–M2 first, then STOP and show me results

### M0 — Scaffold + tooling
- Repo layout from spec §10. `config.yaml` and `cli.py` (typer) with subcommands: `check-machine`, `build-assets`, `build-object`, `analyze-track`, `plan`, `render`, `batch`, `qa`.
- Pydantic models for `words.yaml` (including `model_source` / `model_ref`), `fonts.yaml`, `palettes.yaml`, `manifest.json`, `timeline.json`. Seed the 260-word starter list (spec §3). Auto-fill `model_ref` with the Noto emoji codepoint where one exists, using the emoji annotation data in the repo, and report which words have no emoji match.
- **Inspect my `music/` folder first** (duration, BPM estimate). Implement `analyze-track` (spec §6.1) and show me the `timeline.json` for my song.
- Tooling (spec §12.1):
  - give me the exact commands to install **MCP for Blender**, for look-dev only
  - create the project skills in `.claude/skills/`: `render-letters`, `build-object`, `add-word`, `look-dev-compare`, `qa-video`, `perf-check`
  - create `.env.example` (spec §12.4)

### M1 — 3D letter assets (Blender, overnight-safe)
1. `render_letters.py` per spec §4.1: extruded and bevelled glyphs, white plastic, white-only lighting, telephoto camera. Output packed 16-bit PNG (`R`=diffuse light, `G`=specular, `A`=alpha) + `meta.json` (head anchor, cap height px, baseline px). Views: front, yaw ±15°.
2. Head-anchor algorithm (spec §4.2) in pure Python, plus the overrides file. For i/j the eyes replace the dot.
3. Legibility gate with pytesseract.
4. `render_eyes.py` (pupils on a 5×5 grid × lids open/half/closed, mouths smile/open/O) and `render_backgrounds.py`.
5. Debug sheets: anchors per font, recolour proof (one glyph × 10 colours).
   **Start with 2 fonts × 6 glyphs (A a B b I i)** and time each render. Only then queue the full set as an overnight job.

### M2 — Compositor reproducing ONE block, with the spec §13 upgrades
1. `engine/compose/`:
   - layers, linear-space recolour, 2D contact shadow from alpha, fake reflection
   - easing + damped springs
   - every primitive in spec §5.2
   - from §13: anticipation, arcs, follow-through, **googly-eye pupil physics**, LookAt, lip-flap from vocal RMS, push-in camera, landing shake, bokeh/confetti particles, bloom/vignette
2. **Lathe Kit apple** as the first real object (spec §4.4 builder 2), with eyes and a turntable. Placeholder stock clip.
3. SFX layer from CC0 Kenney audio (spec §13.4), placed by the timeline.
4. Render `out/test_A_block.mp4` (8 s) using my song's real timing from M0, plus `out/test_parade.mp4`. Make 5 fps contact sheets laid out like `reference/block_B_5fps.jpg`, and a side-by-side vs the reference.
5. Report:
   - render speed (fps) and peak RAM on my laptop
   - the 5 biggest visual gaps vs the reference
   - where we already beat it
   Fix the obvious gaps.

**→ Stop here and show me the videos, sheets and report before continuing.**

### M3 — Audio + full timeline
- Generated mode (spec §6.2): MIDI bed via pretty_midi + FluidSynth (free GM SoundFont), Piper/Kokoro TTS lines time-stretched to 1 bar, ducking, −14 LUFS. Everything CPU.
- 8-minute Formats A and B (spec §7), exactly 240 bars.

### M4 — Object builders (no AI; spec §4.4)
1. **Emoji Toy Forge** `emoji_toy.py`:
   - parse a Noto (or Fluent) SVG into colour layers, flattening gradients to the dominant stop
   - import as curves, extrude per layer with z-stacking, bevel, puffy solidify + subdivision
   - house toy material, auto head anchor (top of the largest "face" layer, or the bbox top if none)
   - Render: front still + 24-frame turntable, sprite-sized
2. **Lathe Kit** `lathe_kit.py`: a recipe registry (profile points + parts). Write recipes for every round word in spec §4.4.
3. **Library** `import_library.py`: index my manually downloaded Quaternius/Kenney/KayKit packs into `assets/libraries/`, map them to words, re-shade them, and render their Idle/Walk/Jump clips.
4. **Poly Pizza / Sketchfab** clients for rare words.
5. **Primitive** builder.
6. `abc build-object --word apple --all-builders`: builds every available variant, makes a contact sheet, and I approve with a key press.
7. Start with the 26 reference words. Then queue all 260 as an overnight resumable job and report coverage per builder.

### M5 — Stock library
- Pexels + Pixabay clients (24 h cache, polite rate limit, ≤ 8 candidates per word)
- optional CLIP check (CPU)
- best 2 s window by motion
- the same y/n review UI
- `credits.json`

### M6 — Variation engine + batch
- Seeded manifest planner (spec §8) with constraints and the uniqueness registry.
- Themed modes (animals, food, vehicles, phonics-strict) and the teaching segments from §13.6 (phonics card, karaoke captions, tracing, quiz, counting).
- `abc batch --from 1 --to 50`: resumable, 2 workers.

### M7 — QA gates
- Spec §11 + §13.7. A failing gate blocks the video from `out/ready/`.

## Working style
- Small commits per step. Keep `DECISIONS.md` and `PROGRESS.md` (done / next / blockers / measured timings).
- Before implementing any animation primitive, write its frame-by-frame expectation as a unit test.
- When unsure about the look, render a contact sheet and compare against `reference/`. Use MCP for Blender for interactive look-dev, then freeze the settings in code.
- Ask me before adding any paid service, any ML model beyond spec §12.3, any new licence type, or any change to the timing grid.
