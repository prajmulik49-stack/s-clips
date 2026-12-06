# PROGRESS

## Status
M0 ✅ · M1 ✅ (letters: full legible set for Nunito/Lilita/Rubik; Paytone/Fredoka/Baloo 2/Andika still rendering overnight)
· M2 ✅ · **M4 mostly ✅** (Lathe Kit, Emoji Toy Forge, Poly Pizza/GLB, procedural builders — 26/26 song objects)
· **M5 ✅ for the song words** (Pexels + Pixabay with your keys; run `stock-build` again to fill/refresh)
· M3 (generated audio/Format A-B 240 bars), M6 (variation engine + batch), M7 (full QA gates) not started.

## What changed since the first M2 report
| area | change |
|---|---|
| song structure (was ASK) | native **2-bar song blocks** (`render --target song`): beats stretched to fit each vocal block exactly; spec 4-bar template kept (`--target block`); 3-bar Format-B schedule built in |
| determinism | per-frame blake2b manifests (`*.hashes.json`), `cli.py verify` (sequential==shuffled, fresh scenes, OpenCV 1 vs N threads, audio bit-identical), golden-frame tests, no `hash()`/time/`random` anywhere |
| objects | 26/26 song words: apple+lemon (lathe), 17 emoji toys, igloo+waterfall (Poly Pizza, CC-BY credited), jelly/quilt/zipper (procedural). Object size now = largest dimension; fixed a latent double-scaling bug in `height_px` |
| stock | Pexels/Pixabay clients (24 h cache, polite limits, ≤8 candidates, downloads not hotlinks), word must appear in tags/page title to be auto-approved, kids-clip filter, best no-cut motion window, 1080p pre-cut, `assets/stock/credits.json`; `stock-review` for human y/n |
| look | floor colour glow, stronger reflection, caption/object/letter sizes measured from the reference, pale cloudless plates, parade elephant cameo |
| robustness | Blender/ffmpeg retries; jobs launched with a hidden console (a console-less launch kills children with 0xC000013A) |

## Measured (this laptop, EEVEE + h264_qsv) — **all numbers taken while 3–4 heavy jobs ran at once**
| thing | result |
|---|---|
| letter render | ≈ 6 s/view uncontended; Rubik's 156 views took 33 min while contended |
| objects | ≈ 2–4 min each (24 frames) contended |
| compositor 1080p, 2 workers (quiet-ish, earlier) | 9.7 fps, 749 MB peak (limit 3 GB) → 8-min video ≈ 25 min |
| compositor 1080p song A–F (contended) | 3.7 fps, 908 MB peak — **not** representative |
Re-measure `python cli.py render --target song --letters ABCDEF --workers 2` once the background jobs finish.

## Still running in the background (safe to leave; resumable)
* `tools/overnight_letters.py` (Paytone → Fredoka → Baloo 2 → Andika), log `cache/overnight_letters.log`
* `tools/build_stock_song.py` (re-processing all 26 words), log `cache/stock_build2.log`
Re-run either command any time; finished work is skipped.

## Known gaps / next
* Words in the song whose stock didn't match (e.g. car) show the **PLACEHOLDER** until `stock-build` is re-run (a Pexels/Pixabay result must contain the word in its tags/title) — review with `cli.py stock-review <word_id>`.
* Letters still look flatter than the reference's chunky extrusion (yaw views are rendered but unused).
* Objects have no limbs/walk cycles (Library/Quaternius builder not done; needs manual pack download).
* M3 audio (pretty_midi/FluidSynth/Piper not installed), M6 planner/batch, M7 gates.
* Delete `C:\assets` and `C:\cache` (stray folders from an early relative-path bug; deletion was blocked for me).

## Round 3 — `abc make` (Steps 1–6) — done
| step | state |
|---|---|
| 1 music analysis (beats/downbeats/tempo curve/energy/onsets/sections/whisper/letter matching, cache, fallbacks, console summary) | done, `tests/test_music_analysis.py`, `test_beatmap.py` |
| 2 toy-puppet kids + cast + letter limbs + dance (14 moves, planner, formations) | done, `tests/test_dance.py`; 3-s sheet via `python -m engine.compose.dance_test` |
| 3 intro (4 variants) / chorus / outro (+subscribe) / TTS + ducking | done, `tests/test_intro_plan.py`, `test_voice.py`; sheets via `python -m engine.compose.show_test` |
| 4 music-driven letter blocks (kick/snare/energy, downbeat-only wipes) | done |
| 5 seeded planner + variety gate + registry + music LRU | done |
| 6 mux + inline QA + one-file publish + cleanup | done; `tests/test_make_e2e.py` (`ABC_E2E=1`): two seeds -> 2 different MP4s, clean `.work`, same seed -> identical frame hashes |
Commands: `python cli.py make [--draft] [--seed N] ...`, `analyze`, `clean --out|--work|--cache`.

## Round 4-5 (latest)
Song-only audio (no SFX, no narration); stock footage after every character, fetched at run time and deleted with the run;
19 dance moves with follow-through, sing-along mouths driven by word timings, back-row letters; start-fade fix.
Tests: `pytest` (+ `ABC_E2E=1 pytest tests/test_make_e2e.py`). Open items: igloo has no footage on either site;
`--target-minutes` for instrumental songs; no git commits yet (git root is the home folder).

## Round 6 - variety
variety.py (colours/plates/objects/ledger), per-block hue-rotated plates and objects, model variants (tools/build_variants.py),
extra fonts (tools/more_fonts.py). Tests: tests/test_variety.py. Libraries grow in the background; the planner uses whatever is built.

## v3 (procedural, moderngl) - status
| milestone | state | proof |
|---|---|---|
| M0 machine check + GL smoke + retire Blender | done | `tools/check_machine.py`, `tools/gl_smoke.py` |
| M1 geometry + toy shader + 3D letters (+ operators/recipes) | done | `.work/m1_B_variants.jpg` (24 B, 21 with operator recipes), `tests/test_geom.py` |
| M2 genome/maximin/registry + fruit/animal/vehicle | done | `.work/m2_{apple,cat,bus}_40.jpg`, `.work/m2_*_micro.jpg`, `tests/test_unique.py` (23 incl. micro test + novelty gate) |
| M3 stage genome + director + live block | done | `.work/m3_block_final{7,8}.mp4` + sheets, `variation_report_final{7,8}.json`, `tests/test_block3d.py` (9) |
| M4 timeline + lexicon + lyric blocks + dance kids | done | `.work/m4_show_final.mp4` (+audio), `.work/m4_show_sheet_final.jpg`, `.work/m4_dance_*.jpg`, `tests/test_show.py` (11) |
| M6 grammars for all 26 song words + recognisability check | done | `.work/m6_final_{1..4}.jpg`, `.work/recognise_matrix.json`, `tests/test_recognise.py` (37) |
| M5 footage pool + repeat ladder | done | `.work/m4_show_sheet_m5b.jpg` (footage in the wipe), `tools/planner_sim.py`, `tests/test_footage.py` (9) |
| M7 abc make / QA / novelty gate / batch | done (full 1080p run + 5,000-video planner sim: see report) | `tests/test_make3.py` (5), `cli.py make`, `cli.py batch` |
| section 0 (no constants, seed tree, audit, novelty gate) | done | `tests/test_core.py` (7), lint clean, `abc audit-variation` |

## 2026-11-30 — M7 + lexicon verified
- Lexicon: 393 words from 11 songs, identity rules for all, 68 still `generic_toy` (DECISIONS.md).
- Planner: ~1.4 s/video after vectorising sampling and maximin. 5,000-video `--no-render` simulation: 2.04 s wall / 1.76 s CPU mean per video; rungs 3=15,744, 4=59,188, 5=185,027 (pool of 41 windows is spent by video ~2,000).
- Full 1080p `abc make` (302.8 s song, 9,084 frames, machine ~55% busy with other jobs): total 618 s = plan 9.6 s + preview/gate 93.9 s + render 378 s (24 fps); peak 689 MB; QA pass; rungs 1=14, 3=3, 5=35; macro share 0.33; 68,229 params.

## 2026-12-06 — re-arranged audio (option B)
- 15 songs + the original in `music/`; lexicon 465 words (+72 from songs 11-15, many are Whisper filler: see the chat report).
- New: Demucs stems per song, harmony analysis, procedural arranger, audio QA gates, maximin arrangement choice, `abc make` integration (child
  process), `tests/test_arrange.py` (6). Song 1: 5 test arrangements all pass every gate; listening pack in `.work/arr/listen/`.
- E2E draft make with arrangement: QA pass, peak 509 MB, arrangement 90-220 s.

## 2026-12-06 — same-song pair, stock off, upload kit
- All 16 songs split + analysed (`music_stems/`, no failures).
- Two full 1080p videos of `2.mp3` back to back: both QA pass; backings differ in every field (halftime / steel arp / square bass /
  strings vs shuffle / kalimba arp / square eighths / no bed). Render ~6.5-8.5 min each, peak ~715 MB.
- Stock footage off; upload kit (title / description / chapters / tags / thumbnail) per video; `tests/test_publish.py` (5). Full suite passes.
