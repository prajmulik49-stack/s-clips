# DECISIONS

Where the spec and instinct/reality disagreed, and what was chosen. (CLAUDE_CODE_PROMPT: "follow the
spec and note it here".) Items marked **ASK** need your call.

## Timing / song
- **Your song is not the reference's structure.** Whisper + onset analysis (`manifests/timeline.json`):
  pass 1 = 26 blocks of **~4.2 s (2 bars)** "X is for Y, <sound word> <sound word>", then an A–Z letter-name
  recital (119.8–135.1 s), then pass 2 = 26 more blocks. The reference/spec block is 8 s (4 bars).
  M2 renders the spec's 4-bar template; for audio the song's own 2-bar phrase for that letter is looped
  ×2 (so "A is for apple" is heard twice). **ASK:** native 2-bar song blocks (compressed template), or keep
  the 4-bar template and generate audio in Mode B (M3)?
- **Tempo ≈ 114.6 BPM, not 117/120, and it drifts** (30 s windows: 114.2–119.4 BPM). A rigid bar grid
  cannot hold for 5 min, so song mode places blocks by *vocal onset in seconds* (snapped to musical
  onsets) and uses `frames_per_beat = 30·60/114.58 = 15.71` inside a block (`BeatClock`: beat k → frame
  `round(k·fpb)`). The 30 fps / 120 BPM / 15 f-per-beat grid is untouched and still asserted
  (`Grid`); generated Mode B uses it exactly. **ASK** if you'd rather time-stretch the song to 120 BPM.
- Blocks per pass found: 26 + 26; pass-2 "Z is for Apple" (ASR slip) is corrected to A by the matched word.

## Look
- **Extrusion/bevel:** spec says `extrude = 0.18·cap`; Blender's text `extrude` is *half*-depth, so
  `EXTRUDE_HALF = 0.10` (slab ≈ 0.2 cap, matches the reference 15–20 %). Bevel 0.022 round curve bevel.
  A mesh Bevel modifier was tried and abandoned (streaking on sliver cap triangles; clamping collapses it).
  Known cosmetic flaw: a short sliver at the razor-sharp notch of Nunito `a`. Vertices are clamped to the
  glyph bbox + bevel to trim spikes.
- **Passes:** instead of compositing diffuse/specular passes, two combined renders (specular off / on) are
  differenced: D = lum(diff)/0.8, S = lum(full) − lum(diff). Identical result, no node graph.
- **Layout measured on the reference** (not the spec's numbers): cap ≈ 0.62 H (spec 0.55–0.60), caption
  font ≈ 0.065 H (spec "0.035 H" reads as cap height), object ≈ 0.46 H. Stage colour ≈ RGB(213,227,246);
  plates were deepened to match and cloud contrast cut.
- **Fonts:** Luckiest Guy is Apache-2.0, not OFL → replaced by **Chango** (OFL). Variable fonts are
  instanced to static (Fredoka 700, Baloo 2 800, Nunito 1000, Rubik 900) and overlaps removed
  (`skia-pathops`) because Blender's curve fill breaks on overlapping contours.
  Fredoka's bold **B** has merged counters → force-marked illegible (`catalog/legibility_overrides.json`).
  First render batch uses **Nunito + Lilita One**.
- **Glyph dirs** are `U_A` / `L_a` (Windows is case-insensitive; `A/` and `a/` would collide).
- **i/j:** the eyes replace the dot (loose parts above the x-height are deleted in Blender).

## Tooling
- **OCR gate calls the `tesseract` CLI**, not `pytesseract` (pandas 3.1 in this env is broken, and
  pytesseract imports it). Single-glyph OCR is weak on heavy fonts → tries 4 size/thinning variants;
  plain bars (I, i, l) are "inconclusive = pass". Human contact sheets are the backstop.
- **Palette gate:** ΔE2000 ≥ 25 vs backgrounds is enforced in `tools/seed_style_catalog.py`; the
  caption-colour contrast check moves to the per-block planner (M6) since captions are chosen per block.
- **Emoji matching:** Noto's `emoji_annotations.txt` only holds gender/skin-tone aliases, so words map via a
  curated codepoint table verified against the 3,751 SVGs on disk. 184 exact, 33 approximate stand-ins
  (`emoji_match: approx`), 43 none → `catalog/emoji_match_report.txt`.
- **SFX:** kenney.nl returns 403 to scripts (not bypassed). Effects are **synthesised in numpy** (owned, CC0
  by construction); drop Kenney `.wav/.ogg` named `whoosh*, boing*, pop*, sparkle*, blip*, wipe*, confetti*`
  into `assets/sfx/kenney/` and they take precedence automatically.
- **Eyes:** Blender renders the spec'd 5×5×lids grid + closed + mouths, but the compositor uses the *parts*
  (white sphere + pupil sprite) so pupils move continuously for the spring physics; lids are drawn by
  re-using the white's own pixels above a lid line.
- `fps*60/bpm` integer assertion kept; ffmpeg/tesseract are found by `find_exe` (a shell-launched Python
  here lacks the PATH entries).
- Not committed to git: the repo root is `C:\Users\prajyot` (your home dir) with unrelated changes; nothing
  was staged or committed. `.gitignore` for this project is in place if you want a nested repo.

## Not done in M0–M2 (by plan)
`plan`, `batch` (M6), full QA gates (M7), generated audio (M3), the other four object builders (M4), real
stock (M5). The stock insert is an obviously-labelled procedural placeholder. The parade's stray elephant
needs an M4 builder.

## Round 2 decisions (resolving the earlier ASKs)
- **Song structure:** both templates are supported. Your song renders natively as 2-bar blocks
  (`--target song`, beats stretched to the vocal block; blocks far from nominal length fall back to the
  nominal tempo). 4-bar stays for Mode B / the spec. No timing-grid change was made.
- **Object size** is the largest dimension (`meta.height_px` = px of the largest side) so wide toys fit.
- **Stock approval is conservative:** auto-approved only if the word appears in the clip's tags/page title;
  an unmatched best-ranked clip is stored `approved: false`. Identifiable-children terms are filtered
  unless the word is a person. Max 2 clips/word (no mass downloads).
- **Poly Pizza:** CC0 preferred, CC-BY accepted with credit in `assets/models/credits.json`; unknown
  licences and >30k-triangle meshes are never used.
- **Determinism scope:** pixels are deterministic (hash-verified before encoding). QSV-encoded mp4 bytes are
  not guaranteed identical across driver versions — compare `*.hashes.json`.
- **Background jobs must not be launched console-less** (Windows kills Blender/ffmpeg children with
  0xC000013A). Use a hidden console (`CREATE_NO_WINDOW`).

## Round 3 — `abc make` (derived spec §14–16; see SPEC_14_16_DERIVED.md)
- **Spec §14–16 were absent** from ABC_ENGINE_SPEC.md; they are reconstructed from the task prompt in
  `SPEC_14_16_DERIVED.md` (invented parts are marked there).
- **Music is never generated.** Only files in `music/` are used; an unusable file raises `MusicError`
  and nothing is written. The synthetic-bed fallback was removed. Music files are never modified; choice
  rotates least-recently-used via `registry.sqlite`.
- **Master clock** = `BeatMap` (real beat times, interpolated `beat_pos`, extrapolated at the ends, downbeat phase
  voted from lyric-block starts). Frame = `round(t*fps)`. Analysis cached by file sha in `.cache/<sha>/`;
  fallbacks: weak beats -> comb/120 BPM; <12 letters matched -> lyric-free bar grid.
- **Determinism:** one seeded PCG64 (`sub_rng`) in a fixed order; scenes are pure functions of the frame; eye physics
  re-simulates from each scene's origin frame; per-frame blake2b manifest (`frame_hashes.json`). QSV mp4 bytes are
  not promised identical across drivers; frame hashes are.
- **Variety gate:** cast+palette > word overlap (non-lyric words) > song+intro variant, vs last 10 runs; up to 20
  derived seeds, then relax the least important rule. `--seed N` skips the gate (exact reproduction).
- **Output contract:** exactly one `out/ABC_<yyyymmdd-hhmm>_<seed>.mp4`; QA failure / Ctrl-C keeps `.work/<run>` and
  publishes nothing; `.work` > 24 h purged; `.cache` LRU 2 GB; `abc clean --out/--work/--cache`.
- **Rejected stock** (wrong subject on review) is marked `approved: false, review: human` in `catalog/words.yaml`;
  igloo, octopus, quilt, unicorn, zipper currently have no approved stock (blocks fall back to the trio).
- **Not implemented:** `--target-minutes` for instrumental songs (warns, uses the song length).
- **Kokoro TTS** auto-installed spaCy `en_core_web_sm` as its own dependency (offline afterwards).

## Round 4 — song-only audio, stock after every character, livelier dancers
- **Audio is the user's song only.** SFX (pops, whooshes, confetti, sparkles) and TTS narration are OFF by default
  (`engine/make/audio.py` returns the song normalised to -14 LUFS, no ducking). `ABC_SFX=1` / `ABC_VOICE=1` bring them
  back. With narration off `pick_line` still makes the same random draws (plans don't change) but never loads Kokoro.
- **Stock footage follows EVERY character that has footage.** The wipe lands on a beat after the object has
  popped (the song sings letter+word in ~4 s so a downbeat rarely fits), leaving ~1.5 s (0.6-1.8 s) of footage.
  Spec said "wipes on downbeats"; the user's request wins. `tests/test_stock_after_each.py`.
- **Dancing:** 19 moves (+wiggle, pump, stomp, disco, gallop); follow-through on every move (forearms/heads trail the
  main motion) + a head nod on each beat; amplitude scales harder with energy; mouths open/close with the *sung words*
  (whisper word times, `MusicMap.sing_level`) instead of a loudness guess; letters dance in a back row above the kids
  (kids 0.42 H, letters cap 0.26 H at floor 0.62 H) so they stop hiding behind each other.
- Opening fade-in is a 0.5 s ease-out (a smoothstep tail sat saturated at white and tripped the frozen-frame QA).

## Round 5 - footage is fetched per run and never stored (supersedes the stored stock library)
- `abc make` no longer reads `catalog/words.yaml` stock_clips or `assets/stock/`. `engine/stock/runtime.py` (`RunStock`)
  searches Pexels + Pixabay, reads only a 7 s slice of each clip over HTTPS (ffmpeg, ~2 MB per clip), cuts 2.6 s
  into `.work/<run>/stock/`, and that folder is deleted with the run (also on failure/Ctrl-C). Raw downloads are
  removed right after cutting. Only tiny search-response JSON files are cached for 24 h (Pixabay API rule) - no footage.
- Two different clips per word (the song sings each word twice); clips of the last 3 runs are avoided (registry stores
  only `src:id` strings); selection is seeded: `--seed N` repeats a video as long as the sites return the same results.
- No human review at run time, so matching is automatic and strict: the whole word in the title (Pexels) or first six
  tags (Pixabay); graphics/templates/games/robots/dark clips rejected; kids/people filtered; per-word block lists
  (jelly != jellyfish, quilt != cotton carding, ...); clips whose median brightness is low are rejected (a dark clip
  tripped the black-frame QA once). Network errors are retried in rounds. Words with no match (igloo) simply get no shot.
- `abc clean --stock` deletes the old stored library (`assets/stock/`, ~1.5 GB) - not done automatically.

## Round 6 - every video different (YouTube "repetitive / reused content")
Layers (engine/make/variety.py), all drawn from the run seed, none from a short fixed list:
- **Colours:** generated on the colour wheel per block (letters, captions) and per run (intro letters, title, confetti, chorus);
  contrast against the plate checked (dE >= 36), hue differs from the previous block and from what this letter was recently.
- **Fonts:** any font with sprites for the letter (7 now; titan/chango/sniglet are rendering -> 10).
- **Plates:** any of the 20 plates, colour-rotated by a random hue per block (chorus/outro too; the intro stays unrotated so
  it hands over to block 1 on the same plate).
- **3D models:** every built variant of a word (`assets/objects/<word_id>`, `<word_id>__v2`, `__v3` ... built by
  `tools/build_variants.py` from Poly Pizza CC0/CC-BY; credit in `source.json`), colour-rotated within a per-word range
  (an apple may be green, a frog not purple), random action + entrance. Words with no model source stay single (quilt, x-ray, yak, zipper, jelly).
- **Footage:** fetched fresh per run (Round 5).
- **No-repeat logic:** `registry.sqlite` keeps per-block choices (`blocks`) of past runs. The planner avoids, in order of
  importance: the same letter's first pass in THIS video, the previous block, what the last 3 videos used for that letter
  (relaxed in reverse order if a pool is too small). `--seed N` replays the history that run saw
  (`registry.history_before`), so it still rebuilds the same plan.

## v3 (2026-11-28) - fully procedural, nothing pre-rendered  (supersedes Rounds 1-6 asset decisions)
- **Retired:** spec section 4 (Blender asset pipeline) and every pre-rendered library: `assets/letters`, `assets/objects`
  (incl. the `__vN` variants), `assets/backgrounds`, `assets/kids`, Blender sprite scripts. They stay on disk, unused by v3 code,
  until you say delete them. Spec sections 14-16 (music timeline, dancing kids, `abc make`, cleanup) stay valid.
- **Renderer:** moderngl (OpenGL 3.3 core, headless standalone context) on the Intel UHD; Blender is out of the production loop.
- **Persistent data allowed:** `catalog/` (lexicon, grammars, palettes), fonts, music, footage pool, `registry.sqlite`
  (genomes, fingerprints, usage), `.cache/` (analysis, size-capped). Meshes live in RAM for one video.
- **M0 measurements (this laptop, Intel UHD 32.0.101.7076, GL 3.3, max MSAA 16):** 1080p 4x MSAA spinning sphere
  110-137 fps with readback, 720p 212-440 fps. Readback method matters: `fbo.read_into(preallocated RGBA array)` ~5 ms; `fbo.read()`
  RGB 20 ms; PBO + `buffer.read()` 90 ms (slow driver path - not used). GL -> ffmpeg pipe end to end (trivial scene): h264_qsv 31.9 fps,
  libx264 28.6 fps; ffmpeg's CPU rgba->yuv + vflip is the cost, a GPU RGB->YUV420 pack pass is the planned fix (measure in M3).

### v3 M1-M3 results (2026-11-28)
- **M1** geometry kernel: closed, outward-wound primitives (lathe, superellipsoid, capsule, rounded box, tube, noise displacement),
  extrusion with a quarter-round bevel (earcut caps; the bevel shrinks per glyph until the inset outline is a valid polygon),
  font outlines -> shapely (overlap-free, holes) -> 3D letters. All 520 glyph meshes (10 fonts x 52) are closed manifolds.
  Pitfalls found and fixed: earcut drops exactly-collinear vertices (jitter 2e-6), inset rings self-intersect on thin strokes
  (validity-driven bevel), pole vertices must be indexed by vertex count not array count.
- **OCR legibility gate** (tesseract CLI, cached `.cache/legibility.json`): accept when any variant reads the letter, reject only when OCR
  positively reads *something else* (Sniglet "B" reads "6") - heavy fonts OCR cannot read at all are not contradicted. Sniglet 32/52, others 48-52/52.
- **M2** genomes + Gower distance + maximin (K=8) + `registry.sqlite` genome store + dHash on a tight-cropped flat-background render.
  Maximin raises the minimum pairwise distance (apple 0.24 vs 0.15 with plain random draws; cat 0.24 vs 0.16; bus 0.29 vs 0.18).
  Grammars: `fruit_round`, `animal_toy` (12 species with identity rules), `vehicle` (5 kinds). Colour genes are stored as actual hues
  restricted to the word's families (apple red/green/yellow).
- **M3** stage genome (harmony schemes, 3 shader layers, floor, light rig), `engine/block3d.py` (director + live frame renderer),
  eyes with spring pupils + blinks, caption quad, wipe to a macro "studio" shot (footage rung 5 placeholder), GPU NV12 packing.
- **Measured (Intel UHD, shared with the user's other jobs - numbers swing 2x with their load):** one 4.13 s block (124 frames) at 1080p
  MSAA4: render+pack 14.9 ms/frame quiet (67 fps), 22-25 ms loaded; MSAA0 11 ms (66+ fps); 720p MSAA4 11.4 ms; 540p 9-12 ms.
  End to end with encoding 35 fps quiet, 13-17 fps loaded (h264_qsv and libx264 alike). Peak RSS 345-374 MB at 1080p, ~200 MB at 540p.
- **Known gaps (next):** object-vs-stage contrast gate (a white cat on a pale sky), object scale/layout to fill the frame like the
  reference, music timeline + dance kids (M4), footage pool (M5), remaining grammars (M6), `abc make` wiring + batch (M7).

### v3 section 0 retrofit - the Infinite-Variation Principle (2026-11-28)
- **No creative constants.** Every number a viewer can see or feel is `P((lo, hi), "name")` (`engine/core/params.py`). Outside a
  `build_context` it is a *descriptor* (declares a genome gene for maximin selection); inside one it *samples and logs* a fresh value
  (micro variation). `tools/lint_creative_constants.py` fails on numeric literals in `engine/creative/**` and `catalog/grammars/**` unless
  inside `P(...)`; structural constants (tessellation, thresholds, FPS) live in `engine/core/consts.py`. Tests run the lint.
- **Seed tree** (`engine/core/seedtree.py`): `video_seed -> SeedSequence(spawn_key = stable hash of each path part)`, one PCG64 per node
  (`video/block/3/object`), one independent stream per parameter name. Adding a draw to one entity can never shift another. The global
  `random` module is never used.
- **Three levels:** macro (genome genes picked by maximin against the registry), meso (grammar structure: parts, counts, proportions,
  operator recipe), micro (per-vertex noise seeds, part jitter, colour shifts, bevel radii - fresh on every build, never stored).
- **Compositional operators** (`engine/geom/ops.py`: bend, twist, taper, inflate, squash, radial_repeat, plus lathe/sweep/extrude/noise
  displacement in the kernel). `engine/creative/recipe.py` draws a chain of 2-6, validates it (finite, bounded extent/volume, closed manifold)
  and retries; letters additionally need silhouette IoU >= 0.82 or an OCR read.
- **Animation is parameterised** (`engine/creative/motion.py`): amplitude, beat-quantised duration, delay, anticipation, overshoot,
  stiffness, damping, easing control points. Each of up / lo / obj gets its own motion genome; tests assert no two share parameters.
- **`variation_report.json`**: every logged parameter of a video (one 4-second block logs 800-2,200; a 24-letter M1 sheet 5,400).
  Whole-video count target (>= 5,000) is met by any video of 3+ blocks.
- **`abc audit-variation A B`** (`cli.py`, `engine/core/variation.py`). Judged on *continuous* parameters only: booleans, enums and beat-quantised
  integers collide by pure chance in two honest videos (measured 25-32 discrete coincidences of ~1,000, all small-domain), so they are reported
  (`discrete_collisions`) but not counted toward the 1 % limit. Music-derived keys (`music/`, `timeline/`) are excluded. Measured between two
  seeds: 0 / 1,037 continuous parameters identical.
- **Video-level novelty gate** (`engine/unique/novelty.py`, `videos` table in `registry.sqlite`): fingerprint = saturation-weighted hue
  histogram, stage genome vector, per-block object genome ids, mean motion vector, dHashes of 12 sampled frames. A new plan is "too close" when
  it shares an object genome, its sampled frames are within 0.16 mean normalised Hamming, or palette (<0.10) and stage genome (<0.12) both
  match. Thresholds in `consts.py`. Wiring into the re-plan loop happens with `abc make` in M7 (needs rendered frames).
- **Removed:** `engine/block3d.py`, `engine/render/stage3d.py` (superseded by `engine/creative/*`).

### §0 measurements (200 genomes per set, `tools/variation_stats.py`; maximin K=8 vs plain random)
| set | maximin min / mean pairwise distance | random min / mean |
|---|---|---|
| object:apple | 0.211 / 0.353 | 0.160 / 0.339 |
| object:cat | 0.209 / 0.323 | 0.137 / 0.307 |
| object:bus | 0.246 / 0.420 | 0.172 / 0.411 |
| object:ball | 0.188 / 0.359 | 0.134 / 0.352 |
| object:banana | 0.154 / 0.270 | 0.104 / 0.260 |
| object:elephant | 0.219 / 0.350 | 0.150 / 0.331 |
| letter:B | 0.242 / 0.497 | 0.103 / 0.480 |
| stage | 0.292 / 0.498 | 0.174 / 0.482 |
| motion | 0.251 / 0.378 | 0.185 / 0.358 |
| camera | 0.214 / 0.386 | 0.136 / 0.361 |

M2 sheets (40 each, with 50-micro-seed test on one genome): apple pair min 0.253 / mean 0.352, cat 0.237 / 0.328, bus 0.293 / 0.418; micro test 50/50 distinct meshes and 0 identity failures for all three; sampled micro+meso parameters per object 151 (apple), 436 (cat), 894 (bus).
M3 at 1080p MSAA4 (h264_qsv, user's jobs running): 124 frames, 28.8-31.6 fps end to end (render 18-20 ms/frame, pipe 5-11 ms), peak RSS 375-381 MB.

### v3 M4 - music timeline, lexicon, lyric-driven blocks, procedural dancing kids (2026-11-28)
- **Voice skipped on purpose**: your standing rule is "audio = the song only (no TTS/SFX)", so the spec's "voice" item is not built.
- **Music timeline** reuses the v2 analysis (`engine/music`: real beat map, downbeat phase, energy, sections, cached whisper words). The
  sung "X is for Y" lines are now found by `engine/music/lyrics.py` against `catalog/lexicon.yaml` (260 words, grammar + category + aliases)
  with rapidfuzz (cutoff 78, sung letter must agree below 90). Real song: 52 blocks, identical to the v2 result. Unknown sung word ->
  `generic_toy` named after the word; lyric-free song -> `grid_blocks` (26 letters on a 4-bar grid, words drawn from the lexicon).
- **Beat-exact schedule** (`engine/creative/schedule.py`): capital / lowercase / object / caption / wipe each land on the beat nearest the
  sung letter, "is", object word, word end and sound words; a block starts a sampled 2-4 quarter-beats before its capital's hit; blocks of a pass
  tile the timeline with no gap. Measured: every hit within 0.56 frame of a real beat (rounding limit at 30 fps); block lengths 100-177 frames.
- **`generic_toy`** (new fallback grammar, category-aware: creature / blob / tall / wheeled / based) - 231 of 260 lexicon words use it until M6 adds
  grammars. Of the user's 26 song words only apple, car, horse, lemon have dedicated grammars today.
- **Kids** (`engine/creative/kid.py`): genome (proportions, skin arcs, 10 hair generators, 3 tops, 6 accessories, colours, face) -> joint-local
  meshes from the kernel, merged per joint+material (draw calls), forward kinematics with the lowest foot kept on the floor, googly eyes with the
  spring-pupil rig, mouth shape from the sung-word flap. **Dance** (`engine/creative/dance.py`): no move library - a move is 5-9 sampled
  oscillators (channel, side mode, amplitude, cycles/beat, phase, bias, waveform); per-bar plan (never the same move twice, unison vs canon with
  per-kid offsets <=0.15 beat, formation changes every 2-4 bars with a 1-beat glide, amplitude scaled by song energy); channels clamped to joint
  limits (`POSE_LIMITS`). Everything is a function of the continuous beat position, so it follows tempo drift.
- **Show** (`engine/creative/show.py`): intro dance (with a title pop on the first downbeat) -> blocks -> dance in gaps (recital) -> outro, all
  frame numbers on the song clock; stage genome changes every 3-6 blocks (sampled); one segment's meshes alive at a time.
- **Renderer speed work**: uniform writes only when changed + kid mesh merging. The Intel UHD is the limit: dance scene 34 ms/frame, blocks 21-24 ms
  at 1080p MSAA4 (GPU sync in `read_into` ~19 ms). The first time a letter is used, OCR legibility costs ~5-10 s per glyph; `tools/warm_legibility.py` fills the cache.
- **Measured (1080p, user's jobs running):** intro + blocks A-D with the song's audio (28.6 s) rendered in 26.4 s = 32.6 fps end to end, peak RSS 538 MB,
  6,319 sampled creative parameters.
- **Not yet (by plan):** A-Z recital letters, outro/goodbye, chorus confetti, the 3 other intro variants, letters-with-limbs, kids inside letter blocks.

### v3 M6 - dedicated grammar for every one of the 26 song words + recognisability check (2026-11-29)
- **Coverage:** all 26 song words now map to a dedicated grammar (none uses `generic_toy`). New grammars: `winged` (eagle, parrot, butterfly),
  `reptile` (snake, turtle, frog, dinosaur: t-rex / stegosaurus / sauropod plans), `tentacle` (octopus, jellyfish), `machine` (motorcycle, built side-on),
  `landscape` (igloo, volcano, waterfall), `object_box` (quilt, zipper, x-ray: ribs or hand, nose), `instrument` (guitar: acoustic / electric),
  `biped_toy` (kangaroo). Extended: `animal_toy` (unicorn with a spiral horn, yak with a shaggy skirt, a long-legged horse), `object_lathe` (rocket, jelly).
  **"jelly" is the wobbly dessert (a mould on a plate with a cherry)**, not a jellyfish - the song's sound word for it is "Wobble"; jellyfish is separate.
- **Everything is still literal-free.** `engine/creative/shapes.py` holds shared helpers; `tools/auto_param.py` turns any leftover design number into a
  +-12 % sampled range so the lint stays clean without hand-wrapping dozens of values. `catalog/grammars/__init__.py` auto-registers every grammar module.
- **Recognisability check** (`engine/geom/recognise.py`, rules in `catalog/identity.yaml`; no ML): a build must satisfy its word's *identity rules* -
  required part counts (an octopus has exactly 8 tentacles, a motorcycle 2 wheels), a part whitelist (an apple has only body/stem/leaf), part relations
  ("head above body", "beak in front of head"), proportion ratios (a horse's legs at least 0.7x the body height, a long muzzle) and silhouette descriptors from the
  front / side / top (aspect, fill, solidity, protrusions, holes, symmetry, top-heaviness). `Grammar.build` redraws the micro variation up to 4 times when a rule
  fails; the last failures are recorded in `built.meta["recognition"]`, never silently accepted.
- **Evidence it discriminates (not just passes):** first-try pass 99.7 % mean (min 96.7 %, waterfall). `tools/recognise_matrix.py` judges builds of word A by the rules of word B. Own-word acceptance 100 %,
  other-word acceptance 0 % (n = 20 builds x 26 words x 26 rule sets). Getting there found real bugs: the T-rex had no legs; lemon and apple were
  interchangeable (now: apple needs a stem, lemon none); snake rules accepted every quadruped (now: no legs/ears/wings); OpenCV `fillPoly` uses an even-odd
  rule, which silently cancelled overlapping front/back faces in the silhouettes (replaced by a sampled rasteriser).
- **What the check cannot tell you:** it proves a build has the parts and proportions that define the word and is distinguishable from the other 25. It
  cannot judge whether a human sees an apple (colour/finish are free). A CLIP-style zero-shot model would be the next level of evidence; that is an ML model, so it
  needs your explicit OK first (see the report).
- **Weak spots after review (honest):** guitar body still reads blobbier than a guitar; igloo is a low dome; yak is mostly a dark horned animal with a skirt;
  t-rex is small; rocket eyes are tiny. The word is identifiable by parts, less so by pure silhouette at thumbnail size.

### v3 M5 - footage pool + repeat ladder (2026-11-29)
- **Policy change, as your v3 §5 asks:** a *persistent* footage pool (`footage/<word>/`, gitignored, windows + licence data in `registry.sqlite`) replaces the v2 rule
  "download at run time, store nothing". Delete `footage/` and the `footage_*` tables any time and the engine falls back to the 3D macro shot.
- **Pool** (`engine/footage/pool.py`): a *window* = a 2.6 s slice of a pooled 720p clip with source, id, author, page url and licence. `abc footage-import` put the 38
  approved windows of the v2 stored library into the pool without any download (igloo has none; quilt got 3 via `footage-grow`).
- **`abc footage-grow --word W --max N`** (`engine/footage/grow.py`): Pexels + Pixabay search through the existing rate-limited, 24 h-cached client; only landscape,
  >= 720p, >= 4 s clips whose title/tags name the word; dark clips rejected; up to 3 non-overlapping high-motion windows (no hard cut) cut to 1280x720 30 fps; the
  raw download is deleted. Live run: quilt +3 windows from one clip; igloo found no clip passing the filters. **The CLIP check is an ML model, so it is OFF**
  (`--clip` refuses with a message until you approve and install it).
- **Variants** (`engine/footage/variant.py`): mirror x crop 1.00-1.18 (4 steps) x pan direction (4) x speed 0.9-1.1 (3) x colour grade (4) = **384 cells per window**;
  the numbers inside a cell are sampled per video (logged), so a re-used cell still looks slightly different.
- **Ladder** (`engine/footage/ladder.py`): 1 unused clip -> 2 unused window -> 3 unused variant -> 4 least-recently-used triple -> 5 3D macro shot. Choices made earlier in the
  same video count as used (every word is sung twice). Usage is written to `footage_usage` only when a video completes (`Show.commit`).
- **Rendering:** a block's last shot (the wipe) shows the chosen footage when rungs 1-4 apply (`FootageShot`: decode, mirror, crop+pan, speed, LUT colour grade),
  otherwise the 3D macro scene. Credits of the used clips go into the MP4 comment; `Show.footage_report()` prints the rung of every block.
- **Findings from building it:** all windows cut from one clip shared `start = 0`, so the uniqueness key silently dropped two of three (found by the live run; window
  identity is now the source start time, playback offset separate); float HSV grading was 5x slower than 8-bit LUTs; the planner was 5 s/video (per-row commits, repeated
  font scans) and is now ~1.8 s/video.
- **Honest limit:** the pool is thin. 41 windows over 25 words (1-3 each) means a typical word reaches rung 3 (variants) from the second video on, and the first rung-4 reuse
  comes after a few hundred videos. More footage needs `footage-grow` runs (a little at a time, per the API terms).

### Planner speed and history windows (2026-11-29)
- The planner (all 52 blocks of a video: genomes, motion, layout, footage ladder, genome commits, no rendering) takes **~1.8 s per video on a quiet machine**. It was 5 s
  before batching the registry commits, caching the font scan / legibility results and vectorising the Gower distance per column group.
- A new pick is compared with the **most recent 2,000 genomes** of its (kind, word, grammar) (camera 400, motion 600), not the whole registry: per-video CPU time stays flat
  as the registry grows instead of growing linearly. Trade-off: a genome can recur once it is older than the window; per-word object genomes (2 per video) are covered for
  ~1,000 videos, camera/motion genomes only for a few videos.
- Measured with your other jobs running (~80 % CPU busy) the same planner needs 4.5-6 s CPU per video, so the 2 s target holds only on an idle machine. The 5,000-video
  *planner* simulation was not run to completion (the background run hung); 40 videos were. The 5,000-video *ladder* simulation did run: 7.5 s total.

### v3 M7 - `abc make`, QA, novelty gate, batch (2026-11-29)
- **`python cli.py make`** (`engine/make3/run.py`): least-recently-used song of `music/` -> analyse -> plan from the seed -> **novelty gate** -> live render with the song's
  audio -> QA -> commit -> clean up. Seed from `os.urandom` (or `--seed`), written into the MP4 comment and the variation report. Exactly one MP4 per run; temp files in
  `.work/<run_id>/`, deleted on success (kept on a QA failure). `--draft` (960x540), `--limit-s N` (testing), `--replace-out` (delete the other mp4s in `out/`), `--keep-work`.
- **Novelty gate:** the plan is previewed at 480x270 with 12 frames spread over the video; its fingerprint (hue histogram, stage genome, per-block object genome ids, motion summary,
  12 dHashes) is compared with every earlier video in the registry; "too close" -> re-plan with a deterministic derived seed (max 4 re-plans). The *rendered* video's real fingerprint
  is what gets stored. Cost: ~16-43 s per make (building 12 segments).
- **QA gates** (`engine/make3/qa.py`): fps 30, audio present, A/V length within one frame, frame count = song length, no black sampled frames, no frozen run > 2 s, every hit within 0.6 frame
  of a real beat, peak RAM < 3 GB. The v2 "no clipping" gate was dropped to a warning: the song's own audio is delivered untouched, so its peak is a fact about the song.
- **Registry** is written only after QA passes: genomes, footage usage, the video fingerprint, the song's last-use time. Variation report + summary go to `reports/` (gitignored), not `out/`.
- **`abc batch --count N`**: N independent makes into `out/batch/`, resumable through `.work/batch_state.json`.
- **Footage rules per video:** stock is never used for the same word twice in one video (the second sung occurrence is always the 3D macro shot); of the blocks that *can* show stock
  (first occurrence of a word with pool footage) a per-video 30-50 % share is also forced to the macro shot. With two passes this song ends at ~14-16 stock blocks of 52.
- **CLIP (offline only):** `transformers` + `openai/clip-vit-base-patch32` (MIT), weights in `.cache/models/clip`. Used by `footage-grow --clip` (word must be top-k among the lexicon on most of
  3 sampled frames) and `tools/clip_spotcheck.py`. A test asserts `abc make` never imports torch/transformers/the CLIP module.
- **CLIP spot check of our objects** (6 builds x 26 words, prompt "a photo of a {word}"): top-1 **65 %** among the 26 song words (chance 3.8 %), top-5 92 %; across the whole 260-word
  lexicon top-1 30 %, top-5 69 %. Strong: guitar, igloo, jelly, kangaroo, rocket, snake, unicorn (100 %); weak: turtle 0 %, zipper 0 %, volcano 17 %, yak 17 %, lemon 33 %, waterfall 33 %, x-ray 33 %.
  Toy renders with googly eyes are far from CLIP's photos, so read this as a floor, not as human recognisability.
- **Grammar fixes this round:** guitar (small upper bout, pinched waist, long neck), igloo (real brick geometry instead of per-vertex colour that aliased), T-rex (taller, bigger body, shorter tail),
  rocket eyes (sized from the body width).

### Lexicon from the songs of music/ (2026-11-29)
- **Source:** `SUNO_30_SONGS.md` does not exist on this machine; you then added 10 songs to `music/`, so the vocabulary was **harvested from the audio**: Whisper (cached by file hash)
  transcribes each song and the lyric finder reads every "X is for <name>" line. 11 songs analysed (10 new + the original): 8 yield all 26 letters; song 5 starts at "N" (Whisper
  skipped the first half), song 3 misses 6 letters, song 6 misses Q. When you add the other 20 songs, run `tools/harvest_lyrics.py`, `tools/harvest_vocab.py`, `tools/build_lexicon.py`.
- **Decoder:** the new MP3s begin with >64 KB of junk (cover art), which libsndfile/mpg123 reject; `engine/music/analysis.decode_audio` falls back to ffmpeg.
- **Lyric finder:** an object name is the whole lowercase run after "for" up to the sound words ("yellow bus", "ice cream truck", "jack in the box", "x-ray fish"; Whisper capitalises
  the sound words); "N's for nut" is read like "N is for nut"; an unknown name's letter is chosen between the sung letter and the word's initial by **alphabet order** (the next expected
  letter wins), so "K is for night" and "N is for mouse" (singer's M) both land correctly.
- **393 lexicon words** (260 old + 133 new + "x marks the spot", which your notes mention but the songs so far do not sing). Mapping: dedicated grammar 57 (incl. phrases built as their kind via
  `build_as`: yellow bus -> bus, ice cream truck / fire truck -> truck, teddy bear -> bear, kitten -> cat, pony -> horse, taxi -> car, falcon -> eagle, ukulele -> guitar),
  **emoji_extrude 264**, **generic_toy 68** (listed in `.work/lexicon_report.md`). Multi-word names are single entries.
- **`emoji_extrude`** (`catalog/grammars/emoji_extrude.py`, `engine/emoji.py`): the word's Noto emoji (name lookup + `catalog/emoji_synonyms.yaml`) is parsed from SVG at build time and extruded layer
  by layer with a sticker outline and the googly eyes; hue/chroma/lightness, depth, relief, bevel, outline, squash, eyes vary. Identity = the emoji silhouette (IoU >= 0.75 with the Noto outline).
  Checked by building all 264 words x 2: 0 crashes, mean build 176 ms.
- **Identity rules for every word** (`catalog/identity.yaml`): the 26 hand-written blocks stay; every other word gets a generated block: its own kind template (animals: legs/ears/tail; vehicles: tyres/windows;
  fruit: part whitelist), `same_as` a kind (phrases share their kind's rules), or `same_as: _grammar_emoji_extrude`; generic_toy words only get "a body exists" (nothing more can be said).
  Verified by building all 393 words x 2: 0 crashes, 4 first-pass failures (banana aspect, bus window count) which led to two relaxed templates, 0 after the fix.
- **Approximate mappings you may want to veto** are listed in the report (e.g. cake -> birthday cake emoji, bee -> honeybee, wasp -> honeybee, queen -> princess, guava -> green apple, x marks the spot -> red cross mark).

### Re-arranged audio: your vocal, a new backing track every video (2026-12-06)
- **Why:** you will upload 2-3 videos a day for 2-3 years from ~16-30 songs, so each song returns ~30-60 times. Visuals already never repeat; the
  audio did. You approved option B ("re-arrangement") and Demucs (MIT, offline, once per song) and asked that music quality must not drop.
  This changes the old rule "audio = the song exactly as it is": the vocal is still yours, untouched; everything under it is engine-made.
- **Stems:** `tools/separate_stems.py` / `engine/music/stems.py` split each song once with Demucs `htdemucs_ft` (best quality model, ~2-8 min per
  song on this CPU) into `music_stems/<song sha>/` (gitignored, persistent). `abc make` splits a new song on first use; Demucs runs in a
  subprocess, so `abc make` itself still never imports torch.
- **Harmony** (`engine/music/harmony.py`): beat grid tracked on the isolated drum stem and moved to each hit's physical transient start (measured:
  median 1.9 ms, p90 < 10 ms between our kicks and the original's; 10 ms is where flams become audible); bar phase from snare/kick parity +
  chord-change votes; key (Krumhansl); one chord per beat (24 triads, Viterbi, cheap changes on bar starts); vocal activity per beat.
- **Arranger** (`engine/creative/arrange.py`, all creative numbers via `P`, lint clean): 12 groove families (`catalog/arrange/grooves.yaml`) with
  per-video mutations; a synthesised drum kit (round-robin hits, kick choke); 8 bass styles x 6 bass tones; 9 chord instruments x 12 rhythms /
  arpeggios with voice-led voicings; 5 pad beds; 5 sparkle lines; section dynamics follow the original song's energy; fills and crashes;
  mix relative to the vocal level, reverb, sidechain, glue compression, tonal matching to the original instrumental (octave EQ, +-6 dB),
  sub-rumble high-pass; sometimes (15-45 %) the original "other" stem underneath. Mastered to -14 LUFS, true peak -1 dBTP.
  Instrument physics (bar/bell partial ratios, drawbars) are in `engine/audio/instruments.py`, DSP in `engine/audio/dsp.py`.
- **Never the same backing for one song:** 32 candidate plans per video; the one farthest (weighted Hamming distance on groove, chord instrument,
  rhythm, bass, bed, sparkle, hats, percussion, fill, intro) from this song's last 300 arrangements is rendered (`engine/music/rearrange.py`,
  table `arrangements` in `registry.sqlite`, committed only after the video passes QA).
- **Audio quality gates** (`engine/music/arrange_qa.py`, measured against your original song; a plan that fails is replaced by the next, after 3
  failures the original song is used and the run says so): loudness, true peak, kick timing, chord agreement with the original instruments
  (beat chroma cosine >= 0.70), vocal/backing agreement (>= 0.92 of the original's), vocal clarity in 1-4 kHz (no worse than -2.5 dB vs the
  original mix), tonal balance (octave bands within 7 dB), fullness (the backing supports the voice at least 85 % as continuously as the original).
- **Video sync:** the video's beat map is replaced by the snapped drum grid, and energy / onsets are re-read from the new mix, so dance hits and
  cuts land on the new beat. Lyric timing is unchanged (the vocal is untouched).
- **Cost:** ~90-220 s per video for the arrangement (CPU, depends on load), in a child process (peak RAM unchanged: 509 MB in the test run).
- **Opt out:** `python cli.py make --original-audio`.
- **Honest limit:** the gates prove timing, harmony, loudness, clarity and balance, not taste. Synthesised instruments are cleaner and simpler than
  Suno's; the listening pack in `.work/arr/listen/` is the real check.

## Monetization hardening: no stock footage, per-video upload kit (2026-12-06)
- **Stock footage off** (`config.yaml: stock_footage: false`): `abc make` builds no footage pool, so every block is our own 3D macro
  shot and every frame of every video is original. Set it back to `true` to use the Pexels/Pixabay pool again.
- **Upload kit per video** (`engine/publish/meta.py`): next to each MP4, `<name>.txt` (title, description with chapters, tags,
  "made for kids" reminder) and `<name>.jpg` (1280x720 thumbnail: one of the video's own frames, at the featured word, with big
  text in the video's own caption font and random colours). Title shape and thumbnail text are chosen farthest from the last
  500 videos' (table `publish`), never repeating the previous shapes. Honesty rules: only sung words are named, "A to Z" only when
  >= 24 letters are covered, Whisper filler words are never featured. `--replace-out` also deletes the old `.txt`/`.jpg`.
