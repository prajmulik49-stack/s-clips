# ABC Phonics Video Engine — Reverse-Engineering + Build Spec

Reference analysed: `ABC_Phonics_Song...mp4` — 1280×720, 25 fps, 245.3 s, AAC 44.1 kHz.
Music measured at **~117–120 BPM, 4/4** (librosa beat track, 485 beats). 1 beat ≈ 0.5 s, 1 bar ≈ 2 s.

---

## 0. TL;DR — the architecture

**"Render once in Blender, compose forever in Python."**

1. **Blender (bpy, headless, run once):** render every *glyph × font* as a 3D still / short loop in **neutral white plastic**, saved as *light passes* (diffuse light + specular + alpha) — not final colours. Also render 3D objects (apple, ball…), background plates, and eye sprites.
2. **Python compositor (numpy + ffmpeg pipe):** recolours letters per pixel at compose time (`rgb = colour × diffuse + specular`) → 10 colours cost zero extra renders. Does all motion in 2D (drop-in, squash/stretch, sway, slide, pop), eyes/blinks/look-at, captions, transitions, stock-clip inserts.
3. **Timeline = beat grid.** Every visual event is placed on a bar/beat. Audio and video are both generated from one `timeline.json`, so sync is exact and deterministic.
4. **Variation engine:** `video_seed → manifest.json` (font, palette, word, object, background, stock clip, entrance style, transition…) → `render(manifest)` is a pure function. Same seed = identical video. Registry blocks near-duplicates.

Why not render whole videos in Blender: an 8-min video at 30 fps is ~14,400 frames. Even on a GPU that's hours per video; on an i5 / 8 GB / no-GPU laptop it isn't viable. Pre-rendered assets plus 2D compositing takes about 15–30 min per video on that laptop. **Everything runs on your laptop. No AI 3D generation, no cloud GPU.** Objects come from emoji-SVG extrusion, parametric lathe recipes and free CC0 libraries (§4.4).

---

## 1. Reverse-engineered reference

### 1.1 Global timeline (measured scene cuts)
| Time (s) | Segment |
|---|---|
| 0.00–4.32 | **Intro** 2D: purple cloud sky, grass and daisies, water strip, a flying bee, letters A/B/C fly in and bounce, "SONG'S" logo pops in |
| 4.32–12.88 | **Letter parade** (A→F, plus a stray elephant): each letter drops in at left, slides right, exits right. ~1.3 s per letter, overlapping |
| 12.88 → ~238.8 | **26 letter blocks**, nominally **8.0 s = 4 bars** each (some drift and duplicated segments, which point to a manual NLE edit, e.g. "F f" and "P P/Q Q" repeats) |
| last block | Zebra stock footage + animated **Subscribe button → cursor click → "Subscribed" + bell** end card |

### 1.2 Anatomy of ONE letter block (measured on "B", t0 = 20.88 s)
Beat numbers assume 120 BPM, beat 1 = t0.

| t (s) | Beat | Event |
|---|---|---|
| 0.00 | 1 | Caption `B is for baby` appears (bottom-centre). Empty stage |
| 0.04–0.32 | 1 | **Uppercase B drop-in** from above frame, ~7 frames @25 fps, gravity ease-in, slight tilt |
| 0.32–0.40 | 1–2 | **Landing**: squash, then rebound, then settle. Contact shadow and floor reflection appear |
| 0.40–0.90 | 2 | **Face pop**: eyes scale in *closed* (lines), then open (wake-up blink). Smile with tongue |
| 1.20–1.60 | 3–4 | **Object enters** (baby drops in from top-right, lands, walks) |
| 1.80–2.00 | 4 | **Whip reset**: everything slides off left (fast pan) |
| 2.00 | 5 (bar 2) | Caption swaps to `B b baby`. **Uppercase re-drops** at left |
| 2.60–2.80 | 6 | **Lowercase b drops** in at right (same physics) |
| 3.20–3.60 | 7–8 | **Object pops in** between the letters, growing from tiny at floor level to full size (overshoot) |
| 3.60–6.00 | 8–12 | **Hold trio**: blinks, pupils look at the object, object idles (turns, walks, dances), letters sway slightly |
| 6.00–6.16 | 13 (bar 4) | **Shape-wipe transition**: diagonal multi-colour bands (cyan/yellow/red/white), ~4 frames |
| 6.16–8.00 | 13–16 | **Stock footage** of the real object (baby crawling, real apples, diamonds…), full-frame, no caption |
| 8.00 | next bar 1 | **Hard cut** to the next letter's empty stage |

Block = **1 bar "X is for Y" + 2 bars trio "X x Y" + 1 bar real footage**.

### 1.3 Stage / look
- **Background:** high-key, very bright soft blue-white gradient, like a defocused sky or horizon. Almost no detail.
- **Floor:** glossy white. Visible **mirror reflection** of letters (~20–30% opacity, fading downward) and a soft **contact shadow**.
- **Camera:** static, slightly low, **telephoto** (little perspective distortion). Because of this, 2D repositioning of pre-rendered sprites looks correct.
- **Letters:** thick extrusion (~15–20% of cap height), small bevel, **glossy saturated plastic** with a strong rim/spec highlight on the bevel. Rounded bold sans fonts.
- **Layout (fraction of frame):** baseline y ≈ 0.82 H. Cap height ≈ 0.55–0.60 H. Phase 1: uppercase centred x ≈ 0.27 W, object x ≈ 0.68 W. Phase 2: uppercase x ≈ 0.22 W, lowercase x ≈ 0.76 W, object x ≈ 0.50 W.
- **Caption:** bottom-centre, baseline y ≈ 0.955 H, size ≈ 0.035 H, rounded bold font. Letter in one colour (red/purple), word in another, and the **colours swap on each beat** (shimmer).

### 1.4 Eye and mouth rig ("how the eyes sit on the head")
- Two **white spheres** (googly eyes), each diameter ≈ **0.11 × cap height**, slightly overlapping (centre spacing ≈ 0.9 d). They sit **on the top edge of the glyph, bulging above it** (eye centres ≈ 0.15 d below the top surface).
- **Pupils:** black, ≈ 45% of the eye diameter, offset toward the look target (the object) or the camera.
- **Mouth:** small black D-shaped smile with a red tongue, ≈ 0.6 d below the eye centres, on the front face.
- **Anchor rule (observed):** eyes sit on the **left-most top peak** of the glyph.
  - A → apex
  - H, K, I, T → top of the left stem
  - V, W, X, Y → top of the left arm
  - B, D, E, F, P, R → on the flat top, about 35–45% from the left edge
  - C, G, O, Q, S → top of the arc, near centre
- **Blink:** closed lid = a horizontal line. Blinks every ~1.5–3 s, and on the "wake" right after landing.
- See §4.2 for the deterministic algorithm.

### 1.5 Words used in the reference (A–Z)
apple, baby, candy, diamond, elephant, fairy, glasses, hand, igloo, jelly, keyboard, ladybug, monkey, needle, orange, pony, queen, rainbow, spider, tiger, umbrella, violin, whale, xylophone, yoyo, zebra.
Some objects have faces (apple, ladybug, letter-style eyes on objects). Some don't (diamond, with sparkle stars; orange).

### 1.6 How the channel most likely makes it
- A reusable **3D alphabet rig** (C4D/Blender/AE Element 3D) with a face rig parented per letter.
- **Stock or AI 3D characters** per word.
- **Pexels/Pixabay clips** for the real-object shot.
- A **template timeline** in Premiere/CapCut, with a transition preset and a subscribe end-card pack.
- The editing errors (duplicated letters, timing drift) show they assemble it manually. Your engine will be frame-exact.

---

## 2. Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Frame rate | **30 fps at 120 BPM → 15 frames per beat** (integer) | The reference's 25 fps gives 12.5 frames per beat, so beat-snapping drifts. Rule: `fps*60/BPM` must be an integer |
| Resolution | 1920×1080 final, 960×540 drafts | |
| Letter 3D | **v1: 3D stills** (front + ±15° yaw = 3 views) per glyph×font. **v2:** 30-frame yaw/tilt loops | The reference letters barely rotate in 3D; motion is 2D-like. v1 = 1,560 sprite-sized renders total, which runs **overnight on your laptop** |
| Colour | Render **white**, store **diffuse-light, specular, alpha** passes, recolour in numpy | 10 palettes × 520 glyph-fonts with no re-render; physically plausible highlights stay white |
| Object colour | `recolorable: true/false` per object | A blue apple teaches the wrong thing. Only free-colour objects (ball, balloon, car, kite, umbrella, yo-yo, hat, gift…) get recoloured |
| Eyes | **Separate 2D layer** composited at the glyph's head anchor (exported from Blender) | Blinks, look-at and lip-flap become procedural; the letter render stays recolourable |
| Motion | 2D transforms with easing and a spring solver in the compositor | Cheap and deterministic |
| Reflection | Fake: flip sprite, opacity 0.25, vertical fade, 2 px blur | Matches the reference look, zero render cost |
| Audio | Timeline-driven: **instrumental bed + per-(letter, word) vocal phrases** placed on the beat grid | Lets "A for airplane" exist. A fixed song only supports its own lyric words |
| Stock | Curated **local library**, CLIP-verified and human-approved, then picked by seed | Live API results change, so live picks wouldn't be deterministic. Pixabay forbids systematic mass downloads |
| Encoding | numpy frames → `ffmpeg -f rawvideo` stdin → **`h264_qsv`** (Intel Quick Sync hardware encoder in your iGPU) with `libx264 -preset veryfast -crf 18` fallback | Avoid moviepy for the main loop (slow, memory-heavy on 8 GB). Quick Sync makes encoding nearly free |
| Compute | **100% laptop: i5, 8 GB, Intel iGPU, no GPU. No AI 3D models, no Colab.** | Everything is designed around this |
| Determinism | `seed = sha256(channel_salt + video_index)`, numpy `PCG64`, fixed draw order, manifest saved | Re-render is byte-for-byte identical in pixels |

---

## 3. Asset catalog (data model)

`catalog/words.yaml` — one entry per (letter, word):
```yaml
- id: a_apple
  letter: A
  word: apple
  phonics: short        # short | long | other | end-position (for X)
  category: food        # food | animal | vehicle | object | nature | person | instrument
  model_source: lathe_kit  # emoji_toy | lathe_kit | library | polypizza | sketchfab | primitive
  model_ref: fruit_round  # emoji codepoint (1f34e), kit recipe name, or library file
  object_model: objects/a_apple/model.glb
  object_face: true     # add googly-eye rig to object
  object_head_anchor: [0.0, 0.0, 0.92]   # normalized, where eyes go on the object
  recolorable: false
  object_action: hop    # pop_in + idle: hop|sway|spin|walk_bob|wiggle|sparkle
  stock_queries: ["red apple fruit", "apples on table", "apple tree fruit"]
  stock_clips: []       # filled by stock pipeline: [{path, src, id, start, score, approved}]
  tts_text: {line1: "A is for apple", line2: "A, a, apple"}
```

`catalog/fonts.yaml`: 10 OFL fonts, each with a `legible: {A: true, a: true, ...}` map produced by the OCR gate. Prefer fonts with a **single-storey a and g** (e.g. Andika, which is designed for literacy). Candidates: Fredoka, Baloo 2, Nunito Black, Lilita One, Titan One, Luckiest Guy, Paytone One, Rubik Black, Sniglet, Andika Bold.

`catalog/palettes.yaml`: 10 palettes. Each is a list of saturated colours (HSV S ≥ 0.75, V ≥ 0.7), validated for ΔE2000 ≥ 25 vs background and vs caption colour.

`catalog/backgrounds.yaml`: ~20 Blender-rendered plates (sky hue, floor tint, pastel/sunset/day), optionally with a slow cloud-drift loop.

### Starter word list (10 per letter — verify stock and model availability)
A: apple, ant, alligator, airplane, astronaut, avocado, anchor, ambulance, arrow, axe
B: ball, baby, banana, bear, bus, butterfly, balloon, bee, boat, bird
C: cat, car, cake, cow, carrot, camel, candy, cup, crab, cupcake *(hard C only)*
D: dog, duck, drum, dinosaur, dolphin, donut, doll, deer, diamond, dragon
E: elephant, egg, eagle, envelope, engine, earth, ear, eel, eggplant, emu
F: fish, frog, flower, fox, fire truck, flamingo, fan, feather, fork, football
G: giraffe, grapes, goat, guitar, gift, gorilla, glasses, goose, globe, grasshopper *(hard G)*
H: horse, hat, house, helicopter, hen, hippo, honey, hammer, heart, hedgehog
I: igloo, insect, iguana, ink, inchworm, ice cream, island, ice cube, iron, ibex
J: jellyfish, juice, jeep, jacket, jam, jar, jet, jaguar, jelly, jigsaw puzzle
K: kite, kangaroo, key, koala, king, kitten, kiwi, kettle, keyboard, koi fish
L: lion, lemon, leaf, ladybug, lamp, lollipop, ladder, lizard, lobster, laptop
M: monkey, moon, mouse, mango, milk, mushroom, map, motorcycle, muffin, mittens
N: nest, nut, nose, net, noodles, necklace, nail, narwhal, needle, newt
O: octopus, orange, owl, ostrich, onion, otter, ox, olive, oven, ocean
P: penguin, pizza, pig, parrot, pumpkin, pear, panda, pencil, pineapple, piano
Q: queen, quilt, quail, quokka, question mark, quill, queen bee, quarter, quartz, quince
R: rabbit, rainbow, robot, rocket, rose, ring, rhino, radish, raccoon, rooster
S: sun, star, snake, strawberry, sock, ship, spider, seal, sandwich, snail
T: tiger, tomato, train, turtle, tree, truck, teddy bear, toothbrush, tent, tractor
U: umbrella, unicorn, ukulele, unicycle, uniform, sea urchin, utensils, UFO, urn, umpire
V: violin, van, vase, volcano, vegetables, vulture, vest, vacuum cleaner, vine, viola
W: whale, watermelon, watch, wolf, worm, wagon, window, wheel, walrus, waterfall
X: xylophone, x-ray, x-ray fish, xerus, xmas tree, box*, fox*, ox*, six*, taxi* (*`phonics: end-position`)
Y: yo-yo, yak, yacht, yogurt, yarn, yam, yolk, yoga, yeti, yardstick
Z: zebra, zoo, zipper, zucchini, zero, zigzag, zeppelin, zinnia, zither, zebra finch

Phonics mode filters to `phonics in {short, hard}` so the first sound matches the letter's main sound.

---

## 4. Blender pipeline (`blender/`, run with `blender -b -P script.py -- args`)

### 4.1 Letter renders — `render_letters.py`
- For each font and each glyph in A–Z, a–z: `bpy.ops.object.text_add`, set font, `extrude = 0.18*cap`, `bevel_depth = 0.02*cap`, `bevel_resolution = 4`. Convert to mesh. Origin at bottom-centre of the glyph bbox (baseline). Normalize so **cap height = 1.0** (lowercase keeps its x-height ratio relative to its font's cap height).
- Material: Principled, base colour **white (0.8)**, roughness 0.25, specular 0.5, clearcoat 0.3.
- Lighting: fixed, **white lights only** (key softbox top-left, fill, rim back-right, white world at low strength). This is required for luminance-only recolour.
- Camera: 85–100 mm equivalent, slightly below glyph centre, looking slightly up. Transparent film.
- **Render engine:** **EEVEE** on the Intel iGPU (default, ~1–3 s per sprite). Fallback: Cycles CPU, 32 spp + OIDN denoise (OIDN runs on CPU). Choose with `--engine`.
- **Sprite-sized renders:** render only the glyph's bounding box at the largest on-screen size it will ever be (≈ 768×768 for 1080p). Never render full frames for assets; that's 3–4× faster.
- **Passes:** Diffuse Light (→ `D`), Specular Light (→ `S`), Alpha. **No shadow render:** contact shadows are made in 2D from the alpha (squash vertically to 12%, blur, 35% opacity). That's cheaper and matches the reference's soft shadow.
- **Output per (font, glyph, view):** one 16-bit PNG `R=D_lum, G=S_lum, B=0, A=alpha`. Views: `front`, `yaw-15`, `yaw+15`. v2 adds 30-frame loops.
- **Head anchor export:** Empty at the head point (§4.2). Write its projected 2D pixel position + per-pixel cap-height scale to `meta.json` via `bpy_extras.object_utils.world_to_camera_view`. For loops, export it per frame.
- **Legibility gate:** render a flat black-on-white still per glyph and run `pytesseract` (single-char psm 10). If OCR fails, set `legible=false` and the variation engine never picks that font for that glyph. Also produce a contact sheet per font for human review.

### 4.2 Head-anchor algorithm (deterministic)
1. Get the glyph's 2D outline (fontTools or the Blender curve before extrusion). Drop small disconnected components above the x-height for i/j (the dot). **For i and j, the eyes replace the dot.**
2. Sample the **top contour**: for each x column, `top(x)` = max y of filled region.
3. Peaks = x-ranges where `top(x) ≥ max_top − 0.04·cap`. Take the **left-most peak plateau** `[x0, x1]`.
4. `width = x1 − x0`. If `width ≥ eye_pair_width` then `head_x = x0 + 0.4·width`, clamped so the pair fits. Otherwise `head_x = (x0+x1)/2`.
5. `head_y = top(head_x) − 0.15·eye_d`. `head_z` = front face.
6. `catalog/eye_anchor_overrides.json` allows per (font, glyph) manual fixes. The algorithm is the default; overrides win.
7. Verify by rendering a debug contact sheet of all 52 glyphs × fonts with red dots at the anchors.

### 4.3 Eye/mouth sprite set — `render_eyes.py`
Pre-render 3D eye spheres (white glossy + black pupil) as RGBA sprites:
- pupil directions on a 5×5 grid
- lid states: open, half, closed-line
- mouth states: smile, open-smile (for lip-flap)

The compositor picks sprites per frame. Scale = 0.11 × cap height in pixels.

### 4.4 Objects — no AI, all CPU-friendly (`blender/objects/`)
Every object goes through one of five **builders**. All produce the same house style: glossy toy-plastic, rounded bevels, and the same googly-eye rig as the letters, so objects and letters look like one world.

| Builder | How it works | Covers |
|---|---|---|
| **1. Emoji Toy Forge** (`emoji_toy.py`) — the main builder | Take the layered **Noto Emoji SVG** for the word (Apache-2.0, 3,600+ vector emoji). Import it into Blender as curves. Extrude each colour layer, stacking front layers slightly forward (z-step ≈ 0.02) so details sit on top like a toy. Add a round bevel, plus Solidify → Subdivision for an "inflated / puffy" look. Use flat SVG fill colours on the glossy toy material. Use **Fluent Emoji** (MIT) colour SVGs as an alternate design, which gives a second variant of the same word. Strip gradients: use the stop colour with the largest area | ~200 of the 260 words: ant, airplane, baby, bear, bus, butterfly, cat, car, crab, dog, dolphin, elephant, fish, frog, giraffe, guitar, horse, kite, lion, monkey, octopus, penguin, pizza, rabbit, rocket, snail, tiger, train, unicorn, whale, zebra… |
| **2. Lathe Kit** (`lathe_kit.py`) | Parametric recipes from a 2D profile curve + Screw modifier, plus small parts (stems, leaves, handles, sprinkles). Gives real round 3D volume, which looks better than extruded emoji for round things | apple, orange, tomato, lemon, pear, pumpkin, onion, egg, cupcake, ice cream, cup, vase, jar, drum, yo-yo, donut, balloon, ball, globe, igloo, mushroom, bell, urn, lollipop |
| **3. Library** (`import_library.py`) | Index the free CC0 packs you download once: **Quaternius** (rigged animals with Idle/Walk/Run/Jump clips), **Kenney**, **KayKit**. Re-shade to the house material | animals that should **walk** (dog, cat, horse, cow, pig, fox, deer, wolf…), vehicles, furniture, food |
| **4. Poly Pizza / Sketchfab** (`sources/*.py`) | API search, then you approve each model. CC0 preferred; CC-BY gets a credit line | rare words (xylophone, zither, quokka, narwhal…) |
| **5. Primitive** (`primitive.py`) | Built from Blender primitives + bevel | star, heart, moon, sun, zero, zigzag, question mark, arrow, diamond (faceted gem), rainbow (concentric extruded arcs) |

**Pick order per word:** Lathe Kit (if the shape is round) → Emoji Toy → Library → Poly Pizza/Sketchfab → Primitive.
Two builders for the same word = two variants for free (e.g. an `emoji_toy` dog and a `library` dog).

**Animation without rigs or AI** (CPU-cheap):
- **3D (rendered once):**
  - a 24-frame turntable (15° steps) for spins and yaw-sway
  - for Quaternius animals, their own Idle/Walk/Jump clips (~24–40 frames each)
- **2D (in the compositor, free):** hop on parabolic arcs, squash/stretch, wobble (sine shear), tilt, pop-in, walk-in (translate + bob), plus the googly-eye physics from §13.

**Outputs per object:** turntable frames + front still + clips, sprite-sized (512–768 px). Recolorable objects use D/S/alpha passes; others use plain RGBA. Also `meta.json` with head anchor, floor point and pixel scale.

### 4.5 Backgrounds — `render_backgrounds.py`
~20 plates: gradient world plus a defocused sky HDRI or procedural clouds, glossy white floor plane, horizon blur. Optional 10 s seamless cloud-drift loop. 1920×1080.

**Compute budget (your laptop, EEVEE on Intel iGPU, sprite-sized, resumable — skips finished files):**

| Asset | Frames | Time |
|---|---|---|
| letters v1 (10 fonts × 52 glyphs × 3 views) | 1,560 | ~1–2 h |
| objects (≈ 260 × 25) | ~6,500 | ~3–5 h |
| animal clips (≈ 30 × 3 × 30) | ~2,700 | ~1–2 h |
| eyes + backgrounds | ~150 | minutes |
| **Total, one time** | | **≈ 2 overnight runs** |

After that, each video is compositor-only: ≈ 15–30 min per 8-minute 1080p video (2 worker processes + Quick Sync encoding).

Check that EEVEE runs on your iGPU (Blender needs at least OpenGL 3.3; update the Intel driver). If it doesn't:
- letters fall back to Cycles CPU (~4–6 h overnight)
- objects use a 12-frame turntable + front still

---

## 5. Python compositor (`engine/compose/`)

### 5.1 Core
- `Layer` objects with `z`, a `frames(t) → (rgba_uint8, x, y, scale, rot)` generator, and a blend mode. Per frame: background → shadows → reflections → sprites → eyes → captions → transition mattes.
- **Recolour:** `rgb = clip(colour_lin * D + S)`, computed in linear space and converted back to sRGB. Cache recoloured sprites in an LRU keyed by `(font, glyph, view, colour)`; memory budget ≤ 2 GB on an 8 GB machine.
- **Streaming:** never hold the video in RAM. Write raw frames to an `ffmpeg` subprocess. **Parallelise by block** (multiprocessing, one worker per letter block → segment mp4 with identical params → concat demuxer).
- **Easing library:** easeIn/OutQuad/Cubic, easeOutBack, easeOutElastic, plus a damped-spring solver `x(t)=1−e^{−ζωt}cos(ω_d t)`.

### 5.2 Animation primitives (frame counts at 30 fps; reproduce the reference)
| Primitive | Spec |
|---|---|
| `DropIn` | Start y = −0.6 H (above frame). Fall 9 f, easeInQuad. 2D rotate −8°→0°. 2-subframe motion blur. Shadow opacity scales with 1 − height |
| `Land` | Squash scaleY 0.86 / scaleX 1.10 (2 f), stretch 1.05/0.97 (2 f), spring settle (ζ = 0.35, 6 Hz) for ~6 f. Anchor scale at the baseline, not the centre |
| `FacePop` | Starts 2 f after landing. Eyes scale 0→1.15→1 easeOutBack over 6 f. Lids closed 4 f, then open (the wake-up) |
| `Blink` | Close 2 f, hold 1 f, open 2 f. Intervals drawn from seeded RNG U(1.2 s, 3.2 s). 10% chance of a double blink. Never during DropIn |
| `LookAt` | Pupil offset ≤ 0.25 eye radius toward target. Lerp 0.2 per frame. Micro-saccade every ~1 s |
| `LipFlap` | During the letter's vocal line, mouth sprite opens when the vocal RMS envelope > threshold |
| `Sway` | Rotation ±3° sinusoid, period 2 beats. Bob −1.5% H on each beat (easeOutQuad back). Neighbouring letters use opposite phase |
| `WhipExit` | All elements translate −1.1 W over 6 f (easeInCubic) with a horizontal motion blur |
| `ObjectPop` | From scale 0 at the floor point: 0→1.2→0.92→1 over 10 f (easeOutElastic). Plays turntable frames for the spin |
| `ObjectIdle` | The object's pre-rendered idle loop, or 2D hop on the beat |
| `Parade` | Letter drops in at x = 0.25 W, holds 3 f, travels to 1.15 W over 24 f. Next letter is released every 2 beats |
| `CaptionShimmer` | Two-colour swap on every beat. Text swap at phrase boundaries. Optional karaoke highlight from word timestamps |
| `ShapeWipe` | Procedural multi-colour diagonal bands mask, 5 f, generated in numpy (yours, no asset licence) |
| `StockInsert` | 1 bar. Pre-cut 1080p clip. Optional Ken Burns zoom 1.00→1.06. Hard cut out on the downbeat |
| `Sparkle` | 4-point star sprites scale/rotate in and out around the object (for diamond, star, crown…) |

### 5.3 Block template (8 s = 4 bars = 240 frames; beats are 0-indexed)
```
bar1: caption L1; Upper DropIn @b0; FacePop; Object enters @b2 (pop or drop, seeded); Sway
      WhipExit @b3+9f
bar2: caption L2; Upper DropIn @b4 (x=.22W); Lower DropIn @b5 (x=.76W); ObjectPop @b6 (x=.50W)
bar3: hold trio: Blink/LookAt/Sway/ObjectIdle; LipFlap on vocal
bar4: ShapeWipe @b12 → StockInsert b12..b16
```
A 6 s variant (3 bars: L1 / trio / stock) is used for the 3-pass 8-minute format.

---

## 6. Audio pipeline (`engine/audio/`)

### 6.1 Mode A — use an existing song (your `music/` folder)
`analyze_track.py music/song.mp3 → timeline.json`:
1. `librosa.beat.beat_track` gives the beat grid. Estimate the downbeat phase from onset strength per beat modulo 4.
2. `faster-whisper` (small.en or medium.en, `word_timestamps=True`) gives word timings.
3. Fuzzy-match the transcript against `catalog/words.yaml` and letter names ("ay", "bee", "see"…) using rapidfuzz. Find each letter's first occurrence and its word. Enforce A→Z monotonic order.
4. Snap events to the nearest bar. Emit blocks `{letter, word, bar_start, bars, l1_span, l2_span}`. If confidence is low, fall back to a fixed grid (first-downbeat + 4 bars × i) and flag for manual review via `timeline.override.yaml`.
5. **Constraint:** in this mode, the words are fixed by the lyrics. The engine must show exactly those objects. It can only vary font, colour, background, entrance, model variant and stock clip.

### 6.2 Mode B — generated, unlimited word variety (recommended)
- **Instrumental bed:** generate programmatically from MIDI (`pretty_midi` → `fluidsynth` with a free GM soundfont). It's fully owned, deterministic, and any tempo or key. Build a 4-bar verse loop, a bridge, an intro and an outro. Make 6–10 bed variants (key, instruments, drum pattern).
- **Vocals:** per (letter, word), 2 lines (`"A is for apple"`, `"A, a, apple"`) with a free local TTS (Kokoro-82M or Piper; pick a bright child-friendly voice).
  - Time-stretch with `pyrubberband` so each line fits exactly 1 bar.
  - Pitch-snap optional (chant style is fine and common).
  - Cache to `audio_cache/{voice}/{word_id}_{line}.wav`.
- **Mixer:** place vocal clips at bar starts from the timeline. Sidechain-duck the bed by −4 dB under the vocals. Loudness-normalize to **−14 LUFS** (pyloudnorm). Export 48 kHz.
- Because the timeline drives both audio and video, *"which letter and object is being sung"* is known by construction.

### 6.3 How much audio do you need
- **Per video:** 1 bed (8 min, built from loops) + 2 lines × (26 × passes) words. 2 passes = 104 vocal lines; 3 passes = 156.
- **Library to cover the catalog:** 260 words × 2 lines = **520 vocal clips per voice** + ~10 generic lines (intro "Let's learn the ABC!", bridge, outro). Plus **6–10 instrumental beds**.
- With only your 1 current song: **1 video word set**. You can still make visual variants of it, but they are low-value (see §9).

---

## 7. 8-minute formats (120 BPM: 1 bar = 2 s, 8:00 = 240 bars)

**Format A — 2 passes, 8 s per letter (4 bars):**
intro 4 + pass 1 (26 × 4 = 104) + bridge parade 8 + pass 2 (104) + finale A–Z parade 12 + end card 8 = **240 bars = 480 s**

**Format B — 3 passes, 6 s per letter (3 bars):**
intro 2 + 3 × (26 × 3 = 78) = 234 + end card 4 = **240 bars = 480 s**

**Rule:** pass 2 and 3 must use a different word for every letter (A apple → A airplane → A alligator). This is enforced by the variation engine.

---

## 8. Variation engine and determinism (`engine/variation/`)

```
seed = int(sha256(f"{CHANNEL_SALT}:{video_index}").hexdigest()[:16], 16)
rng  = np.random.Generator(np.random.PCG64(seed))
```
Fixed draw order: format → theme → bed → voice → for each pass, for each letter: word (no repeat within video; least-recently-used across videos), font (legible only), colour (palette pick, never the same colour on consecutive letters, contrast-checked), lowercase colour (same or complementary), entrance style {drop, pop, slide, spin}, object model variant, object tint (only if recolorable), stock clip (approved only, least-recently-used), background plate, transition style, caption colour pair.

Output `manifests/video_{index}.json`. Rendering is a pure function of `(manifest, asset versions)`. Store `asset_versions` hashes in the manifest.

**Uniqueness registry** (`registry.sqlite`): reject a manifest if its **word-set Jaccard similarity** to any of the last N videos is > 0.5, or if it shares the bed and voice with the previous video. Also store a perceptual hash of 20 sampled frames per published video.

**Combinatorics:** 10 words × 10 fonts × 10 colours × 4 entrances × stock variants × 20 backgrounds is far beyond 10k per letter. Uniqueness in the pixel sense is trivial. What matters is content (§9).

---

## 9. Risks you must design for

- **YouTube monetization:** YouTube treats mass-produced or repetitive content as "inauthentic". It explicitly covers template-made content with little variation across videos. Font/colour permutations alone are *superficial*.
  Build real content variety into the engine:
  - themed videos (Animals ABC, Food ABC, Vehicles ABC, Ocean ABC)
  - phonics mode (letter sound /æ/ /æ/ apple)
  - "find the letter" quiz pauses
  - letter-tracing segments (animated stroke order)
  - counting segments (1 apple, 2 apples)
  - your own mascot and voice
- **Stock licences:**
  - Pixabay API requires caching requests for 24 h, forbids systematic mass downloads, and wants clips downloaded rather than hotlinked. Build the library gradually: ~5–8 clips per word, reviewed.
  - Pexels terms forbid using its API to build ML datasets. That's fine for editing, but don't train models on it.
  - Keep `credits.json` per video and put credits in the description.
- **Kids content:** set "Made for Kids". Avoid stock clips with identifiable children where possible, and avoid brands and logos in clips.
- **Fonts:** OFL only. Ship the licence file.
- **3D models:** keep per-model licence and attribution in the catalog. Keep the Noto Emoji (Apache-2.0) and Fluent Emoji (MIT) licence files in `assets/licenses/`.

---

## 10. Repo layout
```
abc-engine/
  config.yaml                 # fps, bpm, resolution, channel_salt, paths
  catalog/ words.yaml fonts.yaml palettes.yaml backgrounds.yaml eye_anchor_overrides.json
  assets/ fonts/ letters/{font}/{glyph}/{view}.png+meta.json
          eyes/ objects/{word_id}/ backgrounds/ transitions/ stock/{word_id}/
  music/                      # user's existing songs
  blender/ render_letters.py render_eyes.py render_backgrounds.py common.py
          objects/ emoji_toy.py lathe_kit.py import_library.py primitive.py render_objects.py
  engine/ timeline/ audio/ compose/ variation/ stock/ qa/
  cli.py                      # abc build-assets | analyze-track | plan | render | batch | qa
  manifests/ out/ registry.sqlite
  tests/                      # golden-frame tests: same manifest → identical frame hashes
  reference/                  # frames from the analysed video for visual parity checks
```

## 11. QA gates (automatic, before upload)
1. Every block's caption letter = the rendered glyph = the vocal line letter (from the timeline). Re-OCR one frame per block.
2. CLIP check on one frame of each stock insert vs `"a photo of a {word}"`. Must be top-1 among the 260 words.
3. No letter/background ΔE < 25. No caption overlap with sprites.
4. Audio: −14 LUFS ±1, no clipping, vocal onsets within ±1 frame of bar starts.
5. Duration exactly 480.000 s. A/V length match.
6. Golden test: re-render 3 random blocks from the manifest and compare frame hashes.

---

## 12. Tooling and free sources (CPU-only; verified Nov 2026, re-check licences before use)

### 12.1 Claude Code tooling
| Tool | Use it for | Install |
|---|---|---|
| **MCP for Blender** (`mcp-for-blender`) | **Look-dev only.** Claude Code drives a live Blender on your laptop: inspects the scene, takes viewport screenshots, runs bpy, pulls Poly Haven HDRIs. Use it to tune the material, lights, camera, eye placement and the look of each builder (§4.4). Then **freeze the result into the headless scripts**. Production never goes through the MCP | `claude mcp add blender uvx mcp-for-blender` + the Blender add-on from its README. Run one instance only |
| **Project skills** in `.claude/skills/` (Claude Code writes them in M0) | `render-letters`, `build-object` (word → builder → render → contact sheet), `add-word`, `look-dev-compare` (contact sheet vs `reference/`), `qa-video`, `perf-check` (fps + RAM on your laptop) | Created in M0 |
| Third-party skills | Not needed | Review the code first if you ever add one |

### 12.2 Free asset sources (no AI, no GPU)
| Source | Licence | Use |
|---|---|---|
| **Noto Emoji SVGs** (googlefonts/noto-emoji `svg/`) | Images Apache-2.0 (fonts OFL) | Emoji Toy Forge, the main object builder. Keep the LICENSE file and add a credit line |
| **Fluent Emoji** (microsoft/fluentui-emoji, Color SVG) | MIT | Second design variant per word, for the Emoji Toy Forge |
| **Quaternius**, **Kenney**, **KayKit** | CC0 | Rigged/animated animals, vehicles, props. Download the packs once manually |
| **Poly Pizza API** | CC0 / CC-BY | Rare words. Free key, `X-Auth-Token` header |
| **Sketchfab Data + Download API** | mostly CC-BY | Rare words. Credit the author and Sketchfab |
| **Poly Haven API** | CC0 | HDRIs for lighting and background plates. No key |
| **Kenney audio packs** (impact, interface, UI) | CC0 | Sound effects: whoosh, boing, pop, sparkle |
| **Google Fonts** | OFL | Letter fonts and caption font |
| **Pexels / Pixabay APIs** | their licences | Stock clips. 24 h cache, no mass download |

### 12.3 The only ML left (all light, CPU, optional, each one switchable off in `config.yaml`)
| Task | Tool | Cost on your i5 | Turn off by |
|---|---|---|---|
| Lyric timing of your song | faster-whisper `small.en` int8 | a few minutes, **once per song** | writing `timeline.override.yaml` by hand |
| Vocals for new words (Mode B) | Piper TTS (lightest) or Kokoro-82M | seconds per line, once per word | recording your own voice lines |
| Stock clip check | open_clip ViT-B-32 on 5 frames | ~1 s per clip | approving clips by eye only |

**No ML anywhere touches 3D, rendering or animation.**

### 12.4 Environment keys (`.env`, never committed)
`PEXELS_API_KEY`, `PIXABAY_API_KEY`, `POLY_PIZZA_KEY`, `SKETCHFAB_API_TOKEN`.

---

## 13. "Better than expected" playbook — CPU-free quality upgrades
These cost almost nothing on CPU but are what separates a premium channel from a template channel. Build them into the compositor.

### 13.1 Animation craft (the 12 principles, applied)
- **Anticipation:** letters crouch (squash 0.92, 3 f) before jumping or exiting. Objects lean back before hopping.
- **Squash & stretch** on every landing and hop, scaled by impact velocity.
- **Arcs:** hops follow parabolas, never straight lines. Exits curve slightly upward.
- **Overlapping action / follow-through:** after a landing, the letter settles (spring) *and* the eyes keep jiggling ~3 f longer.
- **Staggered timing:** never move two letters on the same frame. Offset by 2–3 f.
- **Ease everything.** No linear motion except constant-speed parade travel.

### 13.2 Googly-eye physics (the signature charm)
Each pupil is a **damped spring inside its eye white**. It's driven by the sprite's acceleration (landing → pupils bounce down then settle; whip-exit → pupils lag behind). Add it on top of LookAt. ~20 lines of code, very visible charm.

### 13.3 Faces that act
- **Lip-flap:** mouth opens with the vocal RMS envelope on whichever character is "singing" its line.
- **Expressions:** happy (default), surprised (O-mouth + wide eyes when the object pops in), wink (randomly, 1 per block max).
- **Eyes track the object** while it moves, and look at the camera on the downbeat of bar 3.

### 13.4 Sound design (biggest perceived-quality jump per hour of work)
CC0 SFX placed by the timeline:
- whoosh on drop-in
- soft boing on landing (pitch varies by letter height)
- pop on object appear
- sparkle chime on stock transition
- tiny "blip" on blinks (very low volume)

Duck SFX under the vocals.

### 13.5 Camera and stage life (2D, free)
- Slow push-in 1.00 → 1.04 across each block.
- 2–3 px camera shake for 3 frames on heavy landings.
- Parallax: background clouds drift slowly; floating bokeh dots rise and pulse gently on the beat.
- Confetti or star burst particles when the trio completes (bar 2 end).
- Cheap post: downsampled-blur **bloom** on highlights, light **vignette**, gentle colour grade LUT. Precompute per background plate where possible.

### 13.6 Teaching value (also the YouTube "not mass-produced" answer)
- **Phonics card:** "A says /æ/ /æ/ apple" with the mouth shape, in phonics mode.
- **Karaoke captions:** each word lights up as it's sung, using the timeline's word timestamps.
- **Letter tracing:** a dot-to-dot guide plus an animated stroke along the letter. Stroke order comes from a hand-checked `strokes.json` (52 glyphs, drafted from the font skeleton, fixed by you once).
- **Quiz pause:** "Which one starts with B?" Three objects, 3-second countdown, correct one bounces.
- **Counting beat:** "1 apple, 2 apples, 3 apples!" with object duplicates hopping in.
- Themed episodes (animals, food, vehicles) from the catalog `category` field.

### 13.7 Quality bar checks (added to QA)
- No frame where a letter or object clips the frame edge unintentionally.
- No two consecutive letters share a colour or entrance style.
- Every landing has an SFX within ±1 frame.
- Eyes are never covered by another sprite.
- Contact sheet of every video is saved to `out/review/` for a 30-second human glance before upload.
