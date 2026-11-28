# SPEC §14–16 (DERIVED — not the user's text)

`ABC_ENGINE_SPEC.md` ends at §13; sections 14–16 referenced by the "abc make" task were not in the
file. This is my reconstruction **from the task prompt only**. Anything marked **[invented]** is my
choice, not something the prompt said — diff this against your intended text.

## 14 Music as the master clock
**14.0** One `MusicMap` per song (cached by file hash in `.cache/<sha16>/`): beat times, downbeat
phase, bar starts, local tempo curve, 30 Hz energy + bass envelopes, onsets (kick/snare/other),
sections (`intro|low|mid|high|outro`), word timestamps (faster-whisper), letter/word blocks.
Nothing runs on a fixed BPM grid: *beat position* is interpolated between real beat times;
`frame = round(t × fps)` from absolute time.

**14.1 Fallbacks (the prompt says "three"; the triggers are [invented])**
1. *Beat tracker weak* (coherence < 1.3 or < 24 beats): fit a constant-tempo comb grid; if that also fails,
   120 BPM from the first onset.
2. *No usable lyrics* (ASR off/failed or < 12 letters matched): lyric-free mode — blocks on a bar grid
   (default 4 bars, 26 per pass) from the first downbeat after the intro; the planner supplies words.
3. *Audio undecodable or < 5 s*: synthesise an instrumental bed (numpy kick/hat/bass/pad, 120 BPM) so a
   video is still made.
Each fallback prints a one-line warning; none ever raises.

**14.2 Beat phase.** `beat_pos(t)` = linear interpolation of beat index over the beat times
(extrapolated with the first/last inter-beat interval). `phase = beat_pos mod 1`. Every periodic
motion (bob, sway, dance moves) is a function of this phase, so motion follows tempo drift.

## 15 Show structure
**15.1 Toy-puppet kids** (`blender/objects/toy_kid.py`): parts rendered once, sprite-sized, as
D/S/ID: `R=D, G=S, B=ID, A=alpha` (ID ∈ 0 none, 1 skin, 2 hair, 3 top, 4 bottom, 5 shoes, 6 accessory
**[invented numbering]**). 3 proportions, 6 hairstyles, 4 accessories **[invented list]**. Cast =
skin(8) × hair style(6) × hair colour(8) × clothes × accessory from the seeded RNG; 3–6 kids.
Letters get little gloved arms and boots from the same parts.

**15.2 Dance engine** (`engine/compose/dance.py`): 2-D skeleton (pelvis → torso → head; shoulders →
upper/lower arm; hips → thigh/shin), forward kinematics, move library (≈14 moves **[invented]**),
choreography planner: formations (line, V, arc, two rows, cluster **[invented]**), unison on accents,
per-kid offsets ≤ ±0.15 beat, never the same move twice in a row, formation changes on downbeats;
foot-plant contact shadows. Intensity ← energy envelope.

**15.3 Intro** (4 variants: run-in, spotlight reveal, parade, circle dance) — common rules: kids and
A B C D (letters with limbs) dance in on the beat; 3D title pops on a downbeat; voice line (pool ≥ 12);
freeze-pose + sparkle on the line's last word; whip-pan into letter A landing on the downbeat.
Length 4 bars (2 if the first sung word is sooner) and ends on the downbeat where letter block 1 starts.
Time before the intro window (song lead-in) is a short stage pre-roll **[invented]**.
**15.4 Chorus** (`high` sections): everyone dances, confetti on downbeats, faster camera push.
**15.5 Outro**: goodbye wave, goodbye line (pool ≥ 6), original subscribe animation (button → cursor →
"Subscribed" + bell), 1-bar hold, fade with the song's ending.

## 16 Make / variety / cleanliness (Steps 4–6, not built yet)
Single command `abc make`; output exactly one mp4 in `out/`; seed from `os.urandom` and stored in the MP4
comment + `registry.sqlite`; variety gate vs last 10 runs; inline QA; `.work/<run_id>/` removed on success.
