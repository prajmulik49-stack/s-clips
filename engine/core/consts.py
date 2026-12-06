"""Structural constants (allowed to be literals - spec v3 section 0): tessellation resolutions, array shapes, π.

Nothing a viewer can see as a *design choice* belongs here. These only set how finely a surface is sampled.
"""
from __future__ import annotations

import math

PI = math.pi
TAU = math.tau

# tessellation (segments around, rings along) - resolution, not design
SEG_XS, SEG_S, SEG_M, SEG_L, SEG_XL = 8, 12, 18, 28, 48
RING_XS, RING_S, RING_M, RING_L = 5, 8, 12, 24
# eye parts
EYE_LAT, EYE_LON = 14, 22
# generic: how many times a validated recipe is retried before falling back to the identity recipe
RECIPE_TRIES = 12

# safety margins of the recipe sanity check (a recipe whose result leaves these bounds is rejected and redrawn)
SAFE_VOL = (0.45, 2.3)            # volume after / before
SAFE_EXT = (0.38, 2.7)            # each bounding-box extent after / before

EPS = 1e-9

# identity checks (kept deliberately loose: they reject broken builds, not unusual-but-valid designs)
IDENTITY_ASPECT = (0.2, 3.6)       # max(bbox x, z) / bbox y after normalisation
IDENTITY_MIN_PARTS = 1

FULL_TURN = 360.0
QUARTER_TURN = 90.0

# object tessellation (resolution, not design)
RING_FRUIT, SEG_FRUIT = 44, 72

HALF_TURN = 180.0
FOUR_WHEELS = 4

BEAT_Q = 0.25            # a quarter beat: the quantum of motion durations
DIP_NORM = 4.0           # normalises the anticipation parabola to a peak of 1
RING_SCALE = 0.3         # post-hit overshoot ring amplitude per unit of sampled overshoot
LONG_Q, SHORT_Q = 4, 3   # longest allowed entrance (quarter beats): drop/grow vs pop

# letters: operator reshaping must keep silhouettes recognisable
IOU_OK = 0.82
BUCKET_ANGLE, BUCKET_AMOUNT = 8.0, 0.08   # cache bucket sizes of operator parameters

FPS = 30

CAND_K, CAND_K_HERO = 8, 16      # maximin candidate counts (spec section 1)
TRIES_LETTER = 12
MIN_ACCENT_DE = 30.0            # contrast gate (delta E) of letter colours against the sky
SEC_PER_MIN = 60.0
BLOCK_BEATS = 8                 # a letter block spans two bars until the music timeline (M4) sets it

# per-frame coupling of eye physics to the owner motion (structural)
ACCEL_Y, ACCEL_SQ, ACCEL_ROLL = 6.0, 10.0, 0.12
GRACE_FRAMES = 10               # frames after an entrance before the idle dance begins
SQUASH_POW = 6                  # sharpness of the landing squash in a hop
RGBA = 4
MAX_SEED = 2**31
MIN_SQUASH = 0.2               # floor of the squash factor (keeps 1/sqrt finite)

# video-level novelty gate (spec section 1): thresholds on the fingerprint distances
NOVELTY_FRAMES = 12              # frames sampled per video for the perceptual hashes
NOVELTY_HUE_BINS = 24
NOVELTY_FRAME_BITS = 0.16        # mean normalised Hamming of the sampled frames below this -> too close
NOVELTY_PALETTE = 0.10           # half-L1 palette distance below this AND stage genome below NOVELTY_STAGE -> too close
NOVELTY_STAGE = 0.12
NOVELTY_HISTORY = 400            # most recent videos compared

QUAD = 4                        # four legs / four wheels / minimum beats of a block
MIN_BLOCK_BEATS = 4

# kid face layout (structural ratios of the head radius that keep eyes and mouth on the head; per-kid variation comes from genes)
KID_EYE_R, KID_EYE_UP, KID_EYE_OUT, KID_EYE_GAP = 0.29, 0.12, 0.84, 2.2
KID_MOUTH_W = (0.3, 0.12, 0.2)
KID_MOUTH_H = (0.05, 0.1, 0.14)
KID_MOUTH_DROP, KID_MOUTH_OUT, KID_MOUTH_D = 0.46, 0.88, 0.06
HMAT = 4                        # homogeneous matrix size
UNISON_OFFSET_SCALE = 0.0625        # in unison the per-kid beat offsets shrink to a sixteenth
MOVE_BEATS = 1.0                # formation glides take one beat
ARMSPAN_HALF = 0.45             # half-width a dancing kid needs around its root (arms out)
MIN_DANCE_FRAMES = 30             # a gap shorter than a second is absorbed by the neighbouring segment
MIN_LYRIC_LETTERS = 12            # fewer matched letters -> lyric-free bar-grid mode (spec 14.1)
CAP_MAX_H, CAP_FLOOR = 0.34, -0.96     # caption strip: max height and lowest edge in NDC (keeps it fully on screen)

# joint limits of the toy kid (degrees; hop / sway in units): summed oscillators are clamped to these so no pose is impossible
POSE_LIMITS = {"yaw": (-35.0, 35.0), "turn": (-40.0, 40.0), "lean": (-25.0, 30.0), "twist": (-30.0, 30.0), "tilt": (-18.0, 18.0), "nod": (-25.0, 30.0),
               "htilt": (-25.0, 25.0), "sh_x": (-60.0, 150.0), "sh_z": (-10.0, 150.0), "el": (0.0, 130.0), "hip_x": (-45.0, 75.0), "hip_z": (-10.0, 40.0),
               "kn": (0.0, 110.0), "hop": (0.0, 0.2), "sway": (-0.15, 0.15)}
RECOGNISE_TRIES = 4             # micro redraws of a build that fails its identity rules (engine/geom/recognise.py)

# footage engine (spec section 5)
FOOTAGE_ZOOM = (1.0, 1.18)       # variant crop range
FOOTAGE_SPEED = (0.9, 1.1)       # variant speed range
VARIANT_BINS = {"zoom": 4, "pan": 4, "speed": 3, "grade": 4}
FOOTAGE_WINDOW_S = 2.6           # one pooled window (matches the v2 cuts)
FOOTAGE_W, FOOTAGE_H = 1280, 720

# re-arranger (engine/creative/arrange.py): structural music numbers
STEPS_PER_BEAT = 4               # sixteenth-note grid
STEPS_PER_BAR = 16
PITCH_CLASSES = 12
TRIADS = {"maj": (0, 4, 7), "min": (0, 3, 7)}
ARR_LUFS = -14.0                 # YouTube loudness target (integrated)
ARR_TRUE_PEAK_DB = -1.0
ARR_ROUND_ROBIN = 4              # synthesised variants per drum hit (no machine-gun repeats)
ARR_TAIL_S = 2.5                 # longest note tail rendered
ARR_LEVELS = 4                   # energy levels 0..3 a bar can have
DB = 20.0                        # amplitude <-> decibel
EIGHTH_SWING_FROM = 0.25         # a groove family whose swing range exceeds this swings eighths (shuffle), others sixteenths
