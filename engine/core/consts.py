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
IDENTITY_MIN_PARTS = 2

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
