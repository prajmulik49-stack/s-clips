"""Frame-by-frame expectations for the animation primitives (spec §5.2, §13.1).

Written before the implementation was trusted: each test states what must be true on specific
frames at 30 fps (15 frames/beat at 120 BPM).
"""
import math

import numpy as np
import pytest

from engine.compose import anim as A
from engine.compose import easing as E

H, W = 1080.0, 1920.0
Y = 0.82 * H


def test_dropin_start_and_landing_frames():
    f0 = 10
    assert A.drop_in(f0 - 1, f0, 300, Y, H) is None                 # not on stage yet
    p0 = A.drop_in(f0, f0, 300, Y, H)
    assert p0.y == pytest.approx(-0.6 * H) and p0.rot == pytest.approx(-8.0)
    assert p0.airborne
    pl = A.drop_in(f0 + 9, f0, 300, Y, H)                           # landing frame
    assert pl.y == pytest.approx(Y) and pl.landing
    assert pl.sy == pytest.approx(A.SQUASH[1] + (1 - A.SQUASH[1]) * (1 - E.ease_out_quad(0.5)),
                                  abs=1e-6)


def test_dropin_falls_with_gravity_ease_in():
    ys = [A.drop_in(10 + i, 10, 300, Y, H).y for i in range(10)]
    d = np.diff(ys)
    assert np.all(d > 0), "always moving down"
    assert np.all(np.diff(d) > 0), "accelerating (easeInQuad)"
    rots = [A.drop_in(10 + i, 10, 300, Y, H).rot for i in range(9)]
    assert np.all(np.diff(rots) > 0) and rots[-1] < 0              # −8° → 0°, monotone


def test_land_squash_stretch_settle():
    f0, land = 0, 9
    sy = [A.drop_in(land + k, f0, 0, Y, H).sy for k in range(0, 40)]
    sx = [A.drop_in(land + k, f0, 0, Y, H).sx for k in range(0, 40)]
    assert min(sy) < 0.95 and max(sx) > 1.05, "squash: wider and shorter"
    assert any(v > 1.0 for v in sy[2:8]), "stretch/rebound overshoot above 1"
    assert abs(sy[-1] - 1.0) < 0.005 and abs(sx[-1] - 1.0) < 0.005, "settled"
    # only one 'landing' frame
    assert sum(A.drop_in(land + k, f0, 0, Y, H).landing for k in range(0, 20)) == 1


def test_land_impact_scales_deformation():
    soft = A.drop_in(9, 0, 0, Y, H, impact=0.3).sy
    hard = A.drop_in(9, 0, 0, Y, H, impact=1.0).sy
    assert hard < soft < 1.0


def test_anticipation_crouch_before_go():
    assert A.anticipation(10, 20) == (1.0, 1.0)                    # before the 3-frame window
    sx, sy = A.anticipation(19, 20)
    assert sy == pytest.approx(A.ANTICIPATION) and sx > 1.0
    assert A.anticipation(20, 20) == (1.0, 1.0)                    # released on the go frame


def test_whip_exit_six_frames_ease_in_cubic():
    xs = [A.whip_dx(f, 100, W)[0] for f in range(100, 107)]
    assert xs[0] == 0.0
    assert xs[6] == pytest.approx(-1.1 * W)                        # everything off-screen
    d = np.diff(xs)
    assert np.all(d < 0) and np.all(np.diff(d) < 0), "accelerating exit"
    assert A.whip_dx(103, 100, W)[1] > 0, "horizontal motion blur during the whip"


def test_sway_period_two_beats_and_opposite_phase():
    fpb = 15
    r0 = [A.sway(f, 0, fpb, 0)[0] for f in range(0, 61)]
    r1 = [A.sway(f, 0, fpb, 1)[0] for f in range(0, 61)]
    assert max(r0) == pytest.approx(3.0, abs=0.05) and min(r0) == pytest.approx(-3.0, abs=0.05)
    assert all(a == pytest.approx(-b, abs=1e-9) for a, b in zip(r0, r1, strict=True))
    # period = 2 beats = 30 frames
    assert r0[30] == pytest.approx(r0[0], abs=1e-9) and r0[60] == pytest.approx(0.0, abs=1e-9)


def test_bob_every_beat_then_eases_back():
    dy = [A.sway(f, 0, 15, 0, H)[1] for f in range(0, 31)]
    assert dy[0] == pytest.approx(-0.015 * H) and dy[15] == pytest.approx(-0.015 * H)
    assert dy[14] > dy[1] > dy[0] - 1e-9 and max(dy) <= 0
    assert dy[14] > -0.002 * H, "almost back on the floor at the end of the beat"


def test_object_pop_keyframes():
    s = [A.pop_scale(u) for u in range(0, 12)]
    assert s[0] == 0.0 and s[4] == pytest.approx(1.2) and s[7] == pytest.approx(0.92)
    assert s[10] == pytest.approx(1.0) and s[11] == 1.0
    assert max(s) == pytest.approx(1.2)


def test_hop_is_a_parabola_and_returns_to_floor():
    period, h = 30, 80.0
    dy = [A.hop(f, 0, period, h)[0] for f in range(0, 31)]
    assert min(dy) == pytest.approx(-h, abs=2.0)
    flight = [d for d in dy if d < 0]
    mid = len(flight) // 2
    assert flight[mid] <= min(flight) + 1e-6 or abs(flight[mid] - min(flight)) < 3
    assert dy[0] == 0.0 and dy[-1] == pytest.approx(0.0, abs=1e-6) or dy[29] == 0.0
    # anticipation lean back before take-off
    assert A.hop(2, 0, period, h)[3] < 0


def test_parade_travel_timing():
    f0 = 0
    assert A.parade_x(-1, f0, W) is None
    assert A.parade_x(5, f0, W) == pytest.approx(0.25 * W)         # dropped in, stays
    assert A.parade_x(9 + 3, f0, W) == pytest.approx(0.25 * W)     # 3-frame hold
    assert A.parade_x(9 + 3 + 24, f0, W) == pytest.approx(1.15 * W)
    xs = [A.parade_x(f, f0, W) for f in range(12, 37)]
    assert np.allclose(np.diff(xs), np.diff(xs)[0]), "constant-speed travel (the one linear move)"


def test_shimmer_swaps_each_beat():
    cols = [A.shimmer_pair(f, 0, 15, "#a", "#b") for f in (0, 14, 15, 29, 30)]
    assert cols[0] == ("#a", "#b") and cols[1] == ("#a", "#b")
    assert cols[2] == ("#b", "#a") and cols[3] == ("#b", "#a") and cols[4] == ("#a", "#b")


def test_push_in_and_shake():
    assert A.push_in(0, 240) == pytest.approx(1.0) and A.push_in(239, 240) == pytest.approx(1.04)
    z = [A.push_in(f, 240) for f in range(240)]
    assert all(b >= a for a, b in zip(z, z[1:], strict=False))
    assert [A.shake_offset(f, 50, (1, 1))[0] != 0 for f in (49, 50, 51, 52, 53)] == [
        False, True, True, True, False]
    assert math.hypot(*A.shake_offset(50, 50, (1, 1))) <= 3.5


def test_wipe_reveals_monotonically_in_five_frames():
    cov = []
    for k in range(A.WIPE_FRAMES + 1):
        reveal, bands = A.wipe_masks(k / A.WIPE_FRAMES, 192, 108)
        cov.append(reveal.mean())
    assert cov[0] == 0.0 and cov[-1] > 0.9
    assert all(b >= a for a, b in zip(cov, cov[1:], strict=False))
    _, bands = A.wipe_masks(0.5, 192, 108)
    cols = {tuple(c) for c in bands.reshape(-1, 4)[:, :3] if c.any()}
    assert len(cols) >= 4, "cyan / yellow / red / white bands present"


def test_lip_flap_thresholds():
    assert A.lip_open(0.0) == 0 and A.lip_open(0.1) == 1 and A.lip_open(0.5) == 2
