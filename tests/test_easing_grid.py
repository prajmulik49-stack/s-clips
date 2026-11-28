import math

import numpy as np
import pytest

from engine.compose import easing as E
from engine.compose.easing import Spring
from engine.config import Grid, make_rng, sub_rng, video_seed


def test_grid_integer_frames_per_beat():
    g = Grid(30, 120)
    assert g.frames_per_beat == 15
    assert g.frames_per_bar == 60
    assert g.seconds_per_bar == 2.0
    assert g.beat_frame(2) == 30 and g.bar_frame(4) == 240


def test_grid_rejects_non_integer():
    with pytest.raises(ValueError):
        Grid(30, 117)  # 30*60/117 = 15.38
    with pytest.raises(ValueError):
        Grid(25, 120)  # 12.5 frames per beat — the reference video's drift problem


@pytest.mark.parametrize("fn", [E.ease_in_quad, E.ease_out_quad, E.ease_in_cubic,
                                E.ease_out_cubic, E.ease_out_back, E.ease_out_elastic,
                                E.ease_in_out_quad, E.smoothstep])
def test_easing_endpoints(fn):
    assert fn(0.0) == pytest.approx(0.0, abs=1e-9)
    assert fn(1.0) == pytest.approx(1.0, abs=1e-9)
    assert fn(-3) == pytest.approx(0.0, abs=1e-9)  # clamped
    assert fn(9) == pytest.approx(1.0, abs=1e-9)


def test_ease_in_quad_accelerates():
    v = [E.ease_in_quad(i / 9) for i in range(10)]
    steps = np.diff(v)
    assert np.all(np.diff(steps) > 0), "fall must accelerate (gravity)"


def test_ease_out_back_overshoots():
    assert max(E.ease_out_back(i / 100) for i in range(101)) > 1.05


def test_spring_response_overshoots_and_settles():
    xs = [E.spring_response(i / 30, 0.35, 6.0) for i in range(60)]
    assert xs[0] == 0.0
    assert max(xs) > 1.2, "ζ=0.35 should overshoot ~30%"
    assert abs(xs[-1] - 1.0) < 0.02, "settled after 2 s"
    # starts with zero velocity (smooth landing, no kink)
    assert E.spring_response(1e-4, 0.35, 6.0) < 1e-5


def test_spring_response_overdamped_monotone():
    xs = [E.spring_response(i / 60, 1.0, 4.0) for i in range(120)]
    assert all(b >= a - 1e-12 for a, b in zip(xs, xs[1:], strict=False))


def test_stateful_spring_converges_and_is_deterministic():
    def run():
        s = Spring(x=5.0, zeta=0.35)
        return [s.step(0.0, 1 / 30) for _ in range(90)]

    a, b = run(), run()
    assert a == b
    assert abs(a[-1]) < 1e-2


def test_seed_and_rng_determinism():
    assert video_seed(7, "salt") == video_seed(7, "salt")
    assert video_seed(7, "salt") != video_seed(8, "salt")
    a = make_rng(video_seed(1, "s")).random(5)
    b = make_rng(video_seed(1, "s")).random(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(sub_rng(1, "a").random(3), sub_rng(1, "b").random(3))
    assert math.isfinite(a.sum())
