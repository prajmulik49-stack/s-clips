"""Regression: eye physics must start at a scene's origin frame and tolerate late entry / out-of-order calls."""
import numpy as np
import pytest

from engine.compose.cast import generate_cast
from engine.compose.show import Troupe
from engine.compose.sprites import EyeBank
from engine.config import ROOT, make_rng
from engine.music.analysis import MusicMap, Section
from engine.music.beatmap import BeatMap

pytestmark = pytest.mark.skipif(not (ROOT / "assets/kids/meta.json").exists(), reason="needs kid assets")


def mm():
    beats = np.cumsum(np.r_[0.3, np.full(400, 0.52)])
    bm = BeatMap(beats, 0, float(beats[-1]))
    n30 = int(bm.duration * 30)
    return MusicMap("", "t", bm.duration, bm, beats[:-1], np.full(400, 115.0), 0.0, np.full(n30, 0.6, np.float32),
                    np.full(n30, 0.5, np.float32), [], [Section("mid", 0, bm.duration)])


def frame_hashes(order, t0=80.0):
    m = mm()
    troupe = Troupe(m, generate_cast(make_rng(3), 3, "mixed"), ["A"], 320, 180, 5, EyeBank(), (t0, t0 + 10), 10**5)
    troupe.letter_enter[0] = t0 - 1
    out = {}
    import hashlib
    for f in order:
        canvas = np.full((180, 320, 3), 235, np.uint8)
        troupe.draw_letters(canvas, f / 30)
        troupe.kids.draw(canvas, f / 30)
        out[f] = hashlib.sha1(canvas.tobytes()).hexdigest()[:10]
    return out


def test_first_call_exactly_at_the_origin_does_not_assert_and_order_is_irrelevant():
    origin = int(80.0 * 30) - 2
    frames = [origin, origin + 1, origin + 40, origin + 41, origin + 90]
    seq = frame_hashes(frames)
    shuffled = frame_hashes(list(reversed(frames)))
    mid_start = frame_hashes([origin + 40, origin + 41, origin + 90])         # a worker that starts mid-range
    assert seq == shuffled
    assert all(seq[f] == mid_start[f] for f in mid_start)
