import numpy as np
import pytest

from engine.music.beatmap import BeatMap

# a drifting tempo: 0.5 s beats slowing to 0.6 s
BEATS = np.cumsum(np.r_[0.4, np.linspace(0.5, 0.6, 40)])


def bm(phase=1):
    return BeatMap(BEATS, phase, float(BEATS[-1] + 1))


def test_beat_pos_is_exact_on_beats_and_interpolates():
    m = bm()
    assert m.beat_pos(BEATS[7]) == pytest.approx(7.0)
    mid = (BEATS[7] + BEATS[8]) / 2
    assert m.beat_pos(mid) == pytest.approx(7.5)
    assert m.phase(mid) == pytest.approx(0.5)


def test_phase_follows_tempo_drift_not_a_fixed_grid():
    m = bm()
    # a fixed 0.5 s grid would put phase 0 at t = 0.4 + 0.5k; the real beats drift away from it
    late = BEATS[39]
    fixed_grid_phase = ((late - 0.4) / 0.5) % 1
    assert m.phase(late) == pytest.approx(0.0, abs=1e-9)
    assert min(fixed_grid_phase, 1 - fixed_grid_phase) > 0.1


def test_inverse_and_extrapolation():
    m = bm()
    for x in (-1.5, 0.0, 3.3, 39.9, 41.0, 45.0):
        assert m.beat_pos(m.time_of_beat(x)) == pytest.approx(x, abs=1e-9)
    assert m.beat_pos(0.0) < 0                  # before the first beat


def test_bars_and_downbeats():
    m = bm(phase=2)
    assert m.bar_starts[0] == pytest.approx(BEATS[2])
    assert m.bar_pos(BEATS[2]) == pytest.approx(0.0)
    assert m.bar_pos(BEATS[6]) == pytest.approx(1.0)
    assert m.beat_in_bar(BEATS[5]) == pytest.approx(3.0)
    assert m.next_downbeat(BEATS[2] + 0.01) == pytest.approx(BEATS[6])
    assert m.bar_time(2) == pytest.approx(BEATS[10])


def test_frame_is_round_of_absolute_time():
    assert BeatMap.frame(1.0 / 30 * 7.4, 30) == 7
    assert BeatMap.frame(1.0 / 30 * 7.6, 30) == 8
    assert list(BeatMap.frame(np.array([0.0, 0.5, 1.0]), 30)) == [0, 15, 30]


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        BeatMap(np.array([1.0]), 0, 5.0)
    with pytest.raises(ValueError):
        BeatMap(np.array([1.0, 0.5, 2.0]), 0, 5.0)


def test_on_beat_error_is_judged_on_the_continuous_model():
    m = bm()
    assert m.on_beat_frame_error(BEATS[10]) == pytest.approx(0.0, abs=1e-9)
    assert m.on_beat_frame_error(BEATS[10] + 3 / 30) == pytest.approx(3.0, abs=0.01)
    before = float(m.time_of_beat(-2))                      # an extrapolated beat before the first detected one
    assert m.on_beat_frame_error(before) < 1e-6
