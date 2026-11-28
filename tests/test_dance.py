"""Dance engine expectations (derived spec §15.2), written before the implementation."""
import math

import numpy as np
import pytest

from engine.compose import dance as D
from engine.music.beatmap import BeatMap

# a drifting 4/4 song: beats ~0.5 s slowing to 0.56 s, first downbeat at beat 1
BEATS = np.cumsum(np.r_[0.4, np.linspace(0.50, 0.56, 200)])
BM = BeatMap(BEATS, 1, float(BEATS[-1] + 1))


def energy_flat(level):
    return lambda t: level


# ── skeleton / FK ─────────────────────────────────────────────────────────────
PARAMS = dict(head=0.42, th=0.78, tw=0.22, arm=(0.26, 0.28, 0.07), leg=(0.34, 0.34, 0.085))


def test_standing_pose_feet_on_the_floor_and_arms_hang():
    sk = D.Skeleton(PARAMS, px_per_bu=200.0)
    j = sk.fk(D.Pose(), root=(500.0, sk.standing_pelvis_y(900.0)))
    assert j["foot"][0][1] == pytest.approx(900.0, abs=0.5) and j["foot"][1][1] == pytest.approx(900.0, abs=0.5)
    for side in (0, 1):
        assert j["hand"][side][1] > j["shoulder"][side][1]                      # hanging down
        assert j["hand"][side][0] == pytest.approx(j["shoulder"][side][0], abs=1e-6)
    assert j["head"][1] < j["neck"][1] < j["pelvis"][1]                         # up is smaller y


def test_t_pose_arm_points_sideways_by_arm_length():
    sk = D.Skeleton(PARAMS, px_per_bu=200.0)
    p = D.Pose(shoulder=(90.0, -90.0))                                          # right arm +90 → points to +x
    j = sk.fk(p, root=(0.0, 0.0))
    reach = (PARAMS["arm"][0] + PARAMS["arm"][1]) * 200.0
    assert j["hand"][0][0] - j["shoulder"][0][0] == pytest.approx(reach, rel=1e-6)
    assert j["hand"][0][1] == pytest.approx(j["shoulder"][0][1], abs=1e-6)


# ── move library ──────────────────────────────────────────────────────────────
def test_library_size_and_tiers():
    assert len(D.MOVES) >= 12
    assert set(D.TIERS) == {"low", "mid", "high"} and all(m in D.MOVES for t in D.TIERS.values() for m in t)
    assert not set(D.TIERS["low"]) & {"jump", "spin", "kick"}


@pytest.mark.parametrize("name", sorted(D.MOVES))
def test_every_move_is_finite_bounded_and_periodic(name):
    mv = D.MOVES[name]
    for tb in np.linspace(0.0, mv.period, 25, endpoint=False):
        p = mv.fn(tb, 1.0)
        arr = np.array(p.as_vector())
        assert np.all(np.isfinite(arr)) and np.all(np.abs(arr[2:]) < 400)
        q = mv.fn(tb + mv.period, 1.0)
        assert np.allclose(p.as_vector(), q.as_vector(), atol=1e-6), f"{name} not periodic"


def test_bounce_lands_on_the_beat_and_peaks_between():
    mv = D.MOVES["bounce"]
    assert mv.fn(0.0, 1.0).dy == pytest.approx(0.0, abs=1e-9)       # feet down exactly on the beat
    assert mv.fn(0.5, 1.0).dy < -0.02                                # airborne mid-beat (negative = up)
    assert mv.fn(1.0, 1.0).dy == pytest.approx(0.0, abs=1e-9)
    assert mv.fn(0.0, 1.0).squash > 0                                # squash at the landing


def test_amplitude_scales_motion():
    a = D.MOVES["jump"].fn(0.5, 0.5).dy
    b = D.MOVES["jump"].fn(0.5, 1.5).dy
    assert abs(b) > abs(a) * 2


# ── formations ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", D.FORMATIONS)
@pytest.mark.parametrize("n", [3, 4, 6])
def test_formations_fit_in_frame_and_do_not_stack(name, n):
    pts = D.formation(name, n, 0.0)
    assert len(pts) == n
    for x, depth, sc in pts:
        assert 0.08 <= x <= 0.92 and 0.7 <= sc <= 1.15
    xs = sorted(round(p[0], 3) for p in pts if abs(p[1]) < 1e-9)
    if name in ("line", "arc", "v"):
        assert len(set(xs)) == len(xs)


# ── planner ───────────────────────────────────────────────────────────────────
def plan(seed=1, n=4, level=0.5, bars=16, formation_every=4):
    rng = np.random.Generator(np.random.PCG64(seed))
    t0, t1 = BM.bar_starts[0], BM.bar_starts[bars]
    return D.plan_choreography(rng, n, BM, t0, t1, energy_flat(level), formation_every_bars=formation_every)


def test_no_kid_repeats_a_move_twice_in_a_row():
    for seed in range(8):
        ph = plan(seed, n=5, level=0.9, bars=24)
        for k in range(5):
            seq = [p.moves[k] for p in ph]
            assert all(a != b for a, b in zip(seq, seq[1:], strict=False)), (seed, k, seq)


def test_formation_changes_only_on_downbeats():
    ph = plan(3, bars=24, formation_every=4)
    bars = set(np.round(BM.bar_starts, 6))
    prev = None
    changes = 0
    for p in ph:
        assert round(p.t0, 6) in bars                                  # every phrase starts on a downbeat
        if prev is not None and p.formation != prev.formation:
            changes += 1
            assert round(p.t0, 6) in bars
        prev = p
    assert changes >= 2


def test_unison_on_accents_and_offsets_within_015_beat():
    ph = plan(5, n=4, level=0.8, bars=32)
    uni = [p for p in ph if p.unison]
    assert len(uni) >= 2
    for p in ph:
        assert len(set(p.moves)) == 1 if p.unison else True
        offs = np.array(p.offsets)
        assert np.all(np.abs(offs) <= 0.15 + 1e-12)
        if p.unison:
            assert np.allclose(offs, 0.0)


def test_planner_is_deterministic_and_seed_sensitive():
    a = [(p.t0, p.moves, p.formation, p.offsets) for p in plan(11)]
    b = [(p.t0, p.moves, p.formation, p.offsets) for p in plan(11)]
    c = [(p.t0, p.moves, p.formation, p.offsets) for p in plan(12)]
    assert a == b and a != c


def test_energy_gates_the_move_tier():
    low = {m for p in plan(2, level=0.1, bars=32) for m in p.moves}
    high = {m for p in plan(2, level=1.2, bars=32) for m in p.moves}
    assert low <= set(D.TIERS["low"]) | set(D.TIERS["mid"]) and not low & set(D.TIERS["high"])
    assert high & set(D.TIERS["high"])


def test_pose_blend_is_continuous_at_a_move_change():
    ph = plan(4, bars=8)
    t = ph[1].t0
    before = D.pose_at(ph, 0, BM, t - 1e-4, 0.5)
    after = D.pose_at(ph, 0, BM, t + 1e-4, 0.5)
    assert np.allclose(before.as_vector(), after.as_vector(), atol=0.05 * 50)   # no teleporting
    assert math.isfinite(D.pose_at(ph, 1, BM, t + 0.2, 0.5).dy)


def test_single_formation_is_kept_not_a_crash():
    rng = np.random.Generator(np.random.PCG64(2))
    ph = D.plan_choreography(rng, 4, BM, BM.bar_starts[0], BM.bar_starts[12], energy_flat(0.5),
                             formation_every_bars=1, formations=("circle",))
    assert ph and {p.formation for p in ph} == {"circle"}
