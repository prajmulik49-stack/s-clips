"""Intro planner + subscribe timeline (derived spec §15.3/15.5): events on beats, whip lands on the downbeat."""
import numpy as np
import pytest

from engine.audio import voice as V
from engine.compose import show as S
from engine.compose import subscribe as SUB
from engine.models import TimelineBlock
from engine.music.analysis import MusicMap, Section
from engine.music.beatmap import BeatMap

FPS = 30


def make_mm(first_sung: float, n_beats=300, drift=True) -> MusicMap:
    ibi = np.linspace(0.50, 0.56, n_beats) if drift else np.full(n_beats, 0.5)
    beats = np.cumsum(np.r_[0.30, ibi])
    bm = BeatMap(beats, 1, float(beats[-1] + 3))
    blocks = [TimelineBlock(letter="A", word="apple", pass_index=0, start_s=first_sung, end_s=first_sung + 4.0)]
    n30 = int(bm.duration * 30)
    return MusicMap(path="", sha="t", duration=bm.duration, beatmap=bm, tempo_times=beats[:-1], tempo_bpm=60 / ibi,
                    drift_pct=3.0, energy=np.full(n30, 0.6, np.float32), bass=np.full(n30, 0.5, np.float32),
                    onsets=[], sections=[Section("mid", 0.0, bm.duration)], blocks=blocks)


@pytest.fixture(autouse=True)
def fake_tts(monkeypatch):
    t = np.arange(V.SR * 2) / V.SR
    y = (np.sin(2 * np.pi * 220 * t) * 0.4).astype(np.float32)
    y[int(1.3 * V.SR): int(1.45 * V.SR)] = 0
    monkeypatch.setattr(V, "synthesize", lambda text, voice, speed, log=print: (y, "kokoro"))
    monkeypatch.setattr(V, "VOICE_DIR", V.ROOT / "no_user_voice")


def plan(first_sung, seed=1, variant=None):
    mm = make_mm(first_sung)
    return mm, S.plan_intro(np.random.Generator(np.random.PCG64(seed)), mm, variant=variant, log=lambda *a: None)


def test_four_bar_intro_ends_on_the_downbeat_before_the_first_sung_word():
    mm, p = plan(11.0)
    assert p.bars == 4 and len(p.bar_t) == 5
    assert p.T1 in set(mm.beatmap.bar_starts) and p.bar_t[-1] == p.T1
    assert 11.0 - mm.beatmap.bar_seconds_at(11.0) < p.T1 <= 11.0 + 0.12
    assert all(b in set(mm.beatmap.bar_starts) for b in p.bar_t)                # consecutive downbeats
    assert np.all(np.diff(p.bar_t) > 0)


def test_two_bar_intro_when_the_first_sung_word_arrives_sooner():
    mm, p = plan(5.0)
    assert p.bars == 2 and p.T1 - p.t0 == pytest.approx(p.bar_t[-1] - p.bar_t[0])


def test_whip_and_A_land_exactly_on_the_downbeat_frame():
    _, p = plan(11.0)
    assert round((p.whip_t0 + S.WHIP_F / FPS) * FPS) == round(p.T1 * FPS)        # pan ends on T1
    assert round((p.a_drop_t0 + 9 / FPS) * FPS) == round(p.T1 * FPS)             # A lands on T1


def test_voice_line_is_one_bar_and_freeze_is_on_a_beat_inside_the_line_bar(monkeypatch):
    monkeypatch.setattr(V, "ENABLED", True)
    mm, p = plan(11.0)
    bar = p.bar_t[p.voice_bar + 1] - p.bar_t[p.voice_bar]
    assert len(p.line.audio) == int(round(bar * V.SR))
    assert p.bar_t[p.voice_bar] < p.freeze_t < p.whip_t0
    assert mm.beatmap.on_beat_frame_error(p.freeze_t) < 1.0
    assert p.title_t == p.bar_t[p.voice_bar]                                      # title pops on the downbeat


@pytest.mark.parametrize("variant", S.VARIANTS)
def test_every_planned_event_is_within_one_frame_of_a_beat(variant):
    mm, p = plan(11.0, variant=variant)
    bp0 = float(mm.beatmap.beat_pos(p.t0))
    for k in range(6):
        sb, dur = S.kid_schedule(variant, k, False)
        if dur:
            t = float(mm.beatmap.time_of_beat(bp0 + sb + dur))
            assert mm.beatmap.on_beat_frame_error(t) < 1.0
    for b in S.LETTER_BEATS:
        t = float(mm.beatmap.time_of_beat(bp0 + b))
        land = t - S.DROP_F / FPS + S.DROP_F / FPS
        assert mm.beatmap.on_beat_frame_error(land) < 1.0
    for t in (p.title_t, p.freeze_t, p.T1):
        assert mm.beatmap.on_beat_frame_error(t) < 1.0


def test_variants_are_all_reachable_and_seed_deterministic():
    seen = {plan(11.0, seed=s)[1].variant for s in range(40)}
    assert seen == set(S.VARIANTS)
    a, b = plan(11.0, seed=9)[1], plan(11.0, seed=9)[1]
    assert (a.variant, a.t0, a.line.text) == (b.variant, b.t0, b.line.text)


def test_lyric_free_song_still_plans_an_intro():
    mm = make_mm(11.0)
    mm.blocks = []
    p = S.plan_intro(np.random.Generator(np.random.PCG64(3)), mm, log=lambda *a: None)
    assert p.bars in (2, 4) and p.T1 in set(mm.beatmap.bar_starts)


def test_subscribe_timeline_click_is_on_a_beat_and_ordered():
    assert SUB.timeline(0.0)["pop"] == 0.0 and SUB.timeline(1.0)["pop"] == pytest.approx(1.0, abs=0.12)
    assert SUB.timeline(0.9)["cursor_u"] == 0.0 and SUB.timeline(2.0)["cursor_u"] == pytest.approx(0.5, abs=0.05)
    assert SUB.timeline(3.0)["cursor_u"] == pytest.approx(1.0)
    assert not SUB.timeline(2.99)["subscribed"] and SUB.timeline(3.0)["pressing"]
    assert SUB.timeline(3.5)["subscribed"] and abs(SUB.timeline(3.5)["bell_rot"]) > 0
    assert SUB.timeline(8.0)["subscribed"] and abs(SUB.timeline(8.0)["bell_rot"]) < 2.0     # bell settles
