import numpy as np
import pytest

from engine.audio import voice as V


def tone(sec, f=220.0, gap_at=None, sr=V.SR):
    t = np.arange(int(sec * sr)) / sr
    y = (np.sin(2 * np.pi * f * t) * 0.5).astype(np.float32)
    if gap_at is not None:
        y[int(gap_at * sr): int((gap_at + 0.12) * sr)] = 0
    return y


def test_pools_meet_the_spec():
    assert len(V.INTRO_LINES) >= 12 and len(V.OUTRO_LINES) >= 6
    assert any("A B C D" in x for x in V.INTRO_LINES)
    assert len(set(V.INTRO_LINES)) == len(V.INTRO_LINES)


@pytest.mark.parametrize("bar_s", [1.7, 2.05, 2.4])
@pytest.mark.parametrize("src_s", [1.2, 2.0, 3.1])
def test_fit_to_bar_is_sample_exact_and_ends_inside_the_bar(bar_s, src_s):
    a, frac = V.fit_to_bar(tone(src_s, gap_at=src_s * 0.7), bar_s)
    assert len(a) == int(round(bar_s * V.SR))                 # exactly one bar
    assert 0.0 <= frac < 1.0
    assert np.abs(a[int(0.95 * len(a)):]).max() < 0.02        # leaves a short tail of silence
    assert np.abs(a).max() == pytest.approx(0.8, abs=1e-3)


def test_last_word_detection_finds_the_final_pause():
    y = V.trim_silence(tone(2.0, gap_at=1.3))
    assert V.last_word_start(y) == pytest.approx(1.42 / 2.0, abs=0.06)
    assert V.last_word_start(tone(0.05)) == pytest.approx(0.72)           # too short: fallback


def test_duck_envelope_is_minus_5_db_with_smooth_edges():
    g = V.duck_envelope(V.SR * 4, [(1.0, 3.0)], -5.0)
    assert g[int(2.0 * V.SR)] == pytest.approx(10 ** (-5 / 20), abs=1e-3)
    assert g[0] == pytest.approx(1.0, abs=1e-4) and g[-1] == pytest.approx(1.0, abs=1e-4)
    assert np.max(np.abs(np.diff(g))) < 0.01                               # no clicks


def test_narration_is_off_by_default_and_consumes_the_same_draws():
    assert V.ENABLED is False
    r1, r2 = np.random.Generator(np.random.PCG64(5)), np.random.Generator(np.random.PCG64(5))
    ln = V.pick_line(r1, "intro", 2.0)
    assert len(ln.audio) == 0 and ln.source == "off" and 0 < ln.last_word_frac < 1
    V.INTRO_LINES[int(r2.integers(0, len(V.INTRO_LINES)))]
    r2.integers(0, len(V.KOKORO_VOICES))
    assert r1.integers(0, 10**9) == r2.integers(0, 10**9)             # plans stay identical with narration off


def test_pick_line_is_deterministic_for_a_seed(monkeypatch):
    monkeypatch.setattr(V, "ENABLED", True)
    monkeypatch.setattr(V, "synthesize", lambda text, voice, speed, log=print: (tone(1.5), "kokoro"))
    monkeypatch.setattr(V, "VOICE_DIR", V.ROOT / "does_not_exist")
    r1 = V.pick_line(np.random.Generator(np.random.PCG64(5)), "intro", 2.0)
    r2 = V.pick_line(np.random.Generator(np.random.PCG64(5)), "intro", 2.0)
    r3 = V.pick_line(np.random.Generator(np.random.PCG64(6)), "intro", 2.0)
    assert r1.text == r2.text and np.array_equal(r1.audio, r2.audio)
    assert r3.source == "kokoro"
