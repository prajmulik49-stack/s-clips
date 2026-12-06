"""Re-arranger: determinism, variety, maximin plan choice, mastering, beat-transient detection, end-to-end on synthetic stems."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from engine.audio import dsp
from engine.creative.arrange import arrange
from engine.music.harmony import Harmony, peak_env, transient_start
from engine.music.rearrange import choose_plan, distance

SR = dsp.SR
BPM = 120.0
DUR = 16.0


def _harmony(dur: float = DUR) -> Harmony:
    ibi = 60.0 / BPM
    beats = list(np.arange(0.5, dur - 0.5, ibi))
    prog = [(7, "maj"), (0, "maj"), (2, "maj"), (7, "maj")]           # G C D G, one chord per bar
    chords = [list(prog[(k // 4) % 4]) for k in range(len(beats))]
    return Harmony(beats=beats, bar_phase=0, key_pc=7, key_mode="maj", chords=chords, bass_pc=[c[0] for c in chords],
                   vocal_on=[1.0 if 2.5 < b < dur - 2 else 0.0 for b in beats], vocal_pc=[[0.0] * 12 for _ in beats],
                   chord_conf=1.0, duration=dur)


@pytest.fixture(scope="module")
def stems(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("stems")
    h = _harmony()
    n = int(DUR * SR)
    t = np.arange(n) / SR
    voc = 0.2 * np.sin(2 * np.pi * 392 * t) * ((t > 2.5) & (t < DUR - 2))
    drums = np.zeros(n)
    for b in h.beats:
        i = int(b * SR)
        k = np.arange(min(4000, n - i))
        drums[i:i + len(k)] += 0.8 * np.sin(2 * np.pi * 60 * k / SR) * np.exp(-k / 800)
    bass, other = np.zeros(n), np.zeros(n)
    for k, b in enumerate(h.beats):                     # the original instruments play the progression of ``h``
        r, q = h.chords[k]
        i0, i1 = int(b * SR), min(n, int((b + 60.0 / BPM) * SR))
        tt = t[i0:i1]
        bass[i0:i1] = 0.2 * np.sin(2 * np.pi * dsp.midi_hz(36 + r) * tt)
        for iv in ((0, 4, 7) if q == "maj" else (0, 3, 7)):
            other[i0:i1] += 0.1 * np.sin(2 * np.pi * dsp.midi_hz(60 + r + iv) * tt)
    for name, y in (("vocals", voc), ("drums", drums), ("bass", bass), ("other", other)):
        sf.write(str(d / f"{name}.wav"), np.stack([y, y], axis=1).astype(np.float32), SR)
    h.save(d / "harmony.json")
    return d


def test_plan_is_deterministic_and_varied(stems):
    h = Harmony.load(stems / "harmony.json")
    a = arrange(stems, h, 11, plan_only=True, say=lambda *x: None).descriptor
    b = arrange(stems, h, 11, plan_only=True, say=lambda *x: None).descriptor
    assert a == b
    ds = [arrange(stems, h, s, plan_only=True, say=lambda *x: None).descriptor for s in range(40)]
    assert len({d["groove"] for d in ds}) >= 8
    assert len({d["comp"] for d in ds}) >= 25
    assert len({tuple(sorted(d.items())) for d in ds}) == 40


def test_maximin_avoids_used_arrangements(stems):
    h = Harmony.load(stems / "harmony.json")
    cands = [(s, arrange(stems, h, s, plan_only=True, say=lambda *x: None).descriptor) for s in range(24)]
    used = [cands[0][1], cands[1][1]]
    best = choose_plan(cands, used, used)[0]
    assert best[2] == max(min(distance(d, u) for u in used) for _, d in cands)
    assert best[1] not in used


def test_master_hits_youtube_loudness():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((SR * 6, 2)) * 0.05
    y = dsp.master(x, -14.0, -1.0)
    assert abs(dsp.loudness(y) - -14.0) < 0.6
    assert dsp.true_peak_db(y) <= -0.9


def test_transient_start_finds_hit_within_a_millisecond():
    n = SR * 2
    y = np.random.default_rng(2).standard_normal(n) * 1e-3
    hit = int(1.2345 * SR)
    k = np.arange(3000)
    y[hit:hit + 3000] += np.sin(2 * np.pi * 80 * k / SR) * np.exp(-k / 600)
    e, rate = peak_env(y, SR)
    assert abs(transient_start(e, rate, 1.24) - 1.2345) < 0.0015


def test_poly_saw_accepts_vibrato():
    f = 220 * (1 + 0.01 * np.sin(np.linspace(0, 20, 4410)))
    y = dsp.poly_saw(f, 4410)
    assert y.shape == (4410,) and np.isfinite(y).all() and np.abs(y).max() <= 1.5


def test_full_arrangement_on_synthetic_stems(stems):
    from engine.music.arrange_qa import check
    h = Harmony.load(stems / "harmony.json")
    a = arrange(stems, h, 5, say=lambda *x: None)
    assert a.audio.shape == (int(DUR * SR), 2)
    assert abs(dsp.loudness(a.audio) - -14.0) < 1.0
    assert a.notes > 50 and len(a.log) > 80
    q = check(a, stems, h)
    assert q["pass"]["lufs"] and q["pass"]["true_peak"] and q["pass"]["chords"]
    assert q["timing_median_ms"] <= 6.0
