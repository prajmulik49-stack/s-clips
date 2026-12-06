"""Quality gates for a re-arrangement, measured against the user's original song (no listening required, no ML).

* loudness / true peak at the YouTube target;
* timing: our kicks vs the original kick attacks on the beats both play (median / p90 offset in ms);
* harmony: per-beat chroma of the new backing vs the original instruments (bass + other) - same chords;
* vocal fit: vocal chroma agreement with the new backing relative to the original backing (no clashes);
* vocal clarity: vocal / backing energy in the 1-4 kHz presence band vs the original mix (lyrics stay clear);
* tonal balance: octave-band long-term spectrum of the new mix vs the original mix at equal loudness.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from engine.audio import dsp

AN = 22050
HOP = 512
GATES = {
    "lufs_err": 1.0,            # |LUFS - target|
    "true_peak_db": -0.9,       # max
    "timing_median_ms": 6.0,    # max median |kick attack offset| (ms); ~10 ms is where flams become audible
    "timing_p90_ms": 25.0,      # max
    "chord_agreement": 0.70,    # min mean cosine of beat chroma, new backing vs original instruments
    "vocal_fit_ratio": 0.92,    # min (vocal/new-backing agreement) / (vocal/original-backing agreement)
    "vocal_clarity_db": -2.5,   # min change of the presence-band vocal/backing ratio vs the original
    "balance_max_db": 7.0,      # max octave-band deviation 63 Hz .. 8 kHz
    "fullness_ratio": 0.85,     # min: share of sung moments where the backing fills the 250 Hz-4 kHz band, vs original
}
OCTAVES = (63, 125, 250, 500, 1000, 2000, 4000, 8000)


def _mono(x: np.ndarray, sr: int = dsp.SR) -> np.ndarray:
    import librosa
    m = x.mean(axis=1) if x.ndim == 2 else x
    return librosa.resample(m.astype(np.float32), orig_sr=sr, target_sr=AN)


def kick_offsets_ms(orig_drums: np.ndarray, kick_times, beats: np.ndarray) -> np.ndarray:
    """Timing on the beats where both songs have a kick: original hit's transient start (``harmony.transient_start``,
    first rise above the local noise floor) minus our kick's exact start time. Positive = ours is early (ms)."""
    from engine.music.harmony import peak_env, transient_start
    e, rate = peak_env(orig_drums, dsp.SR)
    kt = np.asarray(kick_times, float)
    out = []
    for b in beats:
        if kt.size == 0:
            break
        j = int(np.argmin(np.abs(kt - b)))
        if abs(kt[j] - b) > 0.015:
            continue
        ts = transient_start(e, rate, kt[j])
        if not np.isnan(ts):
            out.append((ts - kt[j]) * 1000)
    return np.array(out, float)


def _beat_chroma(y: np.ndarray, beats: np.ndarray) -> np.ndarray:
    import librosa
    c = librosa.feature.chroma_cqt(y=y, sr=AN, hop_length=HOP)
    fr = librosa.time_to_frames(beats, sr=AN, hop_length=HOP)
    out = []
    for a, b in zip(fr[:-1], fr[1:]):
        out.append(c[:, a:max(b, a + 1)].mean(axis=1))
    return np.array(out)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def _band_db(y: np.ndarray, lo: float, hi: float) -> float:
    return float(10 * np.log10(np.mean(dsp.bandpass(y, lo, hi) ** 2) + 1e-12))


def _fill(y: np.ndarray) -> float:
    """Share of 46 ms frames whose 250 Hz-4 kHz level is within 20 dB of the band's loud (p95) level: how continuously
    the backing supports the voice (gaps = thin / empty-sounding arrangement)."""
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=1024)) ** 2
    f = librosa.fft_frequencies(sr=AN, n_fft=2048)
    band = 10 * np.log10(S[(f >= 250) & (f < 4000)].sum(axis=0) + 1e-12)
    return float(np.mean(band > np.percentile(band, 95) - 20))


def _octave_spectrum(y: np.ndarray) -> np.ndarray:
    from scipy import signal
    f, p = signal.welch(y, fs=AN, nperseg=8192)
    return np.array([10 * np.log10(p[(f >= o / np.sqrt(2)) & (f < o * np.sqrt(2))].mean() + 1e-15) for o in OCTAVES])


def check(arr, stems: Path, harmony, original_mix: Path | None = None) -> dict:
    """``arr``: an ``Arrangement`` (audio, backing, drums). Returns metrics + per-gate pass flags + overall ``ok``."""
    m: dict = {}
    m["lufs"] = round(dsp.loudness(arr.audio), 2)
    m["lufs_err"] = round(abs(m["lufs"] - (-14.0)), 2)
    m["true_peak_db"] = round(dsp.true_peak_db(arr.audio), 2)

    od, _ = sf.read(str(stems / "drums.wav"), dtype="float32", always_2d=True)
    off = kick_offsets_ms(od.mean(axis=1), arr.kick_times, np.asarray(harmony.beats))
    m["timing_pairs"] = int(len(off))
    m["timing_median_ms"] = round(float(np.median(np.abs(off))), 1) if len(off) else 0.0
    m["timing_p90_ms"] = round(float(np.percentile(np.abs(off), 90)), 1) if len(off) else 0.0
    m["timing_bias_ms"] = round(float(np.median(off)), 1) if len(off) else 0.0

    beats = np.asarray(harmony.beats)
    ob = sum(sf.read(str(stems / f"{s}.wav"), dtype="float32", always_2d=True)[0] for s in ("bass", "other"))
    ov, _ = sf.read(str(stems / "vocals.wav"), dtype="float32", always_2d=True)
    y_ob, y_nb, y_v = _mono(ob), _mono(arr.backing), _mono(ov)
    C_o, C_n, C_v = _beat_chroma(y_ob, beats), _beat_chroma(y_nb, beats), _beat_chroma(y_v, beats)
    act = (np.linalg.norm(C_o, axis=1) > np.percentile(np.linalg.norm(C_o, axis=1), 20))
    m["chord_agreement"] = round(float(_cos(C_o, C_n)[act].mean()), 3)
    von = np.asarray(harmony.vocal_on[: len(C_v)]) > 0.5
    fit_new, fit_old = _cos(C_v, C_n)[von].mean(), _cos(C_v, C_o)[von].mean()
    m["vocal_fit_ratio"] = round(float(fit_new / max(fit_old, 1e-9)), 3)

    # presence band ratio, measured only while the vocal sings
    vt = np.zeros(len(y_v), bool)
    for k in np.flatnonzero(von):
        vt[int(beats[k] * AN): int(beats[k + 1] * AN)] = True
    y_od = _mono(od)
    old_back = y_ob[: len(vt)] + y_od[: len(vt)]
    new_back = y_nb[: len(vt)]
    r_old = _band_db(y_v[vt], 1000, 4000) - _band_db(old_back[vt], 1000, 4000)
    r_new = _band_db(y_v[vt], 1000, 4000) - _band_db(new_back[vt], 1000, 4000)
    m["vocal_clarity_db"] = round(float(r_new - r_old), 2)

    m["fullness_ratio"] = round(_fill(new_back[vt]) / max(_fill(old_back[vt]), 1e-9), 3)

    if original_mix is not None:
        om, _ = sf.read(str(original_mix), dtype="float32", always_2d=True)
    else:                                              # the four stems sum back to the original mix
        om = ob + od + ov
    s_old, s_new = _octave_spectrum(_mono(om)), _octave_spectrum(_mono(arr.audio))
    dev = (s_new - s_new.mean()) - (s_old - s_old.mean())
    m["balance_db"] = [round(float(x), 1) for x in dev]
    m["balance_max_db"] = round(float(np.abs(dev).max()), 1)

    passed = {
        "lufs": m["lufs_err"] <= GATES["lufs_err"],
        "true_peak": m["true_peak_db"] <= GATES["true_peak_db"],
        "timing": m.get("timing_median_ms", 0) <= GATES["timing_median_ms"]
        and m.get("timing_p90_ms", 0) <= GATES["timing_p90_ms"],
        "chords": m["chord_agreement"] >= GATES["chord_agreement"],
        "vocal_fit": m["vocal_fit_ratio"] >= GATES["vocal_fit_ratio"],
        "vocal_clarity": m["vocal_clarity_db"] >= GATES["vocal_clarity_db"],
        "balance": m["balance_max_db"] <= GATES["balance_max_db"],
        "fullness": m["fullness_ratio"] >= GATES["fullness_ratio"],
    }
    m["pass"] = passed
    m["ok"] = all(passed.values())
    return m
