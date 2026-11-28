"""Tempo / onset analysis for an existing song (spec §6.1 steps 1, 4).

Beat trackers quantise to their analysis hop and slip by a beat when sections change feel, so we
use a **comb-filter phase fold**: for every candidate period T we fold the onset-strength
envelope modulo T into 64 phase bins; the right T concentrates energy into one bin. This gives a
precise global tempo (±0.05 BPM) and shows *tempo drift* (per-window fits), which decides whether
the song can sit on a rigid bar grid or must be placed block-by-block by seconds.

Pure numpy/librosa — no ML.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOP = 128


@dataclass
class TempoInfo:
    bpm: float
    period: float
    t0: float                       # time of a beat (phase of the fold peak)
    coherence: float                # peak/mean of the folded histogram (>1.5 ⇒ clear pulse)
    windows: list[tuple[float, float]] = field(default_factory=list)  # (window start s, bpm)
    stable: bool = True             # window tempi within ±1.5 % of the global tempo
    oenv: np.ndarray | None = None
    times: np.ndarray | None = None


def onset_envelope(y: np.ndarray, sr: int, hop: int = HOP) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop)
    return oenv, times


def _fold(times: np.ndarray, oenv: np.ndarray, T: float, bins: int = 64) -> tuple[float, int]:
    ph = ((times % T) / T * bins).astype(int) % bins
    h = np.bincount(ph, weights=oenv, minlength=bins)
    h = np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(3) / 3, "same")[2:-2]
    return float(h.max() / max(h.mean(), 1e-9)), int(h.argmax())


def estimate_tempo(y: np.ndarray, sr: int, lo_bpm: float = 95.0, hi_bpm: float = 135.0,
                   window_s: float = 30.0) -> TempoInfo:
    oenv, times = onset_envelope(y, sr)
    Ts = np.arange(60 / hi_bpm, 60 / lo_bpm, 0.0002)
    scores = np.array([_fold(times, oenv, T)[0] for T in Ts])
    T = float(Ts[scores.argmax()])
    coherence, peak_bin = _fold(times, oenv, T)
    t0 = (peak_bin + 0.5) / 64 * T
    windows: list[tuple[float, float]] = []
    dur = len(y) / sr
    s = 0.0
    while s + window_s * 0.6 <= dur:
        m = (times >= s) & (times < s + window_s)
        if m.sum() > 50:
            sc = np.array([_fold(times[m], oenv[m], t)[0] for t in Ts])
            windows.append((round(s, 1), round(60 / float(Ts[sc.argmax()]), 2)))
        s += window_s
    spread = max(abs(b - 60 / T) / (60 / T) for _, b in windows) if windows else 0.0
    return TempoInfo(bpm=60 / T, period=T, t0=t0, coherence=coherence, windows=windows,
                     stable=spread <= 0.015, oenv=oenv, times=times)


def snap_to_onset(t: float, oenv: np.ndarray, times: np.ndarray, window: float = 0.18,
                  min_rel: float = 0.35) -> float:
    """Move ``t`` to the strongest onset peak within ±window (if one is ≥ min_rel of the local
    max). Vocal-word timestamps from ASR are ±50–100 ms; musical onsets are sharper."""
    m = (times >= t - window) & (times <= t + window)
    if not m.any():
        return t
    seg, tt = oenv[m], times[m]
    peaks = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0] + 1
    if len(peaks) == 0:
        return t
    cand = [i for i in peaks if seg[i] >= min_rel * seg.max()]
    if not cand:
        return t
    # prefer the strongest, break ties toward the ASR time
    best = max(cand, key=lambda i: (round(float(seg[i]), 3), -abs(tt[i] - t)))
    return float(tt[best])


def bar_index(t: float, first_downbeat: float, bar_period: float) -> int:
    return int(round((t - first_downbeat) / bar_period))
