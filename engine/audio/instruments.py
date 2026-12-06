"""Instrument recipes (acoustic structure: partial ratios of bars and bells, drawbar harmonics, string models).

These are physics, not creative choices: a marimba bar's overtones sit near 1 : 3.9 : 9.2 whoever plays it. Every
timbral choice (brightness, decay, FM index, cutoff, detune, attack...) arrives in ``p``, sampled by the arranger.
"""
from __future__ import annotations

import numpy as np

from engine.audio import dsp

SR = dsp.SR
TAIL_S = 2.5

MODAL = {   # ratios, relative amplitudes (scaled by brightness from the 2nd partial on), relative decay times
    "marimba": ((1.0, 3.93, 9.2), (1.0, 0.35, 0.12), (0.5, 0.06, 0.02)),
    "vibes": ((1.0, 4.0, 10.0), (1.0, 0.2, 0.05), (1.5, 0.3, 0.1)),
    "kalimba": ((1.0, 5.4, 8.9), (1.0, 0.3, 0.1), (0.6, 0.05, 0.02)),
    "steel": ((1.0, 2.0, 3.0, 4.1), (1.0, 0.6, 0.3, 0.2), (0.7, 0.4, 0.2, 0.1)),
    "glock": ((1.0, 2.76, 5.4), (1.0, 0.5, 0.33), (0.8, 0.4, 0.27)),
    "bell": ((1.0, 2.0, 2.4, 3.0, 4.5), (1.0, 0.5, 0.33, 0.25, 0.2), (1.5, 0.75, 0.5, 0.38, 0.3)),
    "music_box": ((1.0, 3.0, 6.1), (1.0, 0.5, 0.33), (0.8, 0.4, 0.27)),
    "chime": ((1.0, 2.6, 4.1, 5.8), (1.0, 0.5, 0.33, 0.25), (0.8, 0.4, 0.27, 0.2)),
}
ABSOLUTE_DECAY = {"marimba": (False, True, True), "vibes": (False, False, False), "kalimba": (False, True, True)}
TREMOLO = {"vibes": 0.25}
EP_TINE_RATIO = 14.0           # Rhodes-like tine partial
DRAWBARS = ((1, 1.0), (2, 1.0), (3, 0.5), (4, 0.3))
CHOIR_HARMONICS = (1, 2, 3, 4)
STRUM_S = 0.012


def tone(kind: str, f: float, p: dict, rng: np.random.Generator) -> np.ndarray:
    n = int(TAIL_S * SR)
    tt = np.arange(n) / SR
    if kind == "epiano":
        env = dsp.adsr(n, p["a"], p["decay"], 0.0, p["release"], TAIL_S)
        return dsp.fm_voice(f, n, 1.0, p["index"], p["itau"], env, ratio2=EP_TINE_RATIO, index2=p["bright"] * 0.6)
    if kind in MODAL:
        r, a, d = MODAL[kind]
        amps = [a[0]] + [x * p["bright"] for x in a[1:]]
        absd = ABSOLUTE_DECAY.get(kind, (False,) * len(r))
        taus = [d[i] if (i < len(absd) and absd[i]) else d[i] * p["decay"] for i in range(len(r))]
        y = dsp.modal(f, n, r, amps, taus)
        if kind in TREMOLO:
            y = y * (1 + TREMOLO[kind] * np.sin(2 * np.pi * p["vib"] * tt))
        return y
    if kind in ("uke", "harp"):
        return dsp.karplus(f, n, p["damp"], p["cutoff"] * (2 if kind == "harp" else 1), rng)
    if kind == "clav":
        return dsp.env_lowpass(dsp.poly_saw(f, n) * dsp.exp_decay(n, p["decay"] * 0.4), 600.0, p["cutoff"] * 2, 0.05)
    if kind == "organ":
        y = sum((w if h == 1 else w * p["drawbar"]) * dsp.sine(f * h, n) for h, w in DRAWBARS)
        return y * dsp.adsr(n, 0.01, 1.0, 1.0, p["release"], TAIL_S)
    if kind in ("strings", "warm_pad", "organ_pad", "choir"):
        vib = 1 + p["vib_d"] * np.sin(2 * np.pi * p["vib"] * tt)
        env = dsp.adsr(n, p["attack_slow"], 1.0, 1.0, p["release"] * 2, TAIL_S)
        if kind == "choir":
            return sum(dsp.sine(f * h * vib, n) / h for h in CHOIR_HARMONICS) * env
        if kind == "organ_pad":
            return (dsp.sine(f, n) + 0.5 * dsp.sine(f * 2, n) + 0.25 * dsp.sine(f * 3, n)) * env
        d = p["detune"] / 100
        y = sum(dsp.poly_saw(f * (1 + d * o) * vib, n, phase=rng.random()) for o in (-1, 0, 1))
        return dsp.lowpass(y, p["cutoff"] * (0.5 if kind == "warm_pad" else 1.0)) * env
    return bass(kind, f, n, p, rng)


def bass(kind: str, f: float, n: int, p: dict, rng: np.random.Generator) -> np.ndarray:
    env = dsp.adsr(n, p["a"], p["decay"], 0.6, p["release"], TAIL_S)
    if kind == "sub":
        return (dsp.sine(f, n) + 0.15 * dsp.sine(f * 2, n)) * env
    if kind == "saw":
        return dsp.env_lowpass(dsp.poly_saw(f, n), p["cutoff"] * 0.25, p["cutoff"], p["decay"] * 0.3) * env
    if kind == "square":
        sq = dsp.poly_saw(f, n) - dsp.poly_saw(f, n, phase=0.5)
        return dsp.lowpass(sq, p["cutoff"] * 0.4) * env
    if kind == "pluck":
        return dsp.karplus(f, n, p["damp"], p["cutoff"] * 0.6, rng) + 0.5 * dsp.sine(f, n) * env
    if kind == "fm":
        return dsp.fm_voice(f, n, 1.0, p["index"], p["itau"], env)
    return np.tanh(1.5 * (dsp.sine(f, n) + 0.3 * dsp.sine(f * 2, n))) * env       # round


# ── drum recipes that need fixed acoustic structure ─────────────────────────
RIM_PARTIALS = ((1.0, 2.3, 3.9), (1.0, 0.5, 0.25), (0.02, 0.012, 0.008))
TOM_HI, TOM_LO = (1.5, 1.2, 0.18), (1.0, 0.8, 0.22)        # start / end pitch ratio, decay
CRASH_BASE, CRASH_HP, CRASH_METAL = 0.7, 3500.0, 0.5


def rim(f: float, n: int) -> np.ndarray:
    r, a, t = RIM_PARTIALS
    return dsp.modal(f, n, r, a, t)


def tom(f: float, n: int, high: bool) -> np.ndarray:
    hi, lo, tau = TOM_HI if high else TOM_LO
    return dsp.tom(n, f * hi, f * lo, tau)


def crash(hat_base: float, tau: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return dsp.hat(n, rng=rng, base_hz=hat_base * CRASH_BASE, tau=tau, hp_hz=CRASH_HP, metal=CRASH_METAL)
