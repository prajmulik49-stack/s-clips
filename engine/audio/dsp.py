"""Audio DSP primitives for the arranger (infrastructure, no creative choices).

Every musical / timbral number is an argument; the creative layer (``engine/creative/arrange.py``) samples
them with ``P``.
Mono float32 signals at ``SR`` unless stated. Pure numpy + scipy.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

SR = 44100
A4_HZ = 440.0
A4_MIDI = 69
SEMITONES = 12
EPS = 1e-9
MS = 1e-3
NOTE_RELEASE_S = 0.08
ACTIVE_FRACTION = 0.02          # samples above 2 % of the peak count as "playing" when measuring a layer's RMS


def midi_hz(m) -> np.ndarray | float:
    return A4_HZ * 2.0 ** ((np.asarray(m, dtype=np.float64) - A4_MIDI) / SEMITONES)


def db_to_amp(db):
    return 10 ** (np.asarray(db, dtype=np.float64) / 20.0)


def tvec(dur: float) -> np.ndarray:
    return np.arange(int(round(dur * SR)), dtype=np.float64) / SR


# ── envelopes ────────────────────────────────────────────────────────────────
def adsr(n: int, a: float, d: float, s: float, r: float, gate: float) -> np.ndarray:
    """Linear-attack, exponential decay / release envelope of ``n`` samples; ``gate`` = held seconds before release."""
    t = np.arange(n) / SR
    env = np.empty(n)
    a = max(a, 1e-4)
    att = t < a
    env[att] = t[att] / a
    dec = ~att
    td = t[dec] - a
    env[dec] = s + (1.0 - s) * np.exp(-td / max(d, 1e-4))
    rel = t > gate
    if rel.any():
        g = env[np.argmax(rel) - 1] if np.argmax(rel) > 0 else env[0]
        env[rel] = g * np.exp(-(t[rel] - gate) / max(r, 1e-4))
    return env


def exp_decay(n: int, tau: float) -> np.ndarray:
    return np.exp(-np.arange(n) / SR / max(tau, 1e-5))


# ── filters ──────────────────────────────────────────────────────────────────
def lowpass(x: np.ndarray, hz: float, order: int = 2) -> np.ndarray:
    hz = float(np.clip(hz, 20.0, SR * 0.45))
    return signal.sosfilt(signal.butter(order, hz, "lowpass", fs=SR, output="sos"), x)


def highpass(x: np.ndarray, hz: float, order: int = 2) -> np.ndarray:
    hz = float(np.clip(hz, 10.0, SR * 0.45))
    return signal.sosfilt(signal.butter(order, hz, "highpass", fs=SR, output="sos"), x)


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, [max(lo, 10.0), min(hi, SR * 0.45)], "bandpass", fs=SR, output="sos"), x)


def peaking(x: np.ndarray, hz: float, gain_db: float, q: float) -> np.ndarray:
    """RBJ peaking EQ."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * hz / SR
    al = np.sin(w0) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w0), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w0), 1 - al / A])
    return signal.lfilter(b / a[0], a / a[0], x, axis=-1)


def shelf(x: np.ndarray, hz: float, gain_db: float, high: bool) -> np.ndarray:
    """RBJ shelving EQ (slope 1)."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * hz / SR
    al = np.sin(w0) / 2 * np.sqrt(2)
    c, sA = np.cos(w0), 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * c + sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sA)]
        a = [(A + 1) - (A - 1) * c + sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sA]
    else:
        b = [A * ((A + 1) - (A - 1) * c + sA), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sA)]
        a = [(A + 1) + (A - 1) * c + sA, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sA]
    b, a = np.array(b), np.array(a)
    return signal.lfilter(b / a[0], a / a[0], x)


def env_lowpass(x: np.ndarray, f0: float, f1: float, tau: float, blocks: int = 64) -> np.ndarray:
    """Time-varying one-pole lowpass sweeping f1 -> f0 with time constant tau (filter-envelope for synths)."""
    n = len(x)
    out = np.empty(n)
    y = 0.0
    edges = np.linspace(0, n, max(2, n // blocks + 1)).astype(int)
    for i in range(len(edges) - 1):
        s, e = edges[i], edges[i + 1]
        f = f0 + (f1 - f0) * np.exp(-s / SR / max(tau, 1e-4))
        k = 1 - np.exp(-2 * np.pi * min(f, SR * 0.45) / SR)
        seg, zi = signal.lfilter([k], [1, k - 1], x[s:e], zi=[y * (1 - k)])
        out[s:e] = seg
        y = seg[-1] if len(seg) else y
    return out


# ── oscillators / voices ─────────────────────────────────────────────────────
def poly_saw(f: float, n: int, phase: float = 0.0) -> np.ndarray:
    """Band-limited sawtooth (PolyBLEP); ``f`` may be a per-sample array (vibrato / glide)."""
    dt = np.broadcast_to(np.asarray(f, dtype=np.float64) / SR, (n,))
    t = (phase + np.concatenate([[0.0], np.cumsum(dt[:-1])])) % 1.0
    y = 2 * t - 1
    m = t < dt
    x = t[m] / dt[m]
    y[m] -= x + x - x * x - 1
    m = t > 1 - dt
    x = (t[m] - 1) / dt[m]
    y[m] -= x * x + x + x + 1
    return y


def sine(f, n: int, phase: float = 0.0) -> np.ndarray:
    f = np.broadcast_to(np.asarray(f, dtype=np.float64), (n,))
    return np.sin(2 * np.pi * (phase + np.cumsum(f) / SR))


def fm_voice(f: float, n: int, ratio: float, index: float, index_tau: float, env: np.ndarray,
             ratio2: float = 0.0, index2: float = 0.0) -> np.ndarray:
    """2-operator FM (plus optional second modulator): electric piano / bell / mallet colours."""
    t = np.arange(n) / SR
    idx = index * np.exp(-t / max(index_tau, 1e-4))
    mod = idx * np.sin(2 * np.pi * f * ratio * t)
    if index2:
        mod = mod + index2 * np.exp(-t / max(index_tau * 0.5, 1e-4)) * np.sin(2 * np.pi * f * ratio2 * t)
    return np.sin(2 * np.pi * f * t + mod) * env


def modal(f: float, n: int, ratios, amps, taus) -> np.ndarray:
    """Sum of exponentially decaying partials (marimba, glockenspiel, kalimba, bells)."""
    t = np.arange(n) / SR
    y = np.zeros(n)
    for r, a, tau in zip(ratios, amps, taus):
        if f * r < SR * 0.45:
            y += a * np.sin(2 * np.pi * f * r * t) * np.exp(-t / max(tau, 1e-4))
    return y


def karplus(f: float, n: int, damp: float, bright: float, rng: np.random.Generator) -> np.ndarray:
    """Karplus-Strong plucked string (ukulele / guitar / harp)."""
    period = max(2, int(round(SR / f)))
    burst = lowpass(rng.uniform(-1, 1, period), max(200.0, bright))
    out = np.zeros(n)
    buf = burst.copy()
    pos = 0
    # vectorised by period-sized chunks: y[k] = damp * 0.5 * (y[k-P] + y[k-P-1])
    out[:min(period, n)] = buf[:min(period, n)]
    k = period
    while k < n:
        e = min(n, k + period)
        prev = out[k - period:e - period]
        prev1 = np.concatenate([[out[k - period - 1] if k - period - 1 >= 0 else 0.0], prev[:-1]])
        out[k:e] = damp * 0.5 * (prev + prev1)
        k = e
        pos += 1
    return out


# ── drums ────────────────────────────────────────────────────────────────────
def kick(n: int, f_hi: float, f_lo: float, pitch_tau: float, amp_tau: float, click: float,
         rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    f = f_lo + (f_hi - f_lo) * np.exp(-t / pitch_tau)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / amp_tau)
    c = highpass(rng.standard_normal(n), 2000.0) * np.exp(-t / 0.003) * click
    return np.tanh((body + c) * 1.3)


def snare(n: int, tone_hz: float, tone_tau: float, noise_tau: float, noise_lo: float, noise_hi: float, mix: float,
          rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * tone_hz * t) * np.exp(-t / tone_tau)
    nz = bandpass(rng.standard_normal(n), noise_lo, noise_hi) * np.exp(-t / noise_tau)
    nz /= max(np.abs(nz).max(), 1e-9)
    return (1 - mix) * tone + mix * nz


def clap(n: int, spread: float, tau: float, lo: float, hi: float, bursts: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    nz = bandpass(rng.standard_normal(n), lo, hi)
    env = np.zeros(n)
    for b in range(bursts):
        t0 = b * spread
        m = t >= t0
        env[m] += np.exp(-(t[m] - t0) / (tau if b == bursts - 1 else spread * 0.6))
    y = nz * env
    return y / max(np.abs(y).max(), 1e-9)


METAL_RATIOS = (1.0, 1.4471, 1.6170, 1.9265, 2.5028, 2.6637)     # TR-808 hi-hat oscillator spacing


def hat(n: int, base_hz: float, tau: float, hp_hz: float, metal: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    sq = sum(np.sign(np.sin(2 * np.pi * base_hz * r * t + rng.uniform(0, 2 * np.pi))) for r in METAL_RATIOS)
    src = metal * sq / len(METAL_RATIOS) + (1 - metal) * rng.standard_normal(n)
    y = highpass(src, hp_hz, order=4) * np.exp(-t / tau)
    return y / max(np.abs(y).max(), 1e-9)


def shaker(n: int, rise: float, tau: float, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    env = (1 - np.exp(-t / max(rise, 1e-4))) * np.exp(-t / tau)
    y = bandpass(rng.standard_normal(n), lo, hi) * env
    return y / max(np.abs(y).max(), 1e-9)


def tom(n: int, f_hi: float, f_lo: float, tau: float) -> np.ndarray:
    t = np.arange(n) / SR
    f = f_lo + (f_hi - f_lo) * np.exp(-t / (tau * 0.4))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / tau)


# ── effects ──────────────────────────────────────────────────────────────────
_COMB = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)          # Freeverb tunings (samples @ 44.1 kHz)
_ALLPASS = (556, 441, 341, 225)
_STEREO_SPREAD = 23


def _comb_fb(x: np.ndarray, d: int, fb: float, damp: float) -> np.ndarray:
    """Freeverb lowpass-feedback comb as one exact IIR:
    y = z^-d (1 - damp z^-1) x / (1 - damp z^-1 - fb (1-damp) z^-d)."""
    b = np.zeros(d + 2)
    b[d], b[d + 1] = 1.0, -damp
    a = np.zeros(d + 1)
    a[0], a[1] = 1.0, -damp
    a[d] += -fb * (1 - damp)
    return signal.lfilter(b, a, x)


def _allpass(x: np.ndarray, d: int, g: float) -> np.ndarray:
    b = np.zeros(d + 1)
    b[0], b[d] = -g, 1.0
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -g
    return signal.lfilter(b, a, x)


def reverb(x: np.ndarray, room: float, damp: float, width: float) -> np.ndarray:
    """Freeverb-style stereo reverb (wet only). x mono -> (n, 2)."""
    fb = 0.7 + 0.28 * float(np.clip(room, 0, 1))
    inp = x * 0.015
    outs = []
    for side in (0, 1):
        acc = np.zeros(len(x))
        for c in _COMB:
            acc += _comb_fb(inp, c + side * _STEREO_SPREAD, fb, damp)
        for a in _ALLPASS:
            acc = _allpass(acc, a + side * _STEREO_SPREAD, 0.5)
        outs.append(acc)
    L, R = outs
    w1, w2 = (1 + width) / 2, (1 - width) / 2
    return np.stack([w1 * L + w2 * R, w1 * R + w2 * L], axis=1)


def delay(x: np.ndarray, sec: float, fb: float, lp_hz: float, taps: int) -> np.ndarray:
    d = int(sec * SR)
    y = np.zeros_like(x)
    g = 1.0
    cur = x
    for _ in range(taps):
        g *= fb
        cur = lowpass(np.concatenate([np.zeros(d), cur[:-d]]) if d < len(cur) else np.zeros_like(cur), lp_hz)
        y += g * cur
    return y


def envelope_follower(x: np.ndarray, att: float, rel: float) -> np.ndarray:
    """Peak envelope (decimated to 1 ms blocks, then upsampled) for compressors / ducking."""
    blk = max(1, SR // 1000)
    n = len(x)
    m = int(np.ceil(n / blk))
    pk = np.abs(np.pad(x, (0, m * blk - n))).reshape(m, blk).max(axis=1)
    a_att = np.exp(-1.0 / max(att * 1000, 1e-3))
    a_rel = np.exp(-1.0 / max(rel * 1000, 1e-3))
    env = np.empty(m)
    e = 0.0
    for i, v in enumerate(pk):
        e = a_att * e + (1 - a_att) * v if v > e else a_rel * e + (1 - a_rel) * v
        env[i] = e
    return np.repeat(env, blk)[:n]


def compress(x: np.ndarray, thresh_db: float, ratio: float, att: float, rel: float, key: np.ndarray | None = None
             ) -> np.ndarray:
    """Feed-forward compressor; x may be (n,) or (n, 2); ``key`` = sidechain signal (mono)."""
    k = key if key is not None else (np.abs(x).max(axis=1) if x.ndim == 2 else x)
    env = envelope_follower(k, att, rel)
    lev = 20 * np.log10(np.maximum(env, 1e-6))
    over = np.maximum(lev - thresh_db, 0.0)
    gain = 10 ** (-(over - over / ratio) / 20)
    return x * (gain[:, None] if x.ndim == 2 else gain)


def duck(x: np.ndarray, trigger: np.ndarray, depth: float, release: float) -> np.ndarray:
    """Sidechain 'pump': gain dips by ``depth`` (0..1) at each trigger hit and recovers with ``release`` seconds."""
    env = envelope_follower(trigger, 0.001, release)
    env = env / max(env.max(), 1e-9)
    g = 1 - depth * env
    return x * (g[:, None] if x.ndim == 2 else g)


def pan(x: np.ndarray, p: float) -> np.ndarray:
    """Constant-power pan, p in [-1, 1]."""
    a = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1)


def chorus(x: np.ndarray, rate: float, depth_ms: float, mix: float) -> np.ndarray:
    """Stereo chorus via modulated fractional delay (linear interpolation). x mono -> (n, 2)."""
    n = len(x)
    t = np.arange(n) / SR
    base = 0.012 * SR
    outs = []
    for ph in (0.0, np.pi / 2):
        d = base + depth_ms / 1000 * SR * (1 + np.sin(2 * np.pi * rate * t + ph)) / 2
        idx = np.arange(n) - d
        i0 = np.clip(np.floor(idx).astype(int), 0, n - 1)
        fr = idx - np.floor(idx)
        i1 = np.clip(i0 + 1, 0, n - 1)
        wet = (1 - fr) * x[i0] + fr * x[i1]
        wet[idx < 0] = 0
        outs.append((1 - mix) * x + mix * wet)
    return np.stack(outs, axis=1)


# ── tonal matching ──
MATCH_OCTAVES = (31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)
MATCH_MAX_DB = 6.0
MATCH_Q = 1.0


def octave_db(x: np.ndarray) -> np.ndarray:
    """Long-term level per octave band (dB), mono or stereo input."""
    m = x.mean(axis=1) if x.ndim == 2 else x
    f, p = signal.welch(m, fs=SR, nperseg=16384)
    return np.array([10 * np.log10(p[(f >= o / np.sqrt(2)) & (f < o * np.sqrt(2))].mean() + 1e-15)
                     for o in MATCH_OCTAVES])


def tone_match(x: np.ndarray, ref: np.ndarray, amount: float) -> np.ndarray:
    """Graphic EQ (one peaking band per octave) moving x's long-term spectrum toward ref's (shape only, not level),
    by ``amount`` (0..1), each band capped at ±MATCH_MAX_DB. x (n, 2) or (n,)."""
    dx, dr = octave_db(x), octave_db(ref)
    diff = (dr - dr.mean()) - (dx - dx.mean())
    g = np.clip(diff * amount, -MATCH_MAX_DB, MATCH_MAX_DB)
    y = np.asarray(x, np.float64)
    for hz, gdb in zip(MATCH_OCTAVES, g):
        if abs(gdb) < 0.25 or hz >= SR * 0.45:
            continue
        y = peaking(y.T, hz, float(gdb), MATCH_Q).T if y.ndim == 2 else peaking(y, hz, float(gdb), MATCH_Q)
    return y


# ── mastering ────────────────────────────────────────────────────────────────
def true_peak_limit(x: np.ndarray, ceiling_db: float, release: float) -> np.ndarray:
    """Look-ahead brickwall limiter on 4x-oversampled peaks (stereo (n, 2))."""
    ceil = 10 ** (ceiling_db / 20)
    over = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.abs(over).max(axis=1).reshape(-1, 4).max(axis=1)[: len(x)]
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    la = int(0.002 * SR)
    need = np.minimum.accumulate(np.concatenate([need[la:], np.ones(la)])[::-1])[::-1] if False else \
        _min_filter(need, la)
    a = np.exp(-1.0 / (release * SR))
    g = signal.lfilter([1 - a], [1, -a], need - 1.0, zi=[0.0])[0] + 1.0
    g = np.minimum(g, need)
    return x * g[:, None]


def _min_filter(v: np.ndarray, w: int) -> np.ndarray:
    from scipy.ndimage import minimum_filter1d
    return minimum_filter1d(v, size=2 * w + 1, origin=0, mode="nearest")


def loudness(x: np.ndarray) -> float:
    import pyloudnorm as pyln
    return float(pyln.Meter(SR).integrated_loudness(x))


def true_peak_db(x: np.ndarray) -> float:
    over = signal.resample_poly(x, 4, 1, axis=0)
    return float(20 * np.log10(max(np.abs(over).max(), 1e-9)))


def master(x: np.ndarray, lufs: float, ceiling_db: float) -> np.ndarray:
    """Normalise to integrated loudness ``lufs`` and true-peak limit to ``ceiling_db`` (two passes)."""
    for _ in range(3):
        g = 10 ** ((lufs - loudness(x)) / 20)
        x = true_peak_limit(x * g, ceiling_db, 0.08)
        if abs(loudness(x) - lufs) < 0.3:
            break
    return x.astype(np.float32)
