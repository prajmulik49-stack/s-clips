"""Sound design layer (spec §13.4) + vocal envelope for lip-flap + the mixer.

SFX source order: (1) CC0 Kenney files dropped into ``assets/sfx/kenney/`` (the Kenney site blocks
scripted downloads, so they are placed by hand — see PROGRESS.md), else (2) deterministic numpy
synthesis (owned, no licence). Events are placed by the *timeline*: a landing at frame f gets its
SFX at exactly f / fps (≤ 1 frame, spec §13.7).

whoosh on drop-in · soft boing on landing (pitch varies by letter height) · pop on object appear ·
sparkle chime on stock transition · tiny blip on blinks (very low volume) · SFX ducked under vocals.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from engine.config import ROOT

SR = 48000


@dataclass(frozen=True)
class SfxEvent:
    t: float                 # seconds from the start of the video
    name: str                # whoosh | boing | pop | sparkle | blip | confetti | wipe
    gain: float = 1.0
    semitones: float = 0.0   # pitch shift (boing varies with letter height)


# ───────────────────────── synthesis ─────────────────────────
def _env(n: int, attack: float, decay: float, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return a * np.exp(-t / max(decay, 1e-4))


def _bp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(2, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def synth(name: str, semitones: float = 0.0) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(sum(map(ord, name)) * 7919))  # fixed per effect
    k = 2 ** (semitones / 12)
    if name == "whoosh":                       # 3 noise bands with staggered peaks = a sweep
        n = int(0.34 * SR)
        noise = rng.standard_normal(n)
        t = np.arange(n) / SR
        out = np.zeros(n)
        for lo, hi, pk in ((250, 700, 0.07), (700, 2000, 0.13), (2000, 5200, 0.20)):
            env = np.exp(-(((t - pk) / 0.07) ** 2))
            out += _bp(noise, lo, hi) * env
        return out * 0.9 * np.hanning(n) ** 0.3
    if name == "boing":                        # pitch-dropping sine with a wobble, soft
        n = int(0.45 * SR)
        t = np.arange(n) / SR
        f = 180 * k * (1 + 1.1 * np.exp(-t / 0.045))
        ph = 2 * np.pi * np.cumsum(f) / SR
        wob = 1 + 0.08 * np.sin(2 * np.pi * 14 * t) * np.exp(-t / 0.2)
        y = np.sin(ph) * wob + 0.25 * np.sin(2 * ph)
        return y * _env(n, 0.004, 0.11) * 0.8
    if name == "pop":
        n = int(0.16 * SR)
        t = np.arange(n) / SR
        f = 900 * k * np.exp(-t / 0.025) + 160
        y = np.sin(2 * np.pi * np.cumsum(f) / SR)
        y += 0.35 * _bp(rng.standard_normal(n), 1500, 6000) * np.exp(-t / 0.006)
        return y * _env(n, 0.0015, 0.035) * 0.9
    if name in ("sparkle", "confetti"):
        notes = [1046.5, 1318.5, 1568.0, 2093.0, 2637.0] if name == "sparkle" else \
                [784.0, 1046.5, 1318.5, 1568.0]
        n = int(0.9 * SR)
        out = np.zeros(n)
        for i, fr in enumerate(notes):
            s = int(i * 0.055 * SR)
            m = n - s
            t = np.arange(m) / SR
            out[s:] += (np.sin(2 * np.pi * fr * k * t) + 0.3 * np.sin(4 * np.pi * fr * k * t)) \
                * _env(m, 0.002, 0.16) * (0.7 / (1 + 0.15 * i))
        if name == "confetti":
            out[:int(0.12 * SR)] += _bp(rng.standard_normal(int(0.12 * SR)), 2000, 9000) \
                * _env(int(0.12 * SR), 0.001, 0.03) * 0.6
        return out * 0.6
    if name == "wipe":                         # rising whoosh for the shape-wipe
        n = int(0.22 * SR)
        t = np.arange(n) / SR
        noise = rng.standard_normal(n)
        y = _bp(noise, 600, 6000) * (t / t[-1]) ** 1.5 * np.hanning(n) ** 0.2
        return y * 0.9
    if name == "blip":
        n = int(0.03 * SR)
        t = np.arange(n) / SR
        return np.sin(2 * np.pi * 1250 * k * t) * np.hanning(n) * 0.7
    raise KeyError(name)


class SfxBank:
    """Resolves an SFX name → mono float32 array (kenney file if present, else synthesised)."""

    def __init__(self, folder: Path | None = None):
        self.folder = folder or ROOT / "assets/sfx/kenney"
        self.cache: dict[tuple[str, float], np.ndarray] = {}
        self.sources: dict[str, str] = {}

    def get(self, name: str, semitones: float = 0.0) -> np.ndarray:
        key = (name, round(semitones, 2))
        if key in self.cache:
            return self.cache[key]
        arr = self._file(name, semitones)
        if arr is None:
            arr = synth(name, semitones)
            self.sources[name] = "synth"
        peak = float(np.max(np.abs(arr))) or 1.0
        self.cache[key] = (arr / peak * 0.8).astype(np.float32)
        return self.cache[key]

    def _file(self, name: str, semitones: float) -> np.ndarray | None:
        hits = sorted(self.folder.glob(f"{name}*.wav")) + sorted(self.folder.glob(f"{name}*.ogg"))
        if not hits:
            return None
        import librosa
        y, _ = librosa.load(str(hits[0]), sr=SR, mono=True)
        if semitones:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=semitones)
        self.sources[name] = f"kenney:{hits[0].name}"
        return y


# ───────────────────────── vocals / mixing ─────────────────────────
def load_audio(path: str | Path, start_s: float = 0.0, dur_s: float | None = None) -> np.ndarray:
    """→ float32 (2, n) at 48 kHz."""
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=False, offset=start_s, duration=dur_s)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y.astype(np.float32)


def vocal_envelope(y: np.ndarray, fps: int, n_frames: int) -> np.ndarray:
    """Per-video-frame RMS of the 250 Hz–4 kHz band (a proxy for the vocal), normalised so the
    95th percentile is 1.0. Used by LipFlap (spec §5.2) until isolated TTS stems exist (M3)."""
    mono = y.mean(0) if y.ndim == 2 else y
    hop = SR // fps
    need = n_frames * hop
    if len(mono) < need:                              # pad: frames past the audio are silent
        mono = np.pad(mono, (0, need - len(mono)))
    band = _bp(mono, 250, 4000)
    env = np.sqrt((band[:need].reshape(n_frames, hop) ** 2).mean(1) + 1e-12)
    ref = float(np.percentile(env, 95))
    return np.clip(env / (ref if ref > 1e-9 else 1.0), 0, 2.0)


def mix(bed: np.ndarray | None, events: list[SfxEvent], duration_s: float, sfx: SfxBank,
        duck_spans: list[tuple[float, float]] | None = None, sfx_gain: float = 0.55,
        bed_gain: float = 0.9) -> np.ndarray:
    """Sum the bed and SFX → float32 (2, n). SFX are ducked −6 dB (smooth) under ``duck_spans``."""
    n = int(round(duration_s * SR))
    out = np.zeros((2, n), np.float32)
    if bed is not None:
        m = min(n, bed.shape[1])
        out[:, :m] += bed[:, :m] * bed_gain
    duck = np.ones(n, np.float32)
    for a, b in duck_spans or []:
        i0, i1 = max(int(a * SR), 0), min(int(b * SR), n)
        if i1 > i0:
            duck[i0:i1] = 0.5                     # −6 dB
    if duck_spans:                                # 15 ms smoothing so ducking never clicks
        k = int(0.015 * SR)
        padded = np.pad(duck, (k, k), mode="edge")        # zero padding would dip the first/last samples
        duck = np.convolve(padded, np.ones(k) / k, mode="same")[k:-k].astype(np.float32)
    layer = np.zeros(n, np.float32)
    for ev in sorted(events, key=lambda e: (e.t, e.name)):
        s = sfx.get(ev.name, ev.semitones)
        i0 = int(round(ev.t * SR))
        if i0 >= n or i0 + len(s) <= 0:
            continue
        a0, b0 = max(-i0, 0), min(len(s), n - i0)
        layer[i0 + a0:i0 + b0] += s[a0:b0] * ev.gain
    layer *= duck * sfx_gain
    out += layer[None, :]
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:                               # soft safety against clipping
        out *= 0.98 / peak
    return out


def write_wav(path: str | Path, y: np.ndarray) -> None:
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y.T, SR, subtype="PCM_16")
