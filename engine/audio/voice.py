"""Voice lines for the show (derived spec §15.3/15.5): intro pool (>=12), outro pool (>=6).

Backend order (all CPU, offline): user wavs ``assets/voice/intro_*.wav`` / ``outro_*.wav`` ->
Kokoro-82M (spec §12.3) -> Windows SAPI (OS voices) -> silence. Every synthesis is cached on disk by
(text, voice, speed); a failure never raises — it degrades to the next backend and prints one warning.
``fit_to_bar`` time-stretches a line so it occupies EXACTLY one bar (sample-exact at 48 kHz).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.config import ROOT

SR = 48000
CACHE = ROOT / ".cache" / "tts"
VOICE_DIR = ROOT / "assets" / "voice"
KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah"]      # bright, child-friendly female voices

INTRO_LINES = [
    "Let's learn A B C D!", "Hello friends! Let's sing the alphabet!", "Time to learn the A B C!",
    "Come on, sing along with me!", "Ready to learn our letters?", "Let's dance and learn the A B C!",
    "Hi everybody! Let's learn A B C D!", "Get ready to sing and dance!", "Who wants to learn letters? Let's go!",
    "A B C D, come and play with me!", "Wiggle, giggle, and learn the A B C!", "Let's learn our A B C's together!",
    "Welcome! Today we learn the alphabet!",
]
OUTRO_LINES = [
    "Goodbye friends! See you next time!", "Great job! Bye bye!", "You did it! Come back soon!",
    "Thanks for singing with us! Bye!", "That was fun! See you soon!", "Hooray! Goodbye everyone!",
    "Bye bye, little learners!",
]


@dataclass
class Line:
    text: str
    audio: np.ndarray            # float32 mono @ 48 kHz, exactly one bar long
    last_word_frac: float        # when the last word starts, as a fraction of the bar (0..1)
    source: str                  # user | kokoro | sapi | silence


# ───────────────────────── synthesis backends ─────────────────────────
_PIPE = None


def _kokoro(text: str, voice: str, speed: float) -> np.ndarray | None:
    global _PIPE
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")           # the model is already cached; never phone home
        from kokoro import KPipeline
        if _PIPE is None:
            _PIPE = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        chunks = [np.asarray(a, dtype=np.float32) for _, _, a in _PIPE(text, voice=voice, speed=speed)]
        if not chunks:
            return None
        import librosa
        return librosa.resample(np.concatenate(chunks), orig_sr=24000, target_sr=SR)
    except Exception:  # noqa: BLE001
        return None


def _sapi(text: str) -> np.ndarray | None:
    """Windows System.Speech (offline OS voice) as a fallback."""
    try:
        import librosa
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "s.wav"
            ps = ("Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  "try{$s.SelectVoice('Microsoft Zira Desktop')}catch{};$s.Rate=1;"
                  f"$s.SetOutputToWaveFile('{wav}');$s.Speak('{text.replace(chr(39), '')}');$s.Dispose()")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True, timeout=60)
            y, _ = librosa.load(str(wav), sr=SR, mono=True)
            return y.astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def synthesize(text: str, voice: str = "af_heart", speed: float = 1.0, log=print) -> tuple[np.ndarray, str]:
    """-> (mono float32 @48k, backend). Cached; never raises."""
    key = hashlib.sha256(f"{text}|{voice}|{speed}".encode()).hexdigest()[:20]
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{key}.npy"
    if cp.exists():
        return np.load(cp), "kokoro"
    y = _kokoro(text, voice, speed)
    src = "kokoro"
    if y is None:
        log("warning: Kokoro unavailable -> using the Windows system voice for narration")
        y, src = _sapi(text), "sapi"
    if y is None or len(y) < SR // 10:
        log("warning: no TTS backend worked -> silent narration line")
        return np.zeros(SR, np.float32), "silence"
    np.save(cp, y.astype(np.float32))
    return y.astype(np.float32), src


# ───────────────────────── fitting to a bar ─────────────────────────
def trim_silence(y: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    idx = np.where(np.abs(y) > thresh * max(float(np.abs(y).max()), 1e-6))[0]
    return y[idx[0]: idx[-1] + 1] if len(idx) else y


def last_word_start(y: np.ndarray, sr: int = SR) -> float:
    """Fraction (0..1) of the voiced clip at which the last word starts: the last pause > 70 ms in the
    energy envelope; falls back to 72 % of the line."""
    win = int(0.01 * sr)
    n = len(y) // win
    if n < 10:
        return 0.72
    env = np.sqrt((y[: n * win].reshape(n, win) ** 2).mean(1))
    quiet = env < 0.08 * env.max()
    run, best = 0, None
    for i in range(n - 1, 0, -1):
        if quiet[i]:
            run += 1
        else:
            if run >= 7:
                best = i + run                         # first voiced frame after the pause
                break
            run = 0
    return float(best / n) if best else 0.72


def fit_to_bar(y: np.ndarray, bar_seconds: float, tail: float = 0.08) -> tuple[np.ndarray, float]:
    """Time-stretch so the spoken part fills (1 - tail) of exactly one bar; sample-exact length."""
    import librosa

    y = trim_silence(y)
    n_bar = int(round(bar_seconds * SR))
    target = max(int(n_bar * (1.0 - tail)), 1)
    frac_last = last_word_start(y)
    rate = len(y) / target
    rate = float(np.clip(rate, 0.6, 1.9))               # never turn speech into mush
    z = librosa.effects.time_stretch(y, rate=rate) if abs(rate - 1.0) > 0.02 else y
    z = z[:target] if len(z) > target else z
    out = np.zeros(n_bar, np.float32)
    start = max(0, target - len(z))                      # if we under-fill, speak late so the line ends together
    out[start:start + len(z)] = z
    last_frac = (start + frac_last * len(z)) / n_bar
    peak = float(np.abs(out).max())
    if peak > 0:
        out *= 0.8 / peak
    return out.astype(np.float32), float(last_frac)


# Narration is OFF by default: the video carries only the user's song (no sound is added by the engine).
# Set ABC_VOICE=1 to bring back the spoken intro/outro lines.
ENABLED = os.environ.get("ABC_VOICE", "0") == "1"
SILENT_FRAC = 0.72            # where the (silent) line "ends" inside its bar: keeps the freeze/hold timing stable


def pick_line(rng: np.random.Generator, kind: str, bar_seconds: float, log=print) -> Line:
    """kind = 'intro' | 'outro'. User wavs win; else TTS from the pool (rng picks line + voice).
    With narration off the same random draws are made (so plans stay identical) but nothing is synthesised."""
    pool = INTRO_LINES if kind == "intro" else OUTRO_LINES
    text = pool[int(rng.integers(0, len(pool)))]
    voice = KOKORO_VOICES[int(rng.integers(0, len(KOKORO_VOICES)))]
    if not ENABLED:
        return Line(text, np.zeros(0, np.float32), SILENT_FRAC, "off")
    user = sorted(VOICE_DIR.glob(f"{kind}_*.wav")) if VOICE_DIR.exists() else []
    if user:
        import librosa
        f = user[int(rng.integers(0, len(user)))]
        y, _ = librosa.load(str(f), sr=SR, mono=True)
        a, frac = fit_to_bar(y.astype(np.float32), bar_seconds)
        return Line(f.stem, a, frac, "user")
    y, src = synthesize(text, voice, 1.0, log)
    a, frac = fit_to_bar(y, bar_seconds)
    return Line(text, a, frac, src)


# ───────────────────────── ducking mix ─────────────────────────
def duck_envelope(n: int, spans: list[tuple[float, float]], db: float = -5.0, fade_s: float = 0.12) -> np.ndarray:
    """Gain curve for the song: ``db`` under each span (seconds), smooth ramps in/out."""
    g = np.ones(n, np.float32)
    k = 10 ** (db / 20.0)
    for a, b in spans:
        i0, i1 = max(int(a * SR), 0), min(int(b * SR), n)
        if i1 > i0:
            g[i0:i1] = k
    w = max(int(fade_s * SR), 1)
    padded = np.pad(g, (w, w), mode="edge")               # zero-padding would dip the song's first/last 60 ms
    sm = np.convolve(padded, np.ones(w, np.float32) / w, mode="same")[w:-w]
    return sm.astype(np.float32)
