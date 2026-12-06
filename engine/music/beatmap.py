"""BeatMap: the master clock (derived spec §14.2).

Real beat times (not a BPM grid). ``beat_pos(t)`` is the continuous beat index at absolute time t,
linearly interpolated between detected beats and extrapolated with the nearest inter-beat interval,
so every periodic motion built on it follows the song through tempo drift. Pure numpy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BeatMap:
    beats: np.ndarray                 # beat times (s), strictly increasing
    downbeat_phase: int               # beats[k] is a bar start when (k - phase) % 4 == 0
    duration: float
    beats_per_bar: int = 4

    def __post_init__(self) -> None:
        self.beats = np.asarray(self.beats, dtype=np.float64)
        if len(self.beats) < 2 or np.any(np.diff(self.beats) <= 0):
            raise ValueError("beats must be >= 2 strictly increasing times")
        self._idx = np.arange(len(self.beats), dtype=np.float64)
        self._ibi_first = float(self.beats[1] - self.beats[0])
        self._ibi_last = float(self.beats[-1] - self.beats[-2])

    # ── continuous beat position ─────────────────────────────────────────────
    def beat_pos(self, t):
        """Continuous beat index (float) at time(s) ``t``; beats[k] ↔ k."""
        t = np.asarray(t, dtype=np.float64)
        pos = np.interp(t, self.beats, self._idx)
        pos = np.where(t < self.beats[0], (t - self.beats[0]) / self._ibi_first, pos)
        pos = np.where(t > self.beats[-1], len(self.beats) - 1 + (t - self.beats[-1]) / self._ibi_last, pos)
        return pos if pos.ndim else float(pos)

    def time_of_beat(self, x):
        """Inverse of ``beat_pos``."""
        x = np.asarray(x, dtype=np.float64)
        n = len(self.beats)
        t = np.interp(x, self._idx, self.beats)
        t = np.where(x < 0, self.beats[0] + x * self._ibi_first, t)
        t = np.where(x > n - 1, self.beats[-1] + (x - (n - 1)) * self._ibi_last, t)
        return t if t.ndim else float(t)

    def phase(self, t):
        """Beat phase in [0, 1): 0 exactly on a beat."""
        p = self.beat_pos(t)
        return p - np.floor(p)

    def bar_pos(self, t):
        """Continuous bar index; 0.0 is the first downbeat (can be negative before it)."""
        return (self.beat_pos(t) - self.downbeat_phase) / self.beats_per_bar

    def bar_phase(self, t):
        p = self.bar_pos(t)
        return p - np.floor(p)

    def beat_in_bar(self, t):
        """0..3 (float): position inside the bar."""
        return self.bar_phase(t) * self.beats_per_bar

    # ── discrete helpers ─────────────────────────────────────────────────────
    @property
    def bar_starts(self) -> np.ndarray:
        return self.beats[self.downbeat_phase::self.beats_per_bar]

    @property
    def tempo_at(self):
        return lambda t: 60.0 / self.ibi_at(t)

    def ibi_at(self, t) -> float:
        k = int(np.clip(np.floor(self.beat_pos(t)), 0, len(self.beats) - 2))
        return float(self.beats[k + 1] - self.beats[k])

    def bar_seconds_at(self, t) -> float:
        return self.ibi_at(t) * self.beats_per_bar

    def next_downbeat(self, t: float) -> float:
        bs = self.bar_starts
        i = int(np.searchsorted(bs, t - 1e-9))
        if i < len(bs):
            return float(bs[i])
        return float(bs[-1] + (np.ceil((t - bs[-1]) / (self.bar_seconds_at(t))) * self.bar_seconds_at(t)))

    def nearest_beat(self, t: float) -> tuple[int, float]:
        k = int(np.argmin(np.abs(self.beats - t)))
        return k, float(self.beats[k])

    def bar_time(self, bar: float) -> float:
        """Time of (possibly fractional) bar index; bar 0 = first downbeat."""
        return self.time_of_beat(bar * self.beats_per_bar + self.downbeat_phase)

    @staticmethod
    def frame(t, fps: int = 30):
        """Absolute-time → frame number. The only place seconds become frames."""
        return np.rint(np.asarray(t) * fps).astype(np.int64) if np.ndim(t) else int(round(t * fps))

    def on_beat_frame_error(self, t: float, fps: int = 30) -> float:
        """Distance in frames from time t to the nearest beat of the *continuous* beat model (so beats that
        lie before the first / after the last detected beat — extrapolated — are judged fairly). QA gate."""
        pos = float(self.beat_pos(t))
        return abs(pos - round(pos)) * self.ibi_at(t) * fps
