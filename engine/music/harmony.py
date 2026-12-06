"""Harmony + groove analysis of a song's stems (for the re-arranger).

From the Demucs stems of a song: a beat grid refined against the original drum stem, bar phase (where beat 1 is), the
key, one chord per beat (24 major / minor triads, Viterbi-smoothed so chords change on strong beats), the bass
pitch class
and the vocal activity / pitch-class profile per beat (used by the clash check). Cached as JSON next to the stems.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

AN_SR = 22050
HOP = 256
PC = 12
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl-Kessler key profiles
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Harmony:
    beats: list[float]              # refined beat times (s)
    bar_phase: int                  # beats[k] starts a bar when (k - bar_phase) % 4 == 0
    key_pc: int
    key_mode: str                   # maj | min
    chords: list[list]              # per beat: [root_pc, "maj"|"min"] or [-1, "N"]
    bass_pc: list[int]              # per beat, -1 = no clear bass note
    vocal_on: list[float]           # per beat vocal RMS (normalised, p95 = 1)
    vocal_pc: list[list[float]]     # per beat vocal chroma (12)
    chord_conf: float               # mean template fit (0..1)
    duration: float

    def save(self, p: Path) -> None:
        p.write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def load(cls, p: Path) -> Harmony:
        return cls(**json.loads(p.read_text(encoding="utf-8")))

    def chord_name(self, k: int) -> str:
        r, q = self.chords[k]
        return "N" if r < 0 else NAMES[r] + ("m" if q == "min" else "")


def _load_mono(p: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(p), sr=AN_SR, mono=True)
    return y.astype(np.float32)


def _beat_sync(feat: np.ndarray, frames: np.ndarray, agg=np.median) -> np.ndarray:
    """feat (d, T) -> (n_beats, d): aggregate between consecutive beat frames."""
    out = []
    edges = list(frames) + [feat.shape[1]]
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(b, a + 1)
        out.append(agg(feat[:, a:b], axis=1))
    return np.array(out)


FINE_HOP = 128
ENV_MS = 1000                      # peak-envelope resolution: one value per millisecond (block = sr // ENV_MS samples)


def peak_env(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """~1 ms absolute-peak envelope and its exact rate (values per second)."""
    blk = max(1, sr // ENV_MS)
    a = np.abs(np.asarray(y, np.float64))
    n = len(a) // blk
    return a[: n * blk].reshape(n, blk).max(axis=1), sr / blk


def transient_start(e: np.ndarray, rate: float, t: float, before: float = 0.03, after: float = 0.045) -> float:
    """Start of the drum hit near time t: first envelope value above floor + 25 % of (peak - floor), where the floor is
    the median level 30-60 ms before t. NaN when there is no clear hit (no drums, or a continuous wash)."""
    c = int(round(t * rate))
    a0, a1 = c - int(2 * before * rate), c - int(before * rate)
    lo, hi = c - int(before * rate), c + int(after * rate)
    if a0 < 0 or hi > len(e):
        return float("nan")
    fl = float(np.median(e[a0:a1]))
    w = e[lo:hi]
    pk = float(w.max())
    if pk < 4 * fl + 1e-4:
        return float("nan")
    j = int(np.argmax(w > fl + 0.25 * (pk - fl)))
    return (lo + j) / rate


def refine_beats(beats: np.ndarray, drums: np.ndarray) -> np.ndarray:
    """Beat grid for the arrangement: tracked on the isolated drum stem (far cleaner than the full mix), each beat then
    snapped to its drum onset peak within ±30 ms (where the drums play); beats without a clear hit are interpolated
    between their snapped neighbours. Falls back to the given beats when the drum stem is near silent."""
    import librosa
    env = librosa.onset.onset_strength(y=drums, sr=AN_SR, hop_length=FINE_HOP)
    if float(np.sqrt(np.mean(drums ** 2))) < 1e-3 or len(beats) < 8:
        return np.asarray(beats, float)
    bpm0 = 60.0 / float(np.median(np.diff(beats)))
    _, bt = librosa.beat.beat_track(onset_envelope=env, sr=AN_SR, hop_length=FINE_HOP, start_bpm=bpm0, tightness=400,
                                    units="time")
    if len(bt) < 0.8 * len(beats):
        bt = np.asarray(beats, float)
    fps = AN_SR / FINE_HOP
    ft = np.arange(len(env)) / fps
    thr = np.percentile(env, 70)
    snapped = np.full(len(bt), np.nan)
    for i, b in enumerate(bt):
        m = (ft > b - 0.03) & (ft < b + 0.03)
        if m.any() and env[m].max() > thr:
            j = np.flatnonzero(m)[np.argmax(env[m])]
            # parabolic interpolation of the peak for sub-hop precision
            if 0 < j < len(env) - 1:
                a, c, d = env[j - 1], env[j], env[j + 1]
                den = a - 2 * c + d
                snapped[i] = (j + (0.5 * (a - d) / den if den else 0.0)) / fps
            else:
                snapped[i] = ft[j]
    # onset-strength peaks are not where a hit starts: move each beat to the physical transient start of the drum stem
    # (first rise above the local noise floor), then smooth the per-beat corrections so single odd hits cannot jitter
    e1, rate = peak_env(drums, AN_SR)
    corr = np.array([transient_start(e1, rate, t) for t in np.where(np.isnan(snapped), bt, snapped)])
    base = np.where(np.isnan(snapped), bt, snapped)
    dc = corr - base
    good = ~np.isnan(dc)
    if good.sum() >= 8:
        from scipy.ndimage import median_filter
        k = np.arange(len(dc))
        dc_s = median_filter(np.interp(k, k[good], dc[good]), size=9, mode="nearest")
        snapped = base + dc_s
    ok = ~np.isnan(snapped)
    if ok.sum() >= 2:
        k = np.arange(len(bt))
        nb = np.interp(k, k[ok], snapped[ok])
        # outside the first/last snapped beat keep the tracker's spacing
        nb[: np.argmax(ok)] = bt[: np.argmax(ok)] - bt[np.argmax(ok)] + nb[np.argmax(ok)]
        last = len(ok) - 1 - np.argmax(ok[::-1])
        nb[last + 1:] = bt[last + 1:] - bt[last] + nb[last]
    else:
        nb = bt
    return np.maximum.accumulate(nb + np.arange(len(nb)) * 1e-6)


def backbeat_parity(beats: np.ndarray, drums: np.ndarray) -> tuple[int | None, float]:
    """Snare (1.5-6 kHz) on beats 2 and 4, kick (<100 Hz) on 1 and 3: returns the parity of bar-start beats
    (k % 2 of beat 1) and a confidence, or (None, conf) when the drums do not say."""
    from scipy import signal
    sos_s = signal.butter(2, [1500, 6000], "bandpass", fs=AN_SR, output="sos")
    sos_k = signal.butter(2, 100, "lowpass", fs=AN_SR, output="sos")
    sn, kk = np.abs(signal.sosfilt(sos_s, drums)), np.abs(signal.sosfilt(sos_k, drums))
    win = int(0.05 * AN_SR)

    def at(x):
        return np.array([float(x[int(t * AN_SR):int(t * AN_SR) + win].mean()) if int(t * AN_SR) < len(x) else 0.0
                         for t in beats])
    S, K = at(sn), at(kk)
    par = np.arange(len(beats)) % 2
    # score for "bar starts on even beats": kick on even, snare on odd
    sc = ((S[par == 1].mean() - S[par == 0].mean()) / (S.mean() + 1e-9)
          + (K[par == 0].mean() - K[par == 1].mean()) / (K.mean() + 1e-9))
    conf = float(abs(sc))
    if conf < 0.15:
        return None, conf
    return (0 if sc > 0 else 1), conf


def bar_phase(beats: np.ndarray, drums: np.ndarray, chroma: np.ndarray, bass: np.ndarray, key_pc: int, key_mode: str,
              prior: int) -> tuple[int, str]:
    """Drums decide the parity of beat 1; chord changes (which cluster on bar starts) decide between the two phases of
    that parity. Falls back to the analysis' downbeat phase."""
    par, pconf = backbeat_parity(beats, drums)
    cands = [p for p in range(4) if par is None or p % 2 == par]
    votes = {}
    for p in cands:
        ch, _ = chords_viterbi(chroma, bass, p, key_pc, key_mode, uniform=True)
        chg = [i for i in range(1, len(ch)) if ch[i] != ch[i - 1]]
        votes[p] = sum(1 for i in chg if (i - p) % 4 == 0)
    best = max(cands, key=lambda p: (votes[p], p == prior % 4))
    return best, f"drum parity {par} (conf {pconf:.2f}), chord-change votes {votes}"


def estimate_key(chroma_sum: np.ndarray) -> tuple[int, str]:
    best = (-2.0, 0, "maj")
    for r in range(PC):
        for mode, prof in (("maj", KK_MAJ), ("min", KK_MIN)):
            c = float(np.corrcoef(np.roll(prof, r), chroma_sum)[0, 1])
            if c > best[0]:
                best = (c, r, mode)
    return best[1], best[2]


def _templates() -> tuple[np.ndarray, list[tuple[int, str]]]:
    T, lab = [], []
    for r in range(PC):
        for q, iv in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
            t = np.zeros(PC)
            t[[(r + i) % PC for i in iv]] = 1.0
            t[r] += 0.3                                   # root emphasis
            T.append(t / np.linalg.norm(t))
            lab.append((r, q))
    return np.array(T), lab


def chords_viterbi(chroma: np.ndarray, bass: np.ndarray, bar_phase: int, key_pc: int, key_mode: str,
                   uniform: bool = False) -> tuple[list[tuple[int, str]], float]:
    """chroma, bass: (n_beats, 12). Changes are cheap on a bar start, moderate on beat 3, expensive elsewhere;
    diatonic chords of the key get a small prior."""
    T, lab = _templates()
    cn = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    bn = bass / (bass.max(axis=1, keepdims=True) + 1e-9)
    em = cn @ T.T                                                       # (n, 24) cosine
    em += 0.35 * np.array([[bn[i, r] for r, _ in lab] for i in range(len(bn))])
    scale = [0, 2, 4, 5, 7, 9, 11] if key_mode == "maj" else [0, 2, 3, 5, 7, 8, 10]
    dia_maj = {(key_pc + s) % PC for s in (scale[0], scale[3], scale[4])} if key_mode == "maj" else \
        {(key_pc + s) % PC for s in (scale[2], scale[5], scale[6])}
    dia_min = {(key_pc + s) % PC for s in (scale[1], scale[2], scale[5])} if key_mode == "maj" else \
        {(key_pc + s) % PC for s in (scale[0], scale[3], scale[4])}
    prior = np.array([0.08 if (q == "maj" and r in dia_maj) or (q == "min" and r in dia_min) else 0.0 for r, q in lab])
    em += prior
    n, m = em.shape
    cost_change = np.array([0.05 if (k - bar_phase) % 4 == 0 else 0.25 if (k - bar_phase) % 4 == 2 else 0.6
                            for k in range(n)])
    if uniform:
        cost_change[:] = 0.25
    dp = em[0].copy()
    bp = np.zeros((n, m), dtype=np.int32)
    for k in range(1, n):
        best_prev = int(np.argmax(dp))
        stay = dp
        move = dp[best_prev] - cost_change[k]
        choose_stay = stay >= move
        bp[k] = np.where(choose_stay, np.arange(m), best_prev)
        dp = np.where(choose_stay, stay, move) + em[k]
    path = [int(np.argmax(dp))]
    for k in range(n - 1, 0, -1):
        path.append(int(bp[k, path[-1]]))
    path = path[::-1]
    fit = float(np.mean([em[k, path[k]] - prior[path[k]] for k in range(n)]))
    return [lab[i] for i in path], fit


def analyse_harmony(stems: Path, beats: np.ndarray, downbeat_phase: int, cache: bool = True, log=print) -> Harmony:
    import librosa
    cp = stems / "harmony.json"
    if cache and cp.exists():
        return Harmony.load(cp)
    drums = _load_mono(stems / "drums.wav")
    bass = _load_mono(stems / "bass.wav")
    other = _load_mono(stems / "other.wav")
    voc = _load_mono(stems / "vocals.wav")
    dur = len(voc) / AN_SR
    rb = refine_beats(np.asarray(beats, float), drums)
    frames = librosa.time_to_frames(rb, sr=AN_SR, hop_length=HOP)
    harm = other + bass
    ch = librosa.feature.chroma_cqt(y=harm, sr=AN_SR, hop_length=HOP, bins_per_octave=36)
    bch = librosa.feature.chroma_cqt(y=bass, sr=AN_SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_octaves=4,
                                     bins_per_octave=36)
    vch = librosa.feature.chroma_cqt(y=voc, sr=AN_SR, hop_length=HOP, bins_per_octave=36)
    C, B, V = _beat_sync(ch, frames), _beat_sync(bch, frames, np.mean), _beat_sync(vch, frames, np.mean)
    key_pc, key_mode = estimate_key(C.sum(axis=0))
    phase, why = bar_phase(rb, drums, C, B, key_pc, key_mode, downbeat_phase)
    log(f"  harmony: {len(rb)} beats, bar phase {phase} ({why})")
    chords, fit = chords_viterbi(C, B, phase, key_pc, key_mode)
    brms = librosa.feature.rms(y=bass, hop_length=HOP)[0]
    b_on = _beat_sync(brms[None, :], frames, np.mean)[:, 0]
    bass_pc = [int(np.argmax(B[k])) if b_on[k] > 0.15 * np.percentile(b_on, 95) else -1 for k in range(len(rb))]
    vr = librosa.feature.rms(y=voc, hop_length=HOP)[0]
    von = _beat_sync(vr[None, :], frames, np.mean)[:, 0]
    von = von / max(np.percentile(von, 95), 1e-9)
    h = Harmony(beats=[round(float(b), 5) for b in rb], bar_phase=int(phase), key_pc=key_pc, key_mode=key_mode,
                chords=[[int(r), q] for r, q in chords], bass_pc=bass_pc, vocal_on=[round(float(v), 4) for v in von],
                vocal_pc=[[round(float(x), 4) for x in row] for row in V], chord_conf=round(fit, 3), duration=dur)
    h.save(cp)
    log(f"  harmony: key {NAMES[key_pc]} {key_mode}, chord fit {fit:.2f}, "
        f"{len(set(map(tuple, h.chords)))} distinct chords")
    return h
