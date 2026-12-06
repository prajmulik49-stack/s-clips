"""Music analysis → MusicMap (derived spec §14). Never raises on a bad song: it falls back (§14.1).

Pipeline (all CPU, cached by file hash in ``.cache/<sha16>/``):
  load → onset envelope → beat track + refine to onset peaks → fill gaps → downbeat phase
  (lyric block starts if available, else bass/kick accents) → tempo curve + drift → 30 Hz energy &
  bass envelopes → kick/snare/other onsets → sections (intro/low/mid/high/outro) → faster-whisper
  words → letter/word blocks.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from engine.config import ROOT
from engine.music.beatmap import BeatMap

CACHE = ROOT / ".cache"
SR = 22050
HOP = 256
FPS_ENV = 30
SCHEMA = 3


class MusicError(Exception):
    """The song cannot be used (missing/undecodable/too short). The engine never invents music."""


@dataclass
class Section:
    kind: str            # intro | low | mid | high | outro
    start: float
    end: float


@dataclass
class MusicMap:
    path: str
    sha: str
    duration: float
    beatmap: BeatMap
    tempo_times: np.ndarray            # local tempo curve
    tempo_bpm: np.ndarray
    drift_pct: float
    energy: np.ndarray                 # 30 Hz, normalised (p95 = 1)
    bass: np.ndarray                   # 30 Hz low-band energy, normalised
    onsets: list[tuple[float, float, str]]     # (t, strength 0..1+, kick|snare|other)
    sections: list[Section]
    words: list[dict] = field(default_factory=list)          # [{w,s,e,p}]
    blocks: list = field(default_factory=list)               # TimelineBlock (letters/words)
    recital: tuple[float, float] | None = None
    fallbacks: list[str] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    synthetic: bool = False            # always False: the engine never generates music (kept for cache compat)
    audio_path: str = ""

    # convenience ------------------------------------------------------
    def energy_at(self, t):
        i = np.clip(np.asarray(t) * FPS_ENV, 0, len(self.energy) - 1)
        return np.interp(i, np.arange(len(self.energy)), self.energy)

    def singing_at(self, t: float) -> bool:
        """True while a word of the song is being sung (whisper word times, +80 ms tail)."""
        ws = getattr(self, "_sing_w", None)
        if ws is None:
            ws = (np.array([w["s"] for w in self.words], np.float64),
                  np.array([w["e"] for w in self.words], np.float64))
            self._sing_w = ws
        st, en = ws
        if not len(st):
            return False
        i = int(np.searchsorted(st, t, side="right")) - 1
        return i >= 0 and t <= en[i] + 0.08

    def sing_level(self, t: float) -> int:
        """Mouth shape for a character at time t: 0 smile, 1 small 'o', 2 wide open - flaps twice per beat while
        words are sung (falls back to the loud-part heuristic when the song has no word timings)."""
        ph = float(self.beatmap.phase(t))
        if self.words:
            if not self.singing_at(t):
                return 0
        elif not (float(self.energy_at(t)) > 0.75):
            return 0
        q = (ph * 2.0) % 1.0
        return 2 if q < 0.35 else 1 if q < 0.7 else 0

    def bass_at(self, t):
        i = np.clip(np.asarray(t) * FPS_ENV, 0, len(self.bass) - 1)
        return np.interp(i, np.arange(len(self.bass)), self.bass)

    def section_at(self, t: float) -> Section:
        for s in self.sections:
            if s.start <= t < s.end:
                return s
        return self.sections[-1]

    def onset_times(self, kind: str | None = None) -> np.ndarray:
        return np.array([o[0] for o in self.onsets if kind is None or o[2] == kind])

    @property
    def first_downbeat(self) -> float:
        return float(self.beatmap.bar_starts[0])


# ───────────────────────── helpers ─────────────────────────
def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _bandpass(y: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    if lo and hi:
        sos = signal.butter(4, [lo, hi], btype="band", fs=SR, output="sos")
    elif hi:
        sos = signal.butter(4, hi, btype="low", fs=SR, output="sos")
    else:
        sos = signal.butter(4, lo, btype="high", fs=SR, output="sos")
    return signal.sosfilt(sos, y)


def _env30(y: np.ndarray) -> np.ndarray:
    hop = SR // FPS_ENV
    n = len(y) // hop
    e = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    ref = float(np.percentile(e, 95)) or 1.0
    return (e / ref).astype(np.float32)


def _parabolic(env: np.ndarray, i: int) -> float:
    """Sub-frame peak position around index i."""
    if i <= 0 or i >= len(env) - 1:
        return float(i)
    a, b, c = env[i - 1], env[i], env[i + 1]
    d = a - 2 * b + c
    return float(i + (0.5 * (a - c) / d if d else 0.0))


# ───────────────────────── beats ─────────────────────────
def track_beats(y: np.ndarray, log=print) -> tuple[np.ndarray, float, str | None]:
    """→ (beat times, coherence, fallback-note). Refined onto onset-envelope peaks."""
    import librosa

    from engine.timeline.beats import estimate_tempo

    note = None
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    times = librosa.frames_to_time(np.arange(len(oenv)), sr=SR, hop_length=HOP)
    dur = len(y) / SR
    beats = np.array([])
    coherence = 0.0
    try:
        tempo = estimate_tempo(y, SR)
        coherence = tempo.coherence
        _, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP,
                                        start_bpm=tempo.bpm, tightness=120)
        beats = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
    except Exception as e:  # noqa: BLE001
        log(f"  ! beat tracker failed ({type(e).__name__})")
        tempo = None
    if len(beats) < 24 or coherence < 1.3:
        # fallback 1: constant-tempo comb grid, else 120 BPM from the first onset
        note = "fallback 1: weak beat tracking → constant-tempo grid"
        if tempo is not None and tempo.coherence >= 1.15:
            period, t0 = tempo.period, tempo.t0
        else:
            period = 0.5
            peaks, _ = signal.find_peaks(oenv, height=np.percentile(oenv, 90))
            t0 = float(times[peaks[0]]) if len(peaks) else 0.0
            note = "fallback 1: no pulse found → 120 BPM from the first onset"
        t0 = t0 % period
        beats = np.arange(t0, dur, period)
        return beats, coherence, note
    # refine: snap each beat to the strongest nearby onset peak (±45 ms), sub-frame accurate
    refined = []
    fr = float(HOP) / SR
    for b in beats:
        i = int(round(b / fr))
        lo, hi = max(i - 4, 0), min(i + 5, len(oenv))
        j = lo + int(np.argmax(oenv[lo:hi]))
        refined.append(_parabolic(oenv, j) * fr if oenv[j] > 0.2 * np.percentile(oenv, 95) else b)
    beats = np.array(sorted(set(np.round(refined, 4))))
    beats = _repair(beats)
    return beats, coherence, note


def _repair(beats: np.ndarray) -> np.ndarray:
    """Insert missing beats (gaps ≈ 2×IBI) and drop doubles (< 0.55×IBI) so the index == beat count."""
    out = [beats[0]]
    med = float(np.median(np.diff(beats)))
    for b in beats[1:]:
        gap = b - out[-1]
        local = med
        if gap < 0.55 * local:
            continue
        n = int(round(gap / local))
        if n >= 2 and abs(gap / n - local) < 0.25 * local:
            out.extend(out[-1] + gap / n * k for k in range(1, n))
        out.append(b)
    return np.array(out)


def tempo_curve(beats: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ibi = np.diff(beats)
    bpm = 60.0 / ibi
    k = min(9, len(bpm) // 2 * 2 - 1) or 1
    sm = ndimage.median_filter(bpm, size=k, mode="nearest")
    mid = (beats[:-1] + beats[1:]) / 2
    drift = float((np.percentile(sm, 95) - np.percentile(sm, 5)) / np.median(sm) * 100)
    return mid, sm, drift


# ───────────────────────── downbeats ─────────────────────────
def downbeat_phase(beats: np.ndarray, bass30: np.ndarray, block_starts: list[float]) -> tuple[int, float]:
    """Which beat index (mod 4) is beat 1. Lyric block starts vote first (they begin on a bar); else
    bass accents. Returns (phase, confidence 0..1)."""
    if len(block_starts) >= 8:
        votes = np.zeros(4)
        for t in block_starts:
            k = int(np.argmin(np.abs(beats - t)))
            votes[k % 4] += 1
        top = int(np.argmax(votes))
        if votes[top] >= 0.5 * votes.sum():
            return top, float(votes[top] / votes.sum())
    strength = np.interp(beats * FPS_ENV, np.arange(len(bass30)), bass30)
    sums = np.array([strength[p::4].sum() for p in range(4)])
    order = np.argsort(sums)[::-1]
    return int(order[0]), float((sums[order[0]] - sums[order[1]]) / max(sums[order[0]], 1e-9))


# ───────────────────────── onsets / sections ─────────────────────────
def classify_onsets(y: np.ndarray) -> list[tuple[float, float, str]]:
    import librosa

    low, mid, high = _bandpass(y, None, 150), _bandpass(y, 150, 2500), _bandpass(y, 2500, 9000)
    out: list[tuple[float, float, str]] = []
    envs = {}
    for name, sig in (("kick", low), ("snare", mid), ("other", high)):
        e = librosa.onset.onset_strength(y=sig.astype(np.float32), sr=SR, hop_length=HOP)
        envs[name] = e / (np.percentile(e, 95) + 1e-9)
    fr = HOP / SR
    for name, e in envs.items():
        thr = 0.9 if name != "other" else 1.0
        pk = signal.find_peaks(e, height=thr, distance=int(0.12 / fr))[0]
        out += [(float(i * fr), float(e[i]), name) for i in pk]
    out.sort()
    return out


def find_sections(energy: np.ndarray, bass: np.ndarray, beatmap: BeatMap, dur: float,
                  first_block: float | None, last_block_end: float | None) -> list[Section]:
    """Bar-level energy → low/mid/high; first stretch = intro, final stretch = outro."""
    bars = beatmap.bar_starts
    if len(bars) < 3:
        return [Section("mid", 0.0, dur)]
    edges = np.r_[0.0, bars, dur] if bars[0] > 0.5 else np.r_[bars, dur]
    vals = []
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        i0, i1 = int(a * FPS_ENV), max(int(b * FPS_ENV), int(a * FPS_ENV) + 1)
        vals.append(0.7 * float(energy[i0:i1].mean()) + 0.3 * float(bass[i0:i1].mean()))
    v = ndimage.median_filter(np.array(vals), size=3, mode="nearest")
    lo_t, hi_t = np.percentile(v, [35, 70])
    kinds = np.where(v < lo_t, 0, np.where(v < hi_t, 1, 2))
    names = ["low", "mid", "high"]
    secs: list[Section] = []
    for k, (a, b) in zip(kinds, zip(edges[:-1], edges[1:], strict=False), strict=False):
        nm = names[int(k)]
        if secs and secs[-1].kind == nm:
            secs[-1].end = float(b)
        else:
            secs.append(Section(nm, float(a), float(b)))
    # absorb runs shorter than 2 bars into the previous section
    min_len = 2 * beatmap.bar_seconds_at(dur / 2)
    merged: list[Section] = []
    for s in secs:
        if merged and (s.end - s.start) < min_len or merged and merged[-1].kind == s.kind:
            merged[-1].end = s.end
        else:
            merged.append(s)
    # intro / outro labels
    t_in = first_block if first_block is not None else min(4 * beatmap.bar_seconds_at(0.0), dur / 4)
    t_out = last_block_end if last_block_end is not None else max(dur - 4 * beatmap.bar_seconds_at(dur), dur * 0.8)
    final: list[Section] = []
    for s in merged:
        for kind, a, b in ((s.kind, s.start, s.end),):
            if b <= t_in:
                final.append(Section("intro", a, b))
            elif a < t_in < b:
                final += [Section("intro", a, t_in), Section(kind, t_in, b)]
            elif a >= t_out:
                final.append(Section("outro", a, b))
            elif a < t_out < b:
                final += [Section(kind, a, t_out), Section("outro", t_out, b)]
            else:
                final.append(Section(kind, a, b))
    out: list[Section] = []
    for s in final:
        if out and out[-1].kind == s.kind:
            out[-1].end = s.end
        else:
            out.append(s)
    return out or [Section("mid", 0.0, dur)]


def decode_audio(p: Path) -> np.ndarray:
    """Mono float32 at ``SR``. librosa first; when its backends cannot read the file (some Suno MP3s), ffmpeg decodes it through a pipe."""
    import librosa
    try:
        return librosa.load(str(p), sr=SR, mono=True)[0]
    except Exception:  # noqa: BLE001
        import subprocess

        from engine.compose.render import ffmpeg_exe
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
        y = np.frombuffer(r.stdout, np.float32).copy()
        if r.returncode != 0 or len(y) == 0:
            raise
        return y


# ───────────────────────── top level ─────────────────────────
def analyze_music(path: Path | str | None, use_whisper: bool = True, target_minutes: float | None = None,
                  cache: bool = True, log=print) -> MusicMap:
    """Analyse (or load from cache). Always returns a usable MusicMap."""
    import librosa

    from engine.models import load_words
    from engine.timeline.analyze import find_abc_recital, find_blocks, split_passes

    fallbacks: list[str] = []
    if path is None:
        raise MusicError("no music file given")
    p = Path(path)
    if not p.exists():
        raise MusicError(f"music file not found: {p}")
    sha = file_sha(p)
    cdir = CACHE / sha
    if cache and (cdir / "music.json").exists():
        try:
            return _load(cdir, p)
        except Exception as e:  # noqa: BLE001 - corrupt cache: recompute
            log(f"  ! cache unreadable ({type(e).__name__}); recomputing")
    try:
        y = decode_audio(p)
    except Exception as e:  # noqa: BLE001
        raise MusicError(f"cannot decode {p.name}: {type(e).__name__}") from e
    if len(y) / SR < 5:
        raise MusicError(f"{p.name} is shorter than 5 s")
    dur = len(y) / SR
    beats, coh, note = track_beats(y, log)
    if note:
        fallbacks.append(note)
        log(f"warning: {note}")
    e30, b30 = _env30(y), _env30(_bandpass(y, None, 150))
    onsets = classify_onsets(y)

    words, blocks, recital = [], [], None
    conf: dict = {"beat_coherence": round(coh, 3)}
    if use_whisper:
        try:
            from engine.timeline.analyze import transcribe
            toks = transcribe_cached(p, sha, transcribe)
            words = [t.__dict__ for t in toks]
            wf = load_words(ROOT / "catalog/words.yaml")
            passes = split_passes(find_blocks(toks, wf))
            from engine.models import Span, TimelineBlock
            for pi, pm in enumerate(passes):
                starts = [toks[m.i_letter].s for m in pm]
                typical = float(np.median(np.diff(starts))) if len(starts) > 1 else 4.0
                for k, m in enumerate(pm):
                    s = starts[k]
                    e = starts[k + 1] if k + 1 < len(pm) else s + typical
                    blocks.append(TimelineBlock(
                        letter=m.letter, word=m.word, pass_index=pi, start_s=round(s, 3), end_s=round(e, 3),
                        l1_span=Span(start_s=toks[m.i_letter].s, end_s=toks[m.i_end].e),
                        confidence=round(m.score * (1.0 if m.letter_ok else 0.85), 3), source="whisper"))
            recital = find_abc_recital(toks)
            conf["lyrics_blocks"] = len(blocks)
            conf["lyrics_mean_conf"] = round(float(np.mean([b.confidence for b in blocks])), 3) if blocks else 0.0
            if len({b.letter for b in blocks}) < 12:
                fallbacks.append("fallback 2: lyrics unusable → lyric-free bar-grid mode")
                log("warning: " + fallbacks[-1])
                blocks, recital = [], None
        except Exception as e:  # noqa: BLE001
            fallbacks.append(f"fallback 2: ASR unavailable ({type(e).__name__}) → lyric-free mode")
            log("warning: " + fallbacks[-1])
    phase, pconf = downbeat_phase(beats, b30, [b.start_s for b in blocks if b.pass_index == 0])
    conf["downbeat_confidence"] = round(pconf, 3)
    bm = BeatMap(beats, phase, dur)
    tt, tb, drift = tempo_curve(beats)
    first_blk = min((b.start_s for b in blocks), default=None)
    last_end = max((b.end_s for b in blocks), default=None)
    sections = find_sections(e30, b30, bm, dur, first_blk, last_end)
    mm = MusicMap(path=str(p) if p else "", sha=sha, duration=dur, beatmap=bm, tempo_times=tt, tempo_bpm=tb,
                  drift_pct=drift, energy=e30, bass=b30, onsets=onsets, sections=sections, words=words,
                  blocks=blocks, recital=recital, fallbacks=fallbacks, confidence=conf,
                  synthetic=False, audio_path=str(p))
    if cache:
        _save(mm, CACHE / sha)
    return mm


def transcribe_cached(p: Path, sha: str, transcribe_fn):
    """faster-whisper words, cached by *content hash* (falls back to the old name+size cache)."""
    from engine.timeline.analyze import Tok

    cdir = CACHE / sha
    cdir.mkdir(parents=True, exist_ok=True)
    cp = cdir / "whisper_small.en.json"
    if cp.exists():
        return [Tok(**d) for d in json.loads(cp.read_text("utf-8"))]
    old = ROOT / "cache" / ("whisper_" + hashlib.sha256(
        f"{p.name}:{p.stat().st_size}:small.en".encode()).hexdigest()[:12] + ".json")
    if old.exists():
        cp.write_text(old.read_text("utf-8"), encoding="utf-8")
        return [Tok(**d) for d in json.loads(cp.read_text("utf-8"))]
    toks = transcribe_fn(p, "small.en", cdir)
    cp.write_text(json.dumps([t.__dict__ for t in toks]), encoding="utf-8")
    return toks


def _save(mm: MusicMap, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "music.npz", beats=mm.beatmap.beats, tempo_times=mm.tempo_times,
                        tempo_bpm=mm.tempo_bpm, energy=mm.energy, bass=mm.bass,
                        onsets=np.array([(a, b) for a, b, _ in mm.onsets]),
                        onset_kind=np.array([k for _, _, k in mm.onsets]))
    meta = {"schema": SCHEMA, "sha": mm.sha, "duration": mm.duration, "phase": mm.beatmap.downbeat_phase,
            "drift_pct": mm.drift_pct, "sections": [s.__dict__ for s in mm.sections], "words": mm.words,
            "blocks": [b.model_dump() for b in mm.blocks], "recital": mm.recital,
            "fallbacks": mm.fallbacks, "confidence": mm.confidence, "synthetic": mm.synthetic}
    (d / "music.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "timeline.json").write_text(json.dumps({"blocks": meta["blocks"], "sections": meta["sections"],
                                                  "recital": meta["recital"]}, indent=1), encoding="utf-8")


def _load(d: Path, p: Path) -> MusicMap:
    from engine.models import TimelineBlock

    meta = json.loads((d / "music.json").read_text("utf-8"))
    if meta.get("schema") != SCHEMA:
        raise ValueError("schema changed")
    z = np.load(d / "music.npz", allow_pickle=False)
    bm = BeatMap(z["beats"], meta["phase"], meta["duration"])
    kinds = z["onset_kind"]
    return MusicMap(
        path=str(p), sha=meta["sha"], duration=meta["duration"], beatmap=bm, tempo_times=z["tempo_times"],
        tempo_bpm=z["tempo_bpm"], drift_pct=meta["drift_pct"], energy=z["energy"], bass=z["bass"],
        onsets=[(float(a), float(b), str(k)) for (a, b), k in zip(z["onsets"], kinds, strict=True)],
        sections=[Section(**s) for s in meta["sections"]], words=meta["words"],
        blocks=[TimelineBlock.model_validate(b) for b in meta["blocks"]],
        recital=tuple(meta["recital"]) if meta["recital"] else None, fallbacks=meta["fallbacks"],
        confidence=meta["confidence"], synthetic=meta["synthetic"], audio_path=str(p))


def summary(mm: MusicMap) -> str:
    bm = mm.beatmap
    tempo = 60.0 / float(np.median(np.diff(bm.beats)))
    lines = [f"song      {Path(mm.path).name}  {mm.duration:.1f}s  sha {mm.sha}",
             f"tempo     {tempo:.1f} BPM median, drift {mm.drift_pct:.1f}% "
             f"({mm.tempo_bpm.min():.0f}–{mm.tempo_bpm.max():.0f}), {len(bm.beats)} beats, "
             f"downbeat phase {bm.downbeat_phase} (conf {mm.confidence.get('downbeat_confidence', 0):.2f}), "
             f"first downbeat {mm.first_downbeat:.2f}s"]
    lines.append("sections  " + "  ".join(f"{s.kind}[{s.start:.1f}-{s.end:.1f}]" for s in mm.sections))
    kinds = {k: int(sum(1 for o in mm.onsets if o[2] == k)) for k in ("kick", "snare", "other")}
    lines.append(f"onsets    {kinds}")
    if mm.blocks:
        per = {}
        for b in mm.blocks:
            per.setdefault(b.pass_index, []).append(b)
        for pi, bl in per.items():
            lines.append(f"lyrics    pass {pi}: {len(bl)} blocks "
                         f"{''.join(b.letter for b in bl)}  mean conf {np.mean([b.confidence for b in bl]):.2f}")
        lines.append("words     " + ", ".join(f"{b.letter}={b.word}" for b in mm.blocks if b.pass_index == 0))
        if mm.recital:
            lines.append(f"recital   A–Z names {mm.recital[0]:.1f}–{mm.recital[1]:.1f}s")
    else:
        lines.append("lyrics    none matched")
    if mm.fallbacks:
        lines.append("fallbacks " + "; ".join(mm.fallbacks))
    return "\n".join(lines)
