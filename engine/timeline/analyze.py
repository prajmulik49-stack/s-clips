"""analyze-track: music file → timeline.json (spec §6.1).

Pipeline
1. librosa load, comb-filter tempo + drift (beats.py).
2. faster-whisper (small.en, word timestamps, cached on disk) — switchable off in config.yaml.
3. Parse "<letter> is for <word>" with rapidfuzz against catalog/words.yaml; enforce A→Z order per
   pass; the *word* decides the letter if ASR garbles it ("Z is for Apple" → A).
4. Snap each block start to the nearest musical onset; block end = next block's start.
5. Low confidence / no ASR → fixed 4-bar grid from the first downbeat, flagged needs_review.
   ``music/timeline.override.yaml`` always wins (hand-fixes per (letter, pass)).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from engine.config import ROOT, cfg
from engine.models import (
    LETTERS,
    Span,
    Timeline,
    TimelineBlock,
    TimelineSegment,
    WordsFile,
    load_words,
)
from engine.timeline.beats import estimate_tempo, snap_to_onset

LETTER_NAMES: dict[str, str] = {
    "a": "A", "ay": "A", "eh": "A", "b": "B", "bee": "B", "be": "B", "c": "C", "see": "C",
    "sea": "C", "cee": "C", "d": "D", "dee": "D", "e": "E", "ee": "E", "f": "F", "ef": "F",
    "eff": "F", "g": "G", "gee": "G", "jee": "G", "h": "H", "aitch": "H", "age": "H", "i": "I",
    "eye": "I", "aye": "I", "j": "J", "jay": "J", "k": "K", "kay": "K", "okay": "K", "l": "L",
    "el": "L", "ell": "L", "m": "M", "em": "M", "n": "N", "en": "N", "o": "O", "oh": "O",
    "p": "P", "pee": "P", "q": "Q", "cue": "Q", "queue": "Q", "r": "R", "are": "R", "ar": "R",
    "s": "S", "ess": "S", "es": "S", "t": "T", "tee": "T", "tea": "T", "u": "U", "you": "U",
    "v": "V", "vee": "V", "w": "W", "x": "X", "ex": "X", "y": "Y", "why": "Y", "wy": "Y",
    "z": "Z", "zee": "Z", "zed": "Z",
}


@dataclass
class Tok:
    text: str
    s: float
    e: float
    p: float


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


# ───────────────────────────── ASR (cached) ─────────────────────────────
def transcribe(audio: Path, model: str = "small.en", cache_dir: Path | None = None) -> list[Tok]:
    cache_dir = cache_dir or ROOT / "cache"
    cache_dir.mkdir(exist_ok=True)
    key = hashlib.sha256(
        f"{audio.name}:{audio.stat().st_size}:{model}".encode()).hexdigest()[:12]
    cp = cache_dir / f"whisper_{key}.json"
    if cp.exists():
        return [Tok(**d) for d in json.loads(cp.read_text("utf-8"))]
    from faster_whisper import WhisperModel  # heavy import, only when needed

    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=6)
    segs, _ = m.transcribe(str(audio), word_timestamps=True, language="en", beam_size=1,
                           vad_filter=False)
    toks = [Tok(w.word.strip(), round(w.start, 3), round(w.end, 3), round(w.probability, 3))
            for s in segs for w in (s.words or [])]
    cp.write_text(json.dumps([t.__dict__ for t in toks]), encoding="utf-8")
    return toks


# ───────────────────────────── lyric parsing ─────────────────────────────
@dataclass
class Match:
    letter: str
    word_id: str
    word: str
    i_letter: int          # token index of the letter token
    i_end: int             # last token index of the object word
    score: float           # 0..1
    letter_ok: bool


def _word_candidates(words: WordsFile):
    return [(w, _norm(w.word)) for w in words.words]


def find_blocks(toks: list[Tok], words: WordsFile) -> list[Match]:
    from rapidfuzz import fuzz

    cands = _word_candidates(words)
    norm = [_norm(t.text) for t in toks]
    out: list[Match] = []
    i = 0
    while i < len(toks) - 3:
        is_ok = fuzz.ratio(norm[i + 1], "is") >= 60 or norm[i + 1] in {"as", "his", "it"}
        for_ok = norm[i + 2] in {"for", "four", "4", "fore", "or"}
        if not (is_ok and for_ok):
            i += 1
            continue
        tok_letter = LETTER_NAMES.get(norm[i])
        best: Match | None = None
        for n in (1, 2):  # object word = 1 or 2 tokens ("x ray")
            if i + 3 + n > len(toks):
                continue
            spoken = "".join(norm[i + 3:i + 3 + n])
            if not spoken:
                continue
            for w, wn in cands:
                sc = fuzz.ratio(spoken, wn) / 100.0
                if tok_letter and w.letter != tok_letter:
                    sc *= 0.92  # mismatch with the sung letter: allowed (ASR) but penalised
                if best is None or sc > best.score:
                    best = Match(w.letter, w.id, w.word, i, i + 2 + n, sc,
                                 tok_letter == w.letter)
        if best and best.score >= 0.6:
            out.append(best)
            i = best.i_end + 1
        else:
            i += 1
    return out


def split_passes(matches: list[Match]) -> list[list[Match]]:
    """New pass whenever the letter index stops increasing (A→Z monotonic per pass)."""
    passes: list[list[Match]] = []
    for m in matches:
        li = LETTERS.index(m.letter)
        if not passes or li <= LETTERS.index(passes[-1][-1].letter):
            if passes and li == LETTERS.index(passes[-1][-1].letter):
                # same letter twice in a row = repeated line; keep the more confident one
                if m.score > passes[-1][-1].score:
                    passes[-1][-1] = m
                continue
            passes.append([])
        passes[-1].append(m)
    return passes


def find_abc_recital(toks: list[Tok], min_run: int = 10) -> tuple[float, float] | None:
    """Longest run of consecutive single-letter names ascending through the alphabet."""
    best: tuple[int, int] | None = None
    i = 0
    while i < len(toks):
        L = LETTER_NAMES.get(_norm(toks[i].text))
        if L:
            j, cur = i, LETTERS.index(L)
            while j + 1 < len(toks):
                nxt = LETTER_NAMES.get(_norm(toks[j + 1].text))
                if nxt and LETTERS.index(nxt) == cur + 1:
                    j += 1
                    cur += 1
                else:
                    break
            if j - i + 1 >= min_run and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j + 1
        else:
            i += 1
    return (toks[best[0]].s, toks[best[1]].e) if best else None


# ───────────────────────────── timeline assembly ─────────────────────────────
def build_timeline(audio: Path, words: WordsFile | None = None, use_whisper: bool | None = None,
                   override_path: Path | None = None) -> Timeline:
    import librosa

    c = cfg()
    words = words or load_words(ROOT / "catalog/words.yaml")
    use_whisper = c["ml"]["whisper"] if use_whisper is None else use_whisper
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    dur = len(y) / sr
    tempo = estimate_tempo(y, sr)
    bar = 4 * tempo.period
    notes = [f"tempo {tempo.bpm:.2f} BPM (comb coherence {tempo.coherence:.2f}); window tempi "
             f"{min(b for _, b in tempo.windows):.1f}–{max(b for _, b in tempo.windows):.1f} BPM"
             if tempo.windows else f"tempo {tempo.bpm:.2f} BPM"]
    if not tempo.stable:
        notes.append("tempo drifts >1.5 % across the song → blocks are placed by vocal onset "
                     "(seconds), not on a rigid bar grid")

    blocks: list[TimelineBlock] = []
    segments: list[TimelineSegment] = []
    toks: list[Tok] = []
    source = "grid"
    if use_whisper:
        try:
            toks = transcribe(audio, c.get("whisper_model", "small.en"))
        except Exception as e:  # noqa: BLE001 — offline / missing model → grid fallback
            notes.append(f"ASR unavailable ({type(e).__name__}); using fixed-grid fallback")
    if toks:
        passes = split_passes(find_blocks(toks, words))
        pass_lens = [len(p) for p in passes]
        notes.append(f"ASR matched blocks per pass: {pass_lens}")
        for pi, pm in enumerate(passes):
            starts = []
            for m in pm:
                t = snap_to_onset(toks[m.i_letter].s, tempo.oenv, tempo.times)
                starts.append(t)
            lens = np.diff(starts)
            typical = float(np.median(lens)) if len(lens) else 2 * bar
            for k, m in enumerate(pm):
                s = starts[k]
                e = starts[k + 1] if k + 1 < len(pm) else s + typical
                sfx_toks = _sfx_tokens(toks, m.i_end + 1, e)
                l1 = Span(start_s=toks[m.i_letter].s, end_s=toks[m.i_end].e)
                l2 = (Span(start_s=sfx_toks[0].s, end_s=sfx_toks[-1].e) if sfx_toks else None)
                local_bpm = 60.0 / ((e - s) / max(round((e - s) / bar * 4), 1))
                blocks.append(TimelineBlock(
                    letter=m.letter, word=m.word, pass_index=pi, start_s=round(s, 3),
                    end_s=round(e, 3), bar_start=int(round((s - starts[0]) / bar)),
                    bars=max(1, int(round((e - s) / bar))), local_bpm=round(local_bpm, 2),
                    l1_span=l1, l2_span=l2, sfx_words=[t.text for t in sfx_toks],
                    confidence=round(m.score * (1.0 if m.letter_ok else 0.85), 3),
                    source="whisper"))
        rec = find_abc_recital(toks)
        if rec:
            segments.append(TimelineSegment(kind="abc_recital", start_s=round(rec[0], 3),
                                            end_s=round(rec[1] + 0.5, 3)))
        source = "whisper"

    first_pass_ok = source == "whisper" and sum(b.pass_index == 0 for b in blocks) >= 20
    needs_review = False
    if not first_pass_ok:
        needs_review = True
        notes.append("low confidence → fixed 4-bar grid from the first strong downbeat; edit "
                     "music/timeline.override.yaml")
        blocks = _grid_blocks(words, tempo, dur)
    blocks, ov_notes = _apply_override(blocks, override_path or audio.parent / "timeline.override.yaml")
    notes += ov_notes
    counts = {p: sum(b.pass_index == p for b in blocks) for p in sorted({b.pass_index for b in blocks})}
    if any(n != 26 for n in counts.values()):
        needs_review = True
        notes.append(f"blocks per pass {counts} — expected 26 each; check "
                     f"{[LETTERS[i] for i in range(26) if any(b.letter == LETTERS[i] and b.pass_index == 0 for b in blocks) is False]}")
    first = min((b.start_s for b in blocks), default=0.0)
    if blocks and blocks[0].start_s > 2:
        segments.insert(0, TimelineSegment(kind="intro", start_s=0.0, end_s=blocks[0].start_s))
    return Timeline(
        mode="song", audio=str(audio.relative_to(ROOT)) if audio.is_relative_to(ROOT) else str(audio),
        fps=c["fps"], global_bpm=round(tempo.bpm, 3), tempo_stable=tempo.stable,
        tempo_by_window=tempo.windows, grid_bpm=c["bpm"], first_downbeat_s=round(first, 3),
        duration_s=round(dur, 3), n_bars=int(dur / bar),
        passes=len(counts) or 1, blocks=blocks, segments=sorted(segments, key=lambda s: s.start_s),
        needs_review=needs_review, notes=notes)


def _sfx_tokens(toks: list[Tok], start_idx: int, block_end: float) -> list[Tok]:
    """Words sung after the object word inside the same block ('Crunch Crunch')."""
    out = []
    for t in toks[start_idx:start_idx + 3]:
        if t.s >= block_end - 0.15 or LETTER_NAMES.get(_norm(t.text)) and len(_norm(t.text)) == 1:
            break
        out.append(t)
    return out


def _grid_blocks(words: WordsFile, tempo, dur: float) -> list[TimelineBlock]:
    bar = 4 * tempo.period
    t0 = tempo.t0
    blocks = []
    for i, L in enumerate(LETTERS):
        s = t0 + i * 4 * bar
        if s + 4 * bar > dur:
            break
        w = words.for_letter(L)[0]
        blocks.append(TimelineBlock(letter=L, word=w.word, start_s=round(s, 3),
                                    end_s=round(s + 4 * bar, 3), bar_start=i * 4, bars=4,
                                    local_bpm=round(tempo.bpm, 2), confidence=0.0, source="grid"))
    return blocks


def _apply_override(blocks: list[TimelineBlock], path: Path) -> tuple[list[TimelineBlock], list[str]]:
    if not path.exists():
        return blocks, []
    data = yaml.safe_load(path.read_text("utf-8")) or {}
    notes = []
    for ov in data.get("blocks", []):
        key = (ov["letter"].upper(), int(ov.get("pass", 0)))
        idx = next((i for i, b in enumerate(blocks) if (b.letter, b.pass_index) == key), None)
        base = blocks[idx] if idx is not None else None
        nb = TimelineBlock(
            letter=key[0], pass_index=key[1], word=ov.get("word", base.word if base else key[0]),
            start_s=ov["start_s"], end_s=ov["end_s"],
            bar_start=base.bar_start if base else 0, bars=ov.get("bars", base.bars if base else 2),
            local_bpm=base.local_bpm if base else 120.0, source="override", confidence=1.0)
        if idx is None:
            blocks.append(nb)
        else:
            blocks[idx] = nb
        notes.append(f"override applied: {key}")
    blocks.sort(key=lambda b: (b.pass_index, b.start_s))
    return blocks, notes


def write_timeline(tl: Timeline, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tl.model_dump_json(indent=1), encoding="utf-8")
