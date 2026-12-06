"""Per-video re-arrangement for ``abc make``: the song's own vocal over a backing track no earlier video of this
song (or, secondarily, of any song) has used.

1. stems + harmony of the song (Demucs once per song, persistent in ``music_stems/``);
2. ``CANDIDATES`` arrangement plans (categorical choices only, milliseconds each) from seeds derived from the
   video seed;
   pick the plan farthest from the arrangements already used (maximin, weighted Hamming distance on the descriptor);
3. render it and run the audio quality gates (``arrange_qa``); on a failure try the next-best plan;
   if ``MAX_TRIES`` plans fail, fall back to the original song (and say so);
4. hand back the WAV + a beat map snapped to the new drums, so every visual hit lands on the new beat.
The choice is recorded in the registry only after the whole video passed QA (``commit``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.audio import dsp
from engine.core.hashing import stable_int
from engine.core.variation import ParamLog
from engine.music.analysis import file_sha
from engine.music.arrange_qa import check
from engine.music.harmony import Harmony
from engine.music.stems import ensure_stems

CANDIDATES = 32
MAX_TRIES = 3
SONG_HISTORY = 300
GLOBAL_HISTORY = 60
# how much each descriptor field matters when telling two arrangements apart (what a listener notices first)
WEIGHTS = {"groove": 3.0, "comp": 2.5, "bass": 1.5, "bed": 1.2, "sparkle": 0.8, "hats": 0.6, "perc": 0.5,
           "fill": 0.4, "intro": 0.6, "cycle": 0.3}


def _fields(d: dict) -> dict:
    """Descriptor -> comparable fields (the comp instrument and its rhythm count separately)."""
    comp = str(d.get("comp", ""))
    inst, _, rest = comp.partition("/")
    f = {k: d.get(k) for k in WEIGHTS if k not in ("comp",)}
    f["comp"] = inst
    f["comp_rhythm"] = rest
    return f


def distance(a: dict, b: dict) -> float:
    fa, fb = _fields(a), _fields(b)
    w = dict(WEIGHTS, comp_rhythm=1.0)
    return sum(wt for k, wt in w.items() if fa.get(k) != fb.get(k)) / sum(w.values())


def choose_plan(cands: list[tuple[int, dict]], song_hist: list[dict], all_hist: list[dict]
                ) -> list[tuple[int, dict, float]]:
    """Candidates ranked by (min distance to this song's earlier arrangements, then mean distance to recent ones)."""
    out = []
    for s, d in cands:
        dmin = min((distance(d, h) for h in song_hist), default=1.0)
        dmean = float(np.mean([distance(d, h) for h in all_hist])) if all_hist else 1.0
        out.append((s, d, dmin, dmean))
    out.sort(key=lambda x: (-x[2], -x[3]))
    return [(s, d, dmin) for s, d, dmin, _ in out]


@dataclass
class Rearranged:
    ok: bool
    wav: Path | None = None
    seed: int = 0
    descriptor: dict = field(default_factory=dict)
    qa: dict = field(default_factory=dict)
    novelty: float = 0.0                 # min distance to this song's earlier arrangements (0..1)
    beats: list[float] = field(default_factory=list)
    bar_phase: int = 0
    tries: list = field(default_factory=list)
    log: ParamLog | None = None
    song_sha: str = ""
    seconds: float = 0.0


def rearrange(song: Path, video_seed: int, store, work: Path, log=print) -> Rearranged:
    """Runs in a child process (spawned once per video): the audio buffers (~1-1.5 GB while mixing) are released before
    the video render starts, so ``abc make``'s peak memory stays where it was."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    sha = file_sha(song)
    args = (str(song), int(video_seed), store.arrangements(sha, SONG_HISTORY), store.arrangements(None, GLOBAL_HISTORY),
            str(work))
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        r, lines = ex.submit(_rearrange_worker, *args).result()
    for ln in lines:
        log(ln)
    return r


def _rearrange_worker(song: str, video_seed: int, song_hist: list, all_hist: list, work: str
                      ) -> tuple[Rearranged, list[str]]:
    import time
    import warnings
    warnings.filterwarnings("ignore")
    from engine.creative.arrange import arrange
    lines: list[str] = []
    t0 = time.time()
    song_p, work_p = Path(song), Path(work)
    d = ensure_stems(song_p, log=lines.append)
    h = Harmony.load(d / "harmony.json")
    seeds = [stable_int(f"arrange/{video_seed}/{i}", 31) for i in range(CANDIDATES)]
    cands = [(s, arrange(d, h, s, plan_only=True, say=lambda *a: None).descriptor) for s in seeds]
    ranked = choose_plan(cands, song_hist, all_hist)
    r = Rearranged(False, song_sha=file_sha(song_p), beats=list(h.beats), bar_phase=h.bar_phase)
    for s, desc, nov in ranked[:MAX_TRIES]:
        plog = ParamLog()
        a = arrange(d, h, s, log=plog, say=lambda *x: None)
        q = check(a, d, h)
        r.tries.append({"seed": s, "descriptor": desc, "ok": q["ok"],
                        "failed": [k for k, v in q["pass"].items() if not v]})
        verdict = "PASS" if q["ok"] else "FAIL " + ",".join(r.tries[-1]["failed"])
        lines.append(f"[make] arrangement {desc.get('groove')} / {desc.get('comp')} / {desc.get('bass')} / bed "
                     f"{desc.get('bed')}  novelty {nov:.2f}  QA {verdict}")
        if q["ok"]:
            wav = work_p / "arranged.wav"
            sf.write(str(wav), a.audio, dsp.SR, subtype="PCM_24")
            r.ok, r.wav, r.seed, r.descriptor, r.qa, r.novelty, r.log = True, wav, s, a.descriptor, q, nov, plog
            break
        del a
    r.seconds = round(time.time() - t0, 1)
    return r, lines


def resync_music_map(mm, r: Rearranged) -> None:
    """Point the music map at the new audio: beat grid snapped to the drums, energy / bass / onsets of the new mix."""
    import librosa

    from engine.music import analysis as A
    from engine.music.beatmap import BeatMap
    mm.beatmap = BeatMap(beats=np.asarray(r.beats, float), downbeat_phase=r.bar_phase, duration=mm.duration)
    y, _ = librosa.load(str(r.wav), sr=A.SR, mono=True)
    mm.energy, mm.bass = A._env30(y), A._env30(A._bandpass(y, None, 150))
    mm.onsets = A.classify_onsets(y)
    mm.audio_path = str(r.wav)


def commit(store, video: str, r: Rearranged) -> None:
    store.add_arrangement(video, r.song_sha, r.seed, r.descriptor)
