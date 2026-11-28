"""M2 orchestration: build the test block / parade from the song's *real* timeline.

Song timing (see manifests/timeline.json): the song's tempo drifts a few %, so blocks are placed by
vocal onset in seconds. Inside a block the beat clock uses the song's global tempo
(``frames_per_beat = fps·60/bpm`` — non-integer, beats land on ``round(k·fpb)`` so nothing drifts).
Generated mode (M3) keeps the exact 120 BPM / 15 f-per-beat grid.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from engine.audio import sfx as S
from engine.compose import anim as A
from engine.compose.block import BeatClock, BlockSpec
from engine.compose.factories import (
    BlockFactory,
    ParadeFactory,
    make_assets,
    make_placeholder_stock,
)
from engine.compose.parade import ParadeScene, ParadeSpec
from engine.compose.render import RenderStats, pick_encoder, render_scene
from engine.config import ROOT, cfg, rel
from engine.models import Timeline


def load_timeline(path: str | Path | None = None) -> Timeline:
    p = rel(path or "manifests/timeline.json")
    if not p.exists():
        from engine.timeline.analyze import build_timeline, write_timeline
        music = sorted((ROOT / "music").glob("*.mp3"))
        tl = build_timeline(music[0])
        write_timeline(tl, p)
    return Timeline.model_validate_json(p.read_text("utf-8"))


def _loop_phrase(audio: Path, start_s: float, two_bars_s: float, loops: int) -> np.ndarray:
    seg = S.load_audio(audio, start_s, two_bars_s)
    n = seg.shape[1]
    xf = int(0.02 * S.SR)                                  # 20 ms crossfade between repeats
    out = seg.copy()
    for _ in range(loops - 1):
        a, b = out[:, :-xf], seg
        fade = np.linspace(0, 1, xf, dtype=np.float32)
        joint = out[:, -xf:] * (1 - fade) + b[:, :xf] * fade
        out = np.concatenate([a, joint, b[:, xf:]], axis=1)
    return out[:, :n * loops]


def build_block_audio(tl: Timeline, letter: str, bars: int, fpb: float, fps: int, n_frames: int,
                      out_wav: Path, sfx_events, loops: int = 2) -> tuple[np.ndarray, Path]:
    """Bed = the song's own phrase for this letter (2 bars) looped to fill the 4-bar template."""
    blk = next(b for b in tl.blocks if b.letter == letter and b.pass_index == 0)
    audio = ROOT / tl.audio if tl.audio else None
    bar_s = 4 * fpb / fps
    dur = n_frames / fps
    bed = _loop_phrase(audio, blk.start_s, 2 * bar_s, loops)
    env = S.vocal_envelope(bed, fps, n_frames + 4)
    bank = S.SfxBank()
    spans = []
    if blk.l1_span:                                        # duck SFX under the sung line, each loop
        a, b = blk.l1_span.start_s - blk.start_s, blk.l1_span.end_s - blk.start_s
        spans = [(k * 2 * bar_s + a, k * 2 * bar_s + b) for k in range(loops)]
    mixed = S.mix(bed, sfx_events, dur, bank, duck_spans=spans)
    S.write_wav(out_wav, mixed)
    return env, out_wav


def render_test_block(letter: str = "A", draft: bool = False, workers: int | None = None,
                      out: Path | None = None, font: str = "nunito", seed: int = 7,
                      tl: Timeline | None = None, log=print) -> RenderStats:
    c = cfg()
    fps = c["fps"]
    H = c["draft_resolution"][1] if draft else c["resolution"][1]
    W = H * 16 // 9
    tl = tl or load_timeline()
    fpb = fps * 60.0 / tl.global_bpm
    clock = BeatClock(fps, fpb)
    n_frames = clock.f(16)
    out = out or rel("out/test_A_block_draft.mp4" if draft else "out/test_A_block.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    words = {w["id"]: w for w in __import__("yaml").safe_load(
        (ROOT / "catalog/words.yaml").read_text("utf-8"))["words"]}
    blk = next(b for b in tl.blocks if b.letter == letter and b.pass_index == 0)
    wid = f"{letter.lower()}_{blk.word.replace(' ', '_').replace('-', '_')}"
    w = words[wid]
    stock = stock_for(wid, words)
    placeholder = stock or make_placeholder_stock(wid, blk.word)
    spec = BlockSpec(letter=letter, word=blk.word, word_id=wid, font=font,
                     upper_color="#e01b1b", lower_color="#e01b1b", background="sky_blue",
                     caption_colors=("#d41a1a", "#6a15c8"), object_entrance="pop",
                     object_action=w["object_action"], object_face=w["object_face"], seed=seed,
                     bars=4, stock_path=str(placeholder))
    factory = BlockFactory(spec, H, fps, fpb, n_frames)
    # audio first: the SFX schedule is a pure function of the scene's timeline
    probe_scene = factory()
    events = probe_scene.sfx_events()
    wav = out.with_suffix(".wav")
    env, wav = build_block_audio(tl, letter, 4, fpb, fps, n_frames, wav, events)
    spec.vocal_env = env
    factory = BlockFactory(spec, H, fps, fpb, n_frames)
    log(f"[block] {letter} {W}x{H} {n_frames} frames @ {fps} fps, {fpb:.2f} f/beat, "
        f"encoder {pick_encoder()}")
    st = render_scene(factory, n_frames, out, W, H, fps, audio=wav, workers=workers)
    meta = {"frames": st.frames, "wall_s": round(st.seconds, 2), "fps": round(st.fps, 2),
            "peak_rss_mb_total": round(st.peak_rss_mb, 0), "codec": st.codec,
            "workers": st.workers, "resolution": [W, H], "sfx_events": len(events),
            "sfx_source": probe_scene.a and {n: "synth/kenney" for n in
                                             sorted({e.name for e in events})},
            "details": st.details}
    out.with_suffix(".perf.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return st


def render_test_parade(draft: bool = False, workers: int | None = None, out: Path | None = None,
                       font: str = "nunito", tl: Timeline | None = None, log=print) -> RenderStats:
    c = cfg()
    fps = c["fps"]
    H = c["draft_resolution"][1] if draft else c["resolution"][1]
    W = H * 16 // 9
    tl = tl or load_timeline()
    fpb = fps * 60.0 / tl.global_bpm
    out = out or rel("out/test_parade_draft.mp4" if draft else "out/test_parade.mp4")
    spec = ParadeSpec(font=font)
    probe = ParadeFactory(spec, H, fps, fpb)()
    n_frames = probe.N
    bed = S.load_audio(ROOT / tl.audio, 0.0, n_frames / fps)       # the song's own intro
    bank = S.SfxBank()
    mixed = S.mix(bed, probe.sfx_events(), n_frames / fps, bank, bed_gain=0.9)
    wav = out.with_suffix(".wav")
    S.write_wav(wav, mixed)
    log(f"[parade] {W}x{H} {n_frames} frames")
    st = render_scene(ParadeFactory(spec, H, fps, fpb), n_frames, out, W, H, fps, audio=wav,
                      workers=workers)
    out.with_suffix(".perf.json").write_text(json.dumps({
        "frames": st.frames, "wall_s": round(st.seconds, 2), "fps": round(st.fps, 2),
        "peak_rss_mb_total": round(st.peak_rss_mb, 0), "codec": st.codec, "workers": st.workers,
        "resolution": [W, H]}, indent=1), encoding="utf-8")
    return st


def time_frames(factory, frames: list[int]) -> float:
    """Pure render time per frame (no encode) — used by perf-check."""
    sc = factory()
    t = time.time()
    for f in frames:
        sc.render(f)
    return (time.time() - t) / max(len(frames), 1)


__all__ = ["render_test_block", "render_test_parade", "load_timeline", "make_assets", "A",
           "ParadeScene"]


# ───────────────────────── real song video (native 2-bar blocks) ─────────────────────────
PALETTE_CYCLE = ["#e01b1b", "#22d622", "#3030e8", "#e01b9a", "#ff6a00", "#8a25e0"]
BG_CYCLE = ["sky_blue", "sky_ice", "sky_cloud", "sky_haze", "sky_periwinkle", "sky_cyan"]


def word_id_for(letter: str, word: str) -> str:
    return f"{letter.lower()}_{word.replace(' ', '_').replace('-', '_')}"


def stock_for(word_id: str, words: dict) -> str | None:
    """First *approved* local clip for the word (deterministic: catalog order). Placeholder only
    when none exists (flagged in the report)."""
    for c in words.get(word_id, {}).get("stock_clips", []):
        if c.get("approved") and (ROOT / c["path"]).exists():
            return str(ROOT / c["path"])
    return None


def have_assets(letter: str, font: str, word_id: str) -> list[str]:
    from engine.assets.letters import sprite_path
    miss = []
    for g in (letter.upper(), letter.lower()):
        if not sprite_path(font, g, "front").exists():
            miss.append(f"letter {font}:{g}")
    if not (ROOT / "assets/objects" / word_id / "meta.json").exists():
        miss.append(f"object {word_id}")
    return miss


def block_clock(blk, fps: int, global_bpm: float, bars: int) -> tuple[BeatClock, int]:
    """Beats stretched so ``bars`` bars fill the song block exactly (no drift against the vocal).
    Blocks that are far from nominal (e.g. a long intro line) fall back to the nominal tempo."""
    nominal = bars * 4 * fps * 60.0 / global_bpm
    actual = blk.duration_s * fps
    n = int(round(actual if 0.8 * nominal <= actual <= 1.2 * nominal else nominal))
    return BeatClock(fps, n / (4 * bars)), n


def render_song_blocks(letters: str = "AB", pass_index: int = 0, draft: bool = False,
                       workers: int | None = None, out: Path | None = None, font: str = "nunito",
                       bars: int = 2, seed: int = 11, tl: Timeline | None = None, log=print
                       ) -> tuple[RenderStats, dict]:
    """Consecutive native song blocks -> one video with the song's real audio + SFX."""
    import yaml

    from engine.compose.render import concat_segments, mux_audio
    c = cfg()
    fps = c["fps"]
    H = c["draft_resolution"][1] if draft else c["resolution"][1]
    W = H * 16 // 9
    tl = tl or load_timeline()
    words = {w["id"]: w for w in yaml.safe_load((ROOT / "catalog/words.yaml").read_text("utf-8"))["words"]}
    out = out or rel(f"out/song_{letters}{'_draft' if draft else ''}.mp4")
    tmp = out.parent / f"_{out.stem}_blocks"
    tmp.mkdir(parents=True, exist_ok=True)
    blocks = [next(b for b in tl.blocks if b.letter == L and b.pass_index == pass_index) for L in letters]
    audio_path = ROOT / tl.audio
    t_start = blocks[0].start_s
    segs, events, spans, report = [], [], [], {"skipped": {}, "blocks": []}
    all_hashes: list[str] = []
    cum = 0
    stats: list[RenderStats] = []
    for i, blk in enumerate(blocks):
        wid = word_id_for(blk.letter, blk.word)
        miss = have_assets(blk.letter, font, wid)
        if miss:
            report["skipped"][blk.letter] = miss
            log(f"[song] skip {blk.letter}: missing {miss}")
            continue
        clock, n = block_clock(blk, fps, tl.global_bpm, bars)
        w = words[wid]
        stock = stock_for(wid, words)
        k = ord(blk.letter) - 65
        spec = BlockSpec(letter=blk.letter, word=blk.word, word_id=wid, font=font,
                         upper_color=PALETTE_CYCLE[k % 6], lower_color=PALETTE_CYCLE[k % 6],
                         background=BG_CYCLE[k % len(BG_CYCLE)], seed=seed + k, bars=bars,
                         object_entrance=("pop", "drop")[k % 2], object_action=w["object_action"],
                         object_face=w["object_face"],
                         stock_path=stock or str(make_placeholder_stock(wid, blk.word)))
        t0 = blk.start_s
        y = S.load_audio(audio_path, t0, n / fps)
        spec.vocal_env = S.vocal_envelope(y, fps, n + 4)
        fac = BlockFactory(spec, H, fps, clock.frames_per_beat, n)
        scene = fac()
        for ev in scene.sfx_events():
            events.append(S.SfxEvent(ev.t + cum / fps, ev.name, ev.gain, ev.semitones))
        if blk.l1_span:
            spans.append((blk.l1_span.start_s - t_start, blk.l1_span.end_s - t_start))
        seg = tmp / f"blk_{i:02d}_{blk.letter}.mp4"
        st = render_scene(fac, n, seg, W, H, fps, audio=None, workers=workers)
        stats.append(st)
        segs.append(seg)
        hp = seg.with_suffix(".hashes.json")
        if hp.exists():
            all_hashes += json.loads(hp.read_text("utf-8"))["blake2b8"]
        report["blocks"].append({"letter": blk.letter, "frames": n, "stock": bool(stock),
                                 "fpb": round(clock.frames_per_beat, 2), "fps": round(st.fps, 1)})
        cum += n
        log(f"[song] {blk.letter}: {n} frames, stock={'real' if stock else 'PLACEHOLDER'}")
    if not segs:
        raise RuntimeError(f"nothing to render, missing assets: {report['skipped']}")
    video = tmp / "video.mp4"
    concat_segments(segs, video)
    dur = cum / fps
    bed = S.load_audio(audio_path, t_start, dur)
    mixed = S.mix(bed, events, dur, S.SfxBank(), duck_spans=spans)
    wav = out.with_suffix(".wav")
    S.write_wav(wav, mixed)
    mux_audio(video, wav, out)
    tot = RenderStats(frames=sum(s.frames for s in stats), seconds=sum(s.seconds for s in stats),
                      peak_rss_mb=max(s.peak_rss_mb for s in stats), codec=stats[0].codec,
                      workers=stats[0].workers)
    report["frames"], report["seconds"] = tot.frames, round(dur, 3)
    out.with_suffix(".hashes.json").write_text(json.dumps(
        {"video": out.name, "frames": len(all_hashes), "first_frame": 0, "blake2b8": all_hashes}),
        encoding="utf-8")
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return tot, report
