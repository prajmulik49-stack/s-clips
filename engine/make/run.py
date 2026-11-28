"""`abc make`: one command -> ONE finished video from the music folder, nothing else left behind.

Flow: pick music (LRU, never modified) -> analyse (cached) -> seed from os.urandom unless --seed ->
plan (variety gate) -> render segments in .work/<run_id>/ (2 workers, QSV) -> concat -> mix audio ->
mux (seed + credits in the MP4 comment) -> inline QA -> publish exactly one file to out/ -> registry ->
cleanup. On QA failure or Ctrl-C: keep .work, publish NOTHING, say why.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from engine.audio.sfx import write_wav
from engine.compose.render import ffmpeg_exe, peak_rss_mb, pick_encoder
from engine.config import ROOT, cfg
from engine.make import registry, variety
from engine.make.audio import mix_final
from engine.make.jobs import SegFactory, concat, run_jobs, split_ranges
from engine.make.plan import plan_with_gate
from engine.make.qa import qa_video
from engine.models import load_fonts
from engine.music.analysis import MusicError, MusicMap, analyze_music, file_sha
from engine.stock.runtime import RunStock

WORK = ROOT / ".work"
def _out_dir() -> Path:
    """out/ unless ABC_OUT_DIR is set (tests only)."""
    return Path(os.environ["ABC_OUT_DIR"]) if os.environ.get("ABC_OUT_DIR") else ROOT / "out"


OUT = ROOT / "out"
CACHE = ROOT / ".cache"
CACHE_CAP = 2 * 2**30
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}


def say(msg: str) -> None:
    print(msg, flush=True)


# ───────────────────────── housekeeping ─────────────────────────
def purge_stale_work(hours: float = 24.0) -> None:
    if not WORK.exists():
        return
    now = time.time()
    for p in WORK.iterdir():
        if now - p.stat().st_mtime > hours * 3600:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def trim_cache(cap: int = CACHE_CAP) -> None:
    """LRU-cap .cache/ at 2 GB (oldest-accessed top-level entries first)."""
    if not CACHE.exists():
        return
    ents = []
    for p in CACHE.iterdir():
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
        ents.append((p.stat().st_atime, size, p))
    total = sum(s for _, s, _ in ents)
    for _, size, p in sorted(ents, key=lambda e: e[0]):
        if total <= cap:
            break
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        total -= size


def clean(out: bool = False, work: bool = False, cache: bool = False, stock: bool = False) -> list[str]:
    done = []
    for flag, d, label in ((out, OUT, "out/"), (work, WORK, ".work/"), (cache, CACHE, ".cache/"),
                           (stock, ROOT / "assets/stock", "assets/stock/")):
        if flag and d.exists():
            for p in d.iterdir():
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            done.append(label)
    return done


# ───────────────────────── music choice ─────────────────────────
def pick_music(explicit: str | None, log=say) -> tuple[Path, MusicMap]:
    d = ROOT / "music"
    files = [Path(explicit)] if explicit else sorted(p for p in d.iterdir() if p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise MusicError(f"no music files in {d}")
    shas = {f: file_sha(f) for f in files if f.exists()}
    files = [f for f in files if f in shas]
    if not files:
        raise MusicError(f"music file not found: {explicit}")
    order = registry.least_recently_used(files, shas)           # never-used first, then oldest use
    for f in order:
        try:
            return f, analyze_music(f, use_whisper=True, log=log)
        except MusicError as e:
            log(f"warning: skipping {f.name}: {e}")
    raise MusicError("none of the music files could be used")


def parse_pins(s: str | None) -> dict[str, str]:
    out = {}
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().upper()[:1]] = v.strip().lower()
    return out


def draw_seed() -> int:
    return int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)


def summary(mm: MusicMap) -> str:
    from engine.music.analysis import summary as s
    return s(mm)


# ───────────────────────── the run ─────────────────────────
def make(music: str | None = None, seed: int | None = None, cast: str = "mixed", theme: str = "any", pin: str = "",
         target_minutes: float | None = None, draft: bool = False, keep_work: bool = False, log=say) -> Path | None:
    global OUT
    OUT = _out_dir()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    purge_stale_work()
    trim_cache()
    before_out = {p.name for p in OUT.iterdir()}
    before_work = {p.name for p in WORK.iterdir()}      # failed earlier runs are kept on purpose
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    work = WORK / run_id
    ok = False
    try:
        # ── music ──
        try:
            path, mm = pick_music(music, log)
        except MusicError as e:
            log(f"error: {e}. Put an audio file in music/ and run again. Nothing was written.")
            return None
        log(f"music: {path.name}\n" + summary(mm))
        if target_minutes and mm.blocks:
            log("warning: --target-minutes ignored: this song has baked-in lyrics (a lyric song is never looped)")
        elif target_minutes:
            log("warning: --target-minutes for instrumental songs is not implemented in this build; using the song length")
        # ── seed + plan ──
        explicit = seed is not None
        seed = draw_seed() if seed is None else int(seed)
        log(f"seed: {seed}" + ("" if explicit else "  (random; reproduce with --seed)"))
        pins = parse_pins(pin)
        from engine.make.plan import built_words, draw_plan, word_id
        hist = registry.history_before(seed) if explicit else registry.last_runs(10)   # --seed: same history it had
        if explicit:
            used, relaxed = seed, []
        else:                                                   # settle seed + look first (the gate needs no footage)
            _plan0, used, relaxed = plan_with_gate(mm, seed, cast, theme, pins, log=log, history=hist)
            if used != seed:
                log(f"seed (after variety gate): {used}")
        # footage: downloaded now into the run's work folder, used for the render, deleted with it - nothing is kept
        avoid = {k for h in hist[:variety.LEDGER_RUNS] for k in h.get("stock", [])}
        stock = RunStock(work, used, avoid, log=log)
        if mm.blocks and stock.on:
            cat = built_words()
            items, seen_w = [], set()
            for b in sorted(mm.blocks, key=lambda b: (b.pass_index, b.start_s)):
                wid = word_id(b.letter, b.word)
                if wid in cat and wid not in seen_w:
                    seen_w.add(wid)
                    w = cat[wid]
                    items.append((wid, w["word"], w.get("category", ""), list(w.get("stock_queries", [])[:2])))
            stock.prefetch(items)
        plan = draw_plan(mm, used, cast, theme, pins, log=log, stock=stock, history=hist)
        plan.credits += stock.credits(plan.stock_used)
        for sg in plan.segments:                                # which clip is where (so a video can be checked)
            if sg.kind == "block" and sg.payload.stock_path:
                sp = sg.payload
                log(f"  stock {sp.letter} {sp.word}: {Path(sp.stock_path).stem.split('_', 1)[-1]} "
                    f"@ {(sg.f0 + sp.sched['wipe']) / 30.0:.1f}s")
        for w in plan.warnings:
            log("warning: " + w)
        n_blocks = sum(s.kind == "block" for s in plan.segments)
        log(f"plan: intro={plan.intro.variant} ({plan.intro.bars} bars, '{plan.intro.line.text}'), "
            f"cast={len(plan.cast)} kids, {n_blocks} letter blocks, palettes={plan.palette_ids}")
        # ── render ──
        H = cfg()["draft_resolution"][1] if draft else cfg()["resolution"][1]
        W = H * 16 // 9
        codec = pick_encoder()
        workers = cfg()["workers"]
        fonts = load_fonts(ROOT / "catalog/fonts.yaml")
        show_font = next((f.id for f in fonts.fonts if all(
            (ROOT / "assets/letters" / f.id / f"U_{g}" / "front.png").exists() for g in "ABCD")), "nunito")
        jobs, names = [], []
        for si, seg in enumerate(plan.segments):
            fac = SegFactory(seg.kind, seg.payload, mm.audio_path, H, seg.f0, seg.n, plan.cast, show_font,
                             plan.seeds["intro"], None)
            for ri, (a, b) in enumerate(split_ranges(seg.f0, seg.f1)):
                name = f"s{si:03d}_{seg.kind}_{ri}"
                jobs.append((fac, a, b, name))
                names.append(name)
        # longest first keeps the two workers balanced; results are re-ordered for concat
        idx = sorted(range(len(jobs)), key=lambda i: -(jobs[i][2] - jobs[i][1]))
        log(f"rendering {plan.n_frames} frames ({plan.duration:.1f}s) at {W}x{H} with {workers} workers [{codec}] ...")
        res_sorted = run_jobs([jobs[i] for i in idx], workers, W, H, work, codec, log)
        results = [None] * len(jobs)
        for pos, i in enumerate(idx):
            results[i] = res_sorted[pos]
        import json as _json
        (work / "frame_hashes.json").write_text(_json.dumps(
            {"seed": used, "blake2b8": [h for r in results for h in r["hashes"]]}), encoding="utf-8")
        silent = work / "video_silent.mp4"
        concat(work, names, silent)
        # ── audio + mux ──
        log("mixing audio ...")
        y, ainfo = mix_final(plan, mm, show_font, log)
        wav = work / "mix.wav"
        write_wav(wav, y)
        stamp = time.strftime("%Y%m%d-%H%M")
        final = work / f"ABC_{stamp}_{used}.mp4"
        comment = (f"abc-engine seed={used}; song={path.name}; credits: " + " | ".join(plan.credits))
        subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                        "-shortest", "-metadata", f"comment={comment}", "-movflags", "+faststart", str(final)],
                       check=True)
        # ── inline QA ──
        log("QA ...")
        rep = qa_video(final, plan, mm, results)
        log("QA: " + ("PASS" if rep["ok"] else "FAIL " + ", ".join(rep["failed"])) + f"  {rep['notes']}")
        if not rep["ok"]:
            log(f"QA failed -> nothing published. Work kept in {work}")
            return None
        # ── publish exactly one file ──
        dest = OUT / final.name
        os.replace(final, dest)
        registry.record({"seed": used, "song_sha": plan.song_sha, "song_name": path.name,
                         "intro_variant": plan.intro.variant, "theme": plan.theme, "cast_key": plan.cast_key,
                         "palette_key": plan.palette_key, "words": plan.words, "out_file": dest.name,
                         "duration": plan.duration, "qa": rep["notes"], "stock": plan.stock_used,
                         "blocks": plan.block_log})
        ok = True
        rss = sum(r["peak_rss_mb"] for r in results[:workers]) + peak_rss_mb()
        wall = time.time() - t_start
        log(f"done: {dest}\n  {plan.n_frames} frames in {wall / 60:.1f} min wall "
            f"(render fps {plan.n_frames / max(sum(r['seconds'] for r in results) / workers, 1e-6):.1f}), "
            f"peak RSS ~{rss:.0f} MB (workers+main), audio {ainfo}")
        return dest
    except KeyboardInterrupt:
        log(f"interrupted -> nothing published. Work kept in {work}")
        return None
    finally:
        if not keep_work:
            shutil.rmtree(work / "stock", ignore_errors=True)      # downloaded footage never outlives the run
        if ok and not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        if ok:
            new = {p.name for p in OUT.iterdir()} - before_out
            assert len(new) == 1, f"out/ gained {len(new)} files: {sorted(new)}"
            if not keep_work:
                left = [p.name for p in WORK.iterdir() if p.name not in before_work or p.name == run_id]
                assert not left, f"this run left files in .work/: {left}"
