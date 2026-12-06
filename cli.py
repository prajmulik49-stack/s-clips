"""abc — ABC Phonics Video Engine CLI (CLAUDE_CODE_PROMPT M0).

    python cli.py check-machine
    python cli.py analyze-track
    python cli.py build-assets --what letters --fonts nunito,lilita --glyphs AaBbIi
    python cli.py build-object --word a_apple
    python cli.py render --target block --draft
    python cli.py qa out/test_A_block.mp4
    python cli.py sheet out/test_A_block.mp4

``plan`` / ``batch`` arrive with M6, full ``qa`` gates with M7 — they exit with a clear message
until then instead of pretending to work.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer

from engine.config import ROOT, cfg, rel

app = typer.Typer(add_completion=False, help="abc-engine: deterministic Python + Blender ABC videos")


@app.callback()
def _main() -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")


@app.command("check-machine")
def check_machine() -> None:
    """Blender version, EEVEE on this iGPU, ffmpeg QSV, cores/RAM → machine.json + defaults."""
    sys.path.insert(0, str(ROOT))
    from tools.check_machine import run
    info = run()
    typer.echo(json.dumps({k: info[k] for k in ("cpu_cores", "ram_gb", "blender", "ffmpeg",
                                                "defaults")}, indent=2))


@app.command("analyze-track")
def analyze_track(audio: Path = typer.Argument(None, help="mp3/wav (default: first file in music/)"),
                  out: Path = typer.Option(Path("manifests/timeline.json")),
                  no_whisper: bool = typer.Option(False, help="skip ASR → fixed-grid fallback")) -> None:
    """Song → timeline.json: tempo + drift, lyric blocks (faster-whisper), bar snapping."""
    from engine.timeline.analyze import build_timeline, write_timeline
    audio = audio or sorted((ROOT / "music").glob("*.mp3"))[0]
    tl = build_timeline(audio.resolve(), use_whisper=not no_whisper)
    write_timeline(tl, rel(out))
    typer.echo(f"{tl.global_bpm:.2f} BPM  stable={tl.tempo_stable}  passes={tl.passes}  "
               f"blocks={len(tl.blocks)}  needs_review={tl.needs_review}")
    for n in tl.notes:
        typer.echo("  - " + n)
    typer.echo(f"wrote {rel(out)}")


@app.command("build-assets")
def build_assets(what: str = typer.Option("all", help="letters|eyes|backgrounds|objects|sheets|legibility|all"),
                 fonts: str = typer.Option("nunito", help="comma list of font ids, or 'all'"),
                 glyphs: str = typer.Option("AaBbIi"), views: str = typer.Option("front,yaw-15,yaw+15"),
                 engine: str = typer.Option(None, help="eevee|cycles (default from machine.json)"),
                 samples: int = typer.Option(48), force: bool = typer.Option(False)) -> None:
    """Resumable Blender asset builds (safe to Ctrl-C and re-run: finished files are skipped)."""
    from engine.models import load_fonts
    fids = [f.id for f in load_fonts(rel("catalog/fonts.yaml")).fonts] if fonts == "all" \
        else [f for f in fonts.split(",") if f]
    if what in ("legibility", "all"):
        from engine.assets.legibility import run_gate
        run_gate(fids if fonts != "all" else None)
        typer.echo("legibility gate updated catalog/fonts.yaml")
    if what in ("letters", "all"):
        from engine.assets.letters import ALL_GLYPHS, build_letters
        g = ALL_GLYPHS if glyphs == "all" else glyphs
        s = build_letters(fids, g, tuple(views.split(",")), engine, samples, force)
        typer.echo(f"letters: {s}")
    if what in ("eyes", "all"):
        r = subprocess.run([cfg()["paths"]["blender"], "-b", "--factory-startup", "-P",
                            str(ROOT / "blender/render_eyes.py"), "--", "--out",
                            str((ROOT / "assets/eyes").resolve()), "--samples", "64"] +
                           (["--force"] if force else []), capture_output=True, text=True)
        typer.echo([ln for ln in r.stdout.splitlines() if ln.startswith("[abc]")][-1:])
    if what in ("backgrounds", "all"):
        from engine.assets.backgrounds import build_backgrounds
        typer.echo(f"backgrounds rendered: {build_backgrounds(engine or 'eevee', 32, force)}")
    if what in ("objects", "all"):
        build_object("a_apple", force=force)
    if what in ("sheets", "all"):
        from engine.assets import sheets
        for p in sheets.contact_sheets(fids):
            typer.echo(f"sheet: {p}")


@app.command("build-object")
def build_object(word: str = typer.Option(None, help="word id, e.g. a_apple"),
                 song: bool = typer.Option(False, help="build every word of the song"),
                 force: bool = typer.Option(False), samples: int = typer.Option(40)) -> None:
    """Build object sprites with the right builder (lathe_kit / emoji_toy; others need M4 clients)."""
    from engine.assets.objects import build_object as build
    from engine.models import load_words
    from engine.pipeline import load_timeline, word_id_for
    wf = load_words(rel("catalog/words.yaml"))
    ids = ([word_id_for(b.letter, b.word) for b in load_timeline().blocks if b.pass_index == 0]
           if song else [word])
    miss = []
    for wid in ids:
        if not build(wf.by_id(wid), force, samples, log=typer.echo):
            miss.append(wid)
    if miss:
        typer.echo(f"no builder available yet for: {miss}")
        raise typer.Exit(2)


@app.command("make")
def make_cmd(music: str = typer.Option(None, help="music file (default: least recently used in music/)"),
             seed: int = typer.Option(None, help="reproduce a run exactly (default: random from os.urandom)"),
             draft: bool = typer.Option(False, help="960x540"),
             limit_s: float = typer.Option(None, help="render only the first N seconds (testing)"),
             keep_work: bool = typer.Option(False, help="keep .work/<run>/ after success"),
             replace_out: bool = typer.Option(False, help="delete the other .mp4 files in out/ after success"),
             out_dir: Path = typer.Option(None, help="default: out/"),
             skip_gate: bool = typer.Option(False, help="skip the novelty gate (no preview render)"),
             original_audio: bool = typer.Option(False, help="use the song exactly as it is (no re-arranged backing)")
             ) -> None:
    """ONE command: song from music/ -> ONE finished, never-repeating video in out/. No questions asked. The song's own
    vocal gets a backing track no earlier video of that song used (Demucs splits each song once, offline)."""
    from engine.make3.run import make
    res = make(seed, music, draft, limit_s, out_dir, keep_work, replace_out, skip_gate=skip_gate, log=typer.echo,
               original_audio=original_audio)
    if res.arrangement:
        typer.echo(f"arrangement {res.arrangement}  ({res.arrange_s}s)")
    typer.echo(f"rungs {res.rungs}  macro share {res.macro_share}  stock blocks {res.stock_blocks}  re-plans {len(res.replans)}  plan {res.plan_s}s preview {res.preview_s}s "
               f"render {res.render_s}s total {res.total_s}s")
    for n in res.notes:
        typer.echo(f"note: {n}")
    if not res.ok:
        raise typer.Exit(1)


@app.command("analyze")
def analyze_cmd(music: str = typer.Option(None, help="default: first file in music/")) -> None:
    """Music analysis summary (tempo, drift, sections, lyric match)."""
    from engine.make.run import pick_music, summary
    _, mm = pick_music(music)
    typer.echo(summary(mm))


@app.command("clean")
def clean_cmd(out: bool = typer.Option(False, "--out", help="empty out/"),
              work: bool = typer.Option(False, "--work", help="empty .work/"),
              cache: bool = typer.Option(False, "--cache", help="wipe .cache/"),
              stock: bool = typer.Option(False, "--stock", help="delete the OLD stored stock footage (assets/stock); "
                                         "`abc make` downloads fresh footage per run and keeps nothing")) -> None:
    """Remove generated files (never music/, catalog/ or registry.sqlite)."""
    from engine.make.run import clean
    typer.echo("cleaned: " + (", ".join(clean(out, work, cache, stock)) or "nothing selected (use --out/--work/--cache/--stock)"))


@app.command("render")
def render(target: str = typer.Option("block", help="block (spec 4-bar) | parade | song (native 2-bar song blocks)"),
           letter: str = typer.Option("A"), letters: str = typer.Option("AB", help="song target: letters"),
           bars: int = typer.Option(2, help="song target: 2 (native) or 3 (format B)"),
           pass_index: int = typer.Option(0, "--pass"),
           draft: bool = typer.Option(False, help="960x540"), workers: int = typer.Option(None),
           font: str = typer.Option("nunito"), out: Path = typer.Option(None)) -> None:
    """Render a test block, the parade, or consecutive blocks of your song with its real audio."""
    from engine.pipeline import render_song_blocks, render_test_block, render_test_parade
    if target == "song":
        st, rep = render_song_blocks(letters, pass_index, draft, workers, out, font, bars)
        typer.echo(json.dumps({"skipped": rep["skipped"], "blocks": rep["blocks"]}, indent=1))
    else:
        st = (render_test_block(letter, draft, workers, out, font) if target == "block"
              else render_test_parade(draft, workers, out, font))
    typer.echo(f"{st.frames} frames in {st.seconds:.1f}s = {st.fps:.1f} fps  "
               f"[{st.codec}, {st.workers} workers, peak RSS {st.peak_rss_mb:.0f} MB]")


@app.command("verify")
def verify(letter: str = typer.Option("A"), frames: int = typer.Option(12),
           bars: int = typer.Option(4)) -> None:
    """Determinism check: sequential==shuffled, fresh scenes, cv2 threads, previous manifest, audio."""
    from engine.audio import sfx as S
    from engine.compose.block import BlockSpec
    from engine.compose.factories import BlockFactory
    from engine.pipeline import load_timeline
    from engine.qa.determinism import verify_audio, verify_scene
    tl = load_timeline()
    fps = cfg()["fps"]
    fpb = fps * 60.0 / tl.global_bpm
    wid = f"{letter.lower()}_apple"
    spec = BlockSpec(letter=letter, word="apple", word_id=wid, font="nunito", upper_color="#e01b1b",
                     lower_color="#e01b1b", background="sky_blue", seed=7, bars=bars)
    n = round(fpb * 4 * bars)
    fac = BlockFactory(spec, 360, fps, fpb, n)
    res = verify_scene(fac, n, frames, rel("out/test_A_block.hashes.json") if False else None)
    ev = fac().sfx_events()
    bank_mix = lambda: S.mix(None, ev, n / fps, S.SfxBank())  # noqa: E731
    res["audio"] = verify_audio(bank_mix)
    res["ok"] = res["ok"] and res["audio"]["ok"]
    typer.echo(json.dumps(res, indent=1))
    if not res["ok"]:
        raise typer.Exit(1)


@app.command("stock-build")
def stock_build(words: str = typer.Option("song", help="'song' (26 song words) or comma list of ids"),
                k: int = typer.Option(2, help="clips per word (keep small: no mass downloads)")) -> None:
    """Pexels + Pixabay search -> download few -> best-motion 2.6 s window -> pre-cut 1080p."""
    from engine.pipeline import load_timeline, word_id_for
    from engine.stock import library
    ids = ([word_id_for(b.letter, b.word) for b in load_timeline().blocks if b.pass_index == 0]
           if words == "song" else words.split(","))
    for wid in ids:
        library.build_word(wid, k, log=typer.echo)
    typer.echo(f"credits: {library.write_credits()}")


@app.command("stock-review")
def stock_review(word: str = typer.Argument(...), reject: str = typer.Option(None, help="clip id to reject"),
                 approve: str = typer.Option(None, help="clip id to approve")) -> None:
    """Contact sheet of a word's clips (out/review/stock_<word>.jpg); --reject/--approve <id> (human y/n)."""
    import cv2
    import numpy as np
    import yaml
    wp = ROOT / "catalog/words.yaml"
    data = yaml.safe_load(wp.read_text("utf-8"))
    w = next(x for x in data["words"] if x["id"] == word)
    for c in w.get("stock_clips", []):
        if c["id"] in (reject, approve):
            c["approved"] = c["id"] == approve
            c["review"] = "human"
    wp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    rows = []
    for c in w.get("stock_clips", []):
        cap = cv2.VideoCapture(str(ROOT / c["path"]))
        tiles = []
        for fi in (0, 25, 50, 75):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, im = cap.read()
            tiles.append(cv2.resize(im, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8))
        row = np.hstack(tiles)
        cv2.putText(row, f"{c['src']}:{c['id']} {'APPROVED' if c['approved'] else 'not approved'} ({c['review']})",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)
    if rows:
        out = rel(f"out/review/stock_{word}.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.vstack(rows))
        typer.echo(f"sheet: {out}")


@app.command("sheet")
def sheet(video: Path, fps: float = typer.Option(5.0), out: Path = typer.Option(None),
          ref: Path = typer.Option(None, help="reference sheet for a side-by-side")) -> None:
    """Contact sheet laid out like reference/block_B_5fps.jpg (320×180 tiles, 8 columns)."""
    from engine.qa.sheets import side_by_side, video_sheet
    out = out or rel(f"out/review/{video.stem}_{int(fps)}fps.jpg")
    video_sheet(video, out, fps)
    typer.echo(f"sheet: {out}")
    if ref:
        sbs = side_by_side(ref, out, out.with_name(out.stem + "_vs_ref.jpg"))
        typer.echo(f"side-by-side: {sbs}")


@app.command("qa")
def qa(video: Path) -> None:
    """Basic integrity QA (duration, A/V length, loudness, clipping). Full gates arrive in M7."""
    from engine.qa.basic import check_video
    res = check_video(video)
    typer.echo(json.dumps(res, indent=2))
    if not res["ok"]:
        raise typer.Exit(1)


@app.command("footage-import")
def footage_import(all_clips: bool = typer.Option(False, "--all", help="also import clips the v2 review did not approve")) -> None:
    """Put the v2 stored stock windows (assets/stock, approved ones) into the v3 footage pool - no downloads."""
    from engine.footage.pool import Pool
    pool = Pool()
    n = pool.import_v2(approved_only=not all_clips)
    typer.echo(f"imported {n} window(s); pool now has {pool.count()} window(s) for {len(pool.words())} word(s)")


@app.command("footage-grow")
def footage_grow(word: str = typer.Option(..., help="word to find footage for, e.g. apple"), max: int = typer.Option(10, "--max", help="windows to add"),
                 category: str = typer.Option("object"), clip: bool = typer.Option(False, help="offline CLIP filter: the word must be top-k among the catalog words"),
                 clip_top_k: int = typer.Option(1, help="rank the word must reach with --clip")) -> None:
    """Search Pexels/Pixabay for one word (rate-limited, cached), download a few good clips, cut windows into the pool."""
    from engine.footage.grow import grow
    from engine.footage.pool import Pool
    pool = Pool()
    n = grow(word, max, pool, category, clip, log=typer.echo, clip_top_k=clip_top_k)
    typer.echo(f"added {n} window(s) for '{word}'; pool has {pool.count()} total")


@app.command("footage-report")
def footage_report() -> None:
    """Windows per word and usage counts."""
    from engine.footage.pool import Pool
    pool = Pool()
    for w, n in sorted(pool.words().items()):
        typer.echo(f"{w:14s} windows {n:3d}  uses {len(pool.usage(w))}")
    typer.echo(f"total {pool.count()} window(s)")


@app.command("audit-variation")
def audit_variation(a: Path, b: Path, limit: float = typer.Option(0.01, help="max fraction of identical creative parameters")) -> None:
    """Compare two videos' variation reports (v3 spec §0.7): fails when more than 1 % of continuous creative parameters match."""
    from engine.core.variation import audit
    res = audit(a, b, limit)
    typer.echo(json.dumps(res, indent=2))
    if not res["ok"]:
        raise typer.Exit(1)


@app.command("plan")
def plan() -> None:
    """Seeded manifest planner (spec §8) — M6."""
    typer.echo("`plan` is implemented in M6 (variation engine); not part of M0–M2.")
    raise typer.Exit(2)


@app.command("batch")
def batch(count: int = typer.Option(..., help="videos to make"), draft: bool = typer.Option(False), out_dir: Path = typer.Option(Path("out/batch")),
          limit_s: float = typer.Option(None, help="testing: first N seconds of each video")) -> None:
    """Make N videos one after another (each a fresh random seed, each different from all earlier ones). Resumable: finished runs are listed in
    .work/batch_state.json, so a restart with the same --count only makes the remainder."""
    import json

    from engine.make3.run import make
    state_p = Path(".work/batch_state.json")
    state = json.loads(state_p.read_text("utf-8")) if state_p.exists() else {"done": []}
    todo = max(count - len(state["done"]), 0)
    typer.echo(f"{len(state['done'])} done, {todo} to make")
    for i in range(todo):
        res = make(None, None, draft, limit_s, out_dir, log=typer.echo)
        typer.echo(f"[batch {len(state['done']) + 1}/{count}] ok={res.ok} {res.path} rungs {res.rungs} {res.total_s}s")
        if not res.ok:
            raise typer.Exit(1)
        state["done"].append({"path": res.path, "seed": res.seed, "total_s": res.total_s, "rungs": res.rungs})
        state_p.parent.mkdir(exist_ok=True)
        state_p.write_text(json.dumps(state, indent=1), encoding="utf-8")


if __name__ == "__main__":
    app()
