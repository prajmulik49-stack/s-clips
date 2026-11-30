"""M7: abc make (v3) end to end on a short draft, QA, cleanup, determinism, no ML in make, music LRU, audit-variation."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.core.hashing import array_hash
from engine.core.variation import audit
from engine.make3 import qa
from engine.make3.run import _seed_for, make, pick_music
from engine.qa.basic import probe
from engine.render.gl import GLUnavailableError, make_context
from engine.unique.store import GenomeStore

ROOT = Path(__file__).resolve().parent.parent
MUSIC = sorted((ROOT / "music").glob("WhatsApp*.mp3"))      # the original 52-block ABC song (quick, cached)


def test_make_never_loads_an_ml_model():
    code = ("import sys, engine.make3.run, engine.creative.show, engine.footage.grow; "
            "bad = [m for m in ('torch', 'transformers', 'open_clip', 'engine.footage.clipcheck') if m in sys.modules]; "
            "sys.exit(len(bad) or 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-400:]


def test_music_is_picked_least_recently_used_first(tmp_path, monkeypatch):
    import engine.make3.run as run
    d = tmp_path / "music"
    d.mkdir()
    for n in ("a.mp3", "b.mp3", "c.mp3"):
        (d / n).write_bytes(n.encode() * 100)
    monkeypatch.setattr(run, "MUSIC_DIR", d)
    st = GenomeStore(tmp_path / "r.sqlite")
    first = pick_music(st)
    assert first.name == "a.mp3"                                    # nothing used yet: alphabetical
    st.mark_music(run.file_sha(first), str(first))
    second = pick_music(st)
    assert second.name == "b.mp3"
    st.mark_music(run.file_sha(second), str(second))
    st.mark_music(run.file_sha(d / "c.mp3"), str(d / "c.mp3"))
    assert pick_music(st).name == "a.mp3"                           # wraps around to the oldest
    with pytest.raises(Exception, match="not found"):
        pick_music(st, "nope.mp3")


def test_replan_seeds_are_a_pure_function_of_the_seed():
    assert _seed_for(5, 0) == 5 and _seed_for(5, 1) == _seed_for(5, 1) != _seed_for(5, 2)


def test_frame_checks_catch_black_and_frozen_video(tmp_path):
    def write(path, frames):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (96, 64))
        for f in frames:
            vw.write(f)
        vw.release()
    rng = np.random.default_rng(1)
    live = [np.clip(rng.random((64, 96, 3)) * 255, 0, 255).astype(np.uint8) for _ in range(150)]
    write(tmp_path / "live.mp4", live)
    ok = qa.frame_checks(tmp_path / "live.mp4")
    assert ok["black_frames"] == 0 and ok["longest_frozen_s"] <= qa.MAX_FROZEN_S
    write(tmp_path / "dead.mp4", [np.zeros((64, 96, 3), np.uint8)] * 150)
    bad = qa.frame_checks(tmp_path / "dead.mp4")
    assert bad["black_frames"] > 0 and bad["longest_frozen_s"] > qa.MAX_FROZEN_S


@pytest.fixture(scope="module")
def have_gl():
    try:
        make_context()
    except GLUnavailableError:
        pytest.skip("no OpenGL 3.3 on this machine")


def _frame_hashes(video: Path, idx=(5, 60, 150)) -> list[str]:
    cap = cv2.VideoCapture(str(video))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        assert ok
        out.append(array_hash(im))
    cap.release()
    return out


@pytest.mark.skipif(not MUSIC, reason="no music file")
def test_make_end_to_end_is_deterministic_cleans_up_and_two_seeds_pass_the_audit(tmp_path, have_gl):
    results = []
    for tag, seed in (("a", 101), ("a2", 101), ("b", 202)):
        out, rep = tmp_path / f"out_{tag}", tmp_path / f"rep_{tag}"
        store = GenomeStore(tmp_path / f"reg_{tag}.sqlite")             # identical, empty registry state for each run
        res = make(seed=seed, draft=True, limit_s=8.0, out_dir=out, store=store, report_dir=rep, log=lambda *_a: None, skip_gate=True)
        assert res.ok, res.qa
        mp4s = list(out.glob("*.mp4"))
        assert len(mp4s) == 1 and res.path == str(mp4s[0])               # exactly one MP4
        assert not (ROOT / ".work" / res.run_id).exists()                # temp folder deleted on success
        assert f"seed={seed}" in probe(mp4s[0])["format"]["tags"]["comment"]    # the seed travels in the MP4 comment
        assert res.qa["checks"]["hits_on_beat"] and res.qa["checks"]["frame_count"] and res.peak_rss_mb < 3000
        assert (rep / f"{mp4s[0].stem}_variation_report.json").exists() and res.params > 1000
        results.append((res, mp4s[0], rep))
    (ra, va, repa), (ra2, va2, _), (rb, vb, repb) = results
    assert _frame_hashes(va) == _frame_hashes(va2)                       # golden test: same seed + same registry state -> identical frames
    assert _frame_hashes(va) != _frame_hashes(vb)
    r = audit(next(repa.glob("*_variation_report.json")), next(repb.glob("*_variation_report.json")))
    assert r["ok"] and r["identical_fraction"] < 0.01


def test_probe_reads_non_ascii_metadata(tmp_path):
    """Footage credits in the MP4 comment contain characters cp1252 cannot decode (author names); ffprobe output must be read as UTF-8."""
    from engine.config import find_exe
    ff = find_exe("ffmpeg")
    if not ff:
        pytest.skip("no ffmpeg")
    out = tmp_path / "c.mp4"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2:r=10", "-metadata", "comment=Clip by Zoë “Ψ” ” 鴀",
                    "-pix_fmt", "yuv420p", str(out), "-y"], check=True)
    assert probe(out)["streams"]
