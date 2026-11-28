"""End-to-end: `abc make --draft` twice with different seeds -> two different MP4s, clean .work; the first seed
again -> identical frame hashes. Slow (~4 min): run with  ABC_E2E=1 python -m pytest tests/test_make_e2e.py"""
import json
import os
import subprocess

import pytest

from engine.compose.render import ffmpeg_exe
from engine.config import ROOT

pytestmark = pytest.mark.skipif(not os.environ.get("ABC_E2E") or not list((ROOT / "music").glob("*.mp3")),
                                reason="slow end-to-end test: set ABC_E2E=1")


def test_two_seeds_two_videos_clean_work_and_same_seed_same_frames(tmp_path, monkeypatch):
    src = sorted((ROOT / "music").glob("*.mp3"))[0]
    song = tmp_path / "song40.mp3"
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-t", "40", "-i", str(src), str(song)],
                   check=True)
    out = tmp_path / "out"
    monkeypatch.setenv("ABC_OUT_DIR", str(out))
    monkeypatch.setenv("ABC_STOCK", "off")                      # no network in this test
    monkeypatch.setenv("ABC_REGISTRY_DB", str(tmp_path / "registry.sqlite"))
    from engine.make import run
    work = run.WORK
    before = {p.name for p in work.iterdir()} if work.exists() else set()

    a = run.make(str(song), seed=101, draft=True, keep_work=True, log=lambda *x: None)
    b = run.make(str(song), seed=202, draft=True, keep_work=False, log=lambda *x: None)
    assert a and b and a != b
    files = sorted(out.iterdir())
    assert len(files) == 2 and files[0].read_bytes() != files[1].read_bytes()
    assert all(f.suffix == ".mp4" and f.name.startswith("ABC_") for f in files)
    mid = {p.name for p in work.iterdir()} - before
    assert len(mid) == 1                                        # only run 1's kept work folder (keep_work=True)

    c = run.make(str(song), seed=101, draft=True, keep_work=True, log=lambda *x: None)
    assert c
    new = {p.name for p in work.iterdir()} - before
    h = [json.loads((work / n / "frame_hashes.json").read_text())["blake2b8"] for n in sorted(new)]
    assert len(h) == 2 and len(h[0]) == len(h[1]) == 1200
    for i in (0, len(h[0]) // 2, len(h[0]) - 1):                # 3 sampled frames identical
        assert h[0][i] == h[1][i]
    assert h[0] == h[1]                                          # in fact every frame
    import shutil
    for n in new:
        shutil.rmtree(work / n, ignore_errors=True)
