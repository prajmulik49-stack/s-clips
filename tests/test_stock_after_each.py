"""Every character (letter block) that has stock is followed by that footage; footage is fetched per run and varies."""
import numpy as np
import pytest

from engine.config import ROOT
from engine.make.plan import NEVER, draw_plan
from engine.music.analysis import analyze_music
from engine.stock import runtime as RT

SONGS = sorted((ROOT / "music").glob("WhatsApp*.mp3"))      # the original full-alphabet song
needs_song = pytest.mark.skipif(not SONGS, reason="needs a song in music/")


class FakeStock(RT.RunStock):
    """Offline stand-in: every word 'has' three clips (paths needn't exist - the planner never opens them)."""

    def __init__(self):
        super().__init__("nowhere", 1, set(), log=lambda *a: None, on=True)

    def fetch_word(self, word_id, word, category, queries):
        self.ready[word_id] = [{"path": f"x/{word_id}_{i}.mp4", "key": f"fake:{word_id}{i}"} for i in range(3)]
        return self.ready[word_id]


@pytest.fixture(scope="module")
def planned():
    mm = analyze_music(SONGS[0], use_whisper=True, log=lambda *a: None)
    return mm, draw_plan(mm, 12345, "mixed", "any", {}, log=lambda *a: None, stock=FakeStock())


@needs_song
def test_every_block_with_stock_wipes_to_it_on_a_beat(planned):
    mm, plan = planned
    blocks = [s for s in plan.segments if s.kind == "block"]
    with_stock = [s for s in blocks if s.payload.stock_path]
    assert len(with_stock) == len(blocks) >= 50
    for s in with_stock:
        wipe = s.payload.sched["wipe"]
        assert wipe < NEVER, f"{s.payload.word}: no stock wipe"
        assert s.n - wipe >= 15, f"{s.payload.word}: only {s.n - wipe} frames of stock"
        assert wipe >= s.payload.sched["obj2"] + 4, f"{s.payload.word}: wipe before the object popped"
        assert mm.beatmap.on_beat_frame_error((s.f0 + wipe) / 30.0) <= 1.0, f"{s.payload.word}: wipe is off the beat"


@needs_song
def test_most_stock_shots_are_long_enough_to_enjoy(planned):
    _, plan = planned
    foot = [(s.n - s.payload.sched["wipe"]) / 30.0 for s in plan.segments
            if s.kind == "block" and s.payload.stock_path and s.payload.sched["wipe"] < NEVER]
    assert np.median(foot) >= 1.2


@needs_song
def test_second_pass_shows_different_footage_than_the_first(planned):
    _, plan = planned
    by_word: dict[str, list[str]] = {}
    for s in plan.segments:
        if s.kind == "block" and s.payload.stock_path:
            by_word.setdefault(s.payload.word, []).append(s.payload.stock_path)
    assert by_word
    for word, paths in by_word.items():
        if len(paths) == 2:
            assert paths[0] != paths[1], f"{word}: both passes show the same clip"
    assert len(plan.stock_used) >= 50                          # keys recorded for the registry


def test_pick_skips_clips_used_in_this_video_and_draws_once():
    st = FakeStock()
    w = {"word": "apple"}
    used: set[str] = set()
    rng = np.random.Generator(np.random.PCG64(1))
    got = {st.pick("a_apple", w, rng, used)[0] for _ in range(3)}
    assert len(got) == 3


def test_word_matching_is_whole_word_and_rejects_graphics_and_kids():
    from engine.stock.clients import Candidate

    def cand(page, tags="", dur=10.0):
        return Candidate("pexels", "1", "u", page, "a", 1920, 1080, dur, tags)

    ok = RT.good_candidate
    assert ok(cand("https://www.pexels.com/video/red-apple-on-a-table-123/"), "apple", "food")
    assert not ok(cand("https://www.pexels.com/video/carpet-cleaning-123/"), "car", "vehicle")      # 'carpet' != car
    assert not ok(cand("https://pixabay.com/videos/id-1/", "jellyfish, sea"), "jelly", "food")
    assert not ok(cand("https://www.pexels.com/video/apple-logo-intro-template-1/"), "apple", "food")
    assert not ok(cand("https://www.pexels.com/video/kids-eating-an-apple-1/"), "apple", "food")
    assert not ok(cand("https://www.pexels.com/video/apple-tree-1/", dur=2.0), "apple", "food")      # too short
    assert ok(cand("https://pixabay.com/videos/id-2/", "x-ray, scan, hospital"), "x-ray", "object")
    assert ok(cand("https://pixabay.com/videos/id-3/", "xray, hand"), "x-ray", "object")


def test_nothing_is_kept_after_a_run(tmp_path):
    st = RT.RunStock(tmp_path, 1, set(), log=lambda *a: None, on=False)
    st.prefetch([("a_apple", "apple", "food", [])])
    assert st.pick("a_apple", {"word": "apple"}, np.random.Generator(np.random.PCG64(1)), set())[0] is None
    assert not list(tmp_path.rglob("*.mp4"))


def test_jelly_means_the_dessert_not_jellyfish():
    from engine.stock.clients import Candidate
    sea = Candidate("pixabay", "9", "u", "https://pixabay.com/videos/id-9/", "a", 1920, 1080, 12.0,
                    "jelly, jellyfish, ocean, underwater, blue")
    dessert = Candidate("pexels", "8", "u", "https://www.pexels.com/video/red-jelly-dessert-on-a-plate-8/", "a",
                        1920, 1080, 12.0)
    assert not RT.good_candidate(sea, "jelly", "food")
    assert RT.good_candidate(dessert, "jelly", "food")
