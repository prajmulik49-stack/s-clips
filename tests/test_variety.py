"""Variety: colours, fonts, plates, 3D models and footage differ between videos and between passes."""
import numpy as np
import pytest

from engine.compose import imaging as I  # noqa: N812
from engine.config import ROOT
from engine.make import registry, variety
from engine.make.plan import draw_plan
from engine.music.analysis import analyze_music

SONGS = sorted((ROOT / "music").glob("WhatsApp*.mp3"))      # the original full-alphabet song
needs_song = pytest.mark.skipif(not SONGS, reason="needs a song in music/")


def rng(n=1):
    return np.random.Generator(np.random.PCG64(n))


def test_block_colors_are_generated_contrasting_and_not_the_previous_hue():
    from engine.color import delta_e_hex
    bg = "#dfe8f5"
    prev = 200.0
    seen = set()
    for i in range(40):
        up, lo, (c1, c2) = variety.block_colors(rng(i), bg, prev)
        assert delta_e_hex(up, bg) >= 28 and delta_e_hex(c1, bg) >= 40 and delta_e_hex(c2, bg) >= 40
        assert variety.hue_gap(variety.hue_of(up), prev) >= 45 - 1
        seen.add(up)
    assert len(seen) >= 35                                    # essentially never the same colour twice


def test_pick_avoiding_relaxes_least_important_first_and_never_fails():
    r = rng()
    assert variety.pick_avoiding(r, ["a", "b", "c"], {"a"}, {"b"}) == "c"
    for _ in range(20):                                       # three sets cover everything: drop the last one first
        assert variety.pick_avoiding(rng(_), ["a", "b"], {"a"}, {"x"}, {"b"}) == "b"
    assert variety.pick_avoiding(r, ["only"], {"only"}, {"only"}) == "only"


def test_rotate_hue_keeps_grey_and_turns_red_towards_green():
    grey = np.full((2, 2, 3), 128, np.uint8)
    assert np.abs(variety_rot(grey, 120).astype(int) - 128).max() <= 1
    red = np.zeros((1, 1, 3), np.uint8)
    red[..., 0] = 255
    out = variety_rot(red, 120)[0, 0]
    assert out[1] > out[0] and out[1] > out[2]               # green now dominates


def variety_rot(a, d):
    return I.rotate_hue(a, d)


def test_rotate_hue_premultiplied_rgba_never_exceeds_alpha():
    px = np.zeros((4, 4, 4), np.float32)
    px[..., 0] = 200.0
    px[..., 3] = 210.0
    out = I.rotate_hue(px, 75.0)
    assert (out[..., :3] <= out[..., 3:4] + 1e-3).all()


def test_object_hue_ranges_are_respected():
    for i in range(60):
        h = variety.object_hue(rng(i), "frog")
        assert h == 0.0 or -60 <= h <= 100
        assert variety.object_hue(rng(i), "nose") == 0.0


def test_object_variants_include_the_base_object():
    v = variety.object_variants("a_apple")
    assert v and v[0] == "a_apple"


@pytest.fixture(scope="module")
def mm():
    return analyze_music(SONGS[0], use_whisper=True, log=lambda *a: None)


@needs_song
def test_two_seeds_give_different_looks(mm):
    a = draw_plan(mm, 1, "mixed", "any", {}, log=lambda *x: None)
    b = draw_plan(mm, 2, "mixed", "any", {}, log=lambda *x: None)
    ca = [(x["font"], x["upper"], x["bg"], x["obj_hue"]) for x in a.block_log]
    cb = [(x["font"], x["upper"], x["bg"], x["obj_hue"]) for x in b.block_log]
    assert sum(p == q for p, q in zip(ca, cb, strict=False)) <= 2
    assert a.palette_ids != b.palette_ids


@needs_song
def test_second_pass_of_a_letter_differs_from_the_first(mm):
    plan = draw_plan(mm, 5, "mixed", "any", {}, log=lambda *x: None)
    by = {}
    for x in plan.block_log:
        by.setdefault(x["letter"], []).append(x)
    pairs = [v for v in by.values() if len(v) == 2]
    assert len(pairs) >= 20
    for first, second in pairs:
        assert first["font"] != second["font"]
        assert first["bg"] != second["bg"]
        assert first["upper"] != second["upper"]


@needs_song
def test_history_steers_away_from_what_the_last_videos_used(mm):
    base = draw_plan(mm, 7, "mixed", "any", {}, log=lambda *x: None)
    hist = [{"blocks": base.block_log}]
    again = draw_plan(mm, 7, "mixed", "any", {}, log=lambda *x: None, history=hist)
    same = sum(x["font"] == y["font"] for x, y in zip(base.block_log, again.block_log, strict=True))
    assert same <= 6                                          # 52 blocks, 7 fonts: steering removes the repeats
    same_bg = sum(x["bg"] == y["bg"] for x, y in zip(base.block_log[1:], again.block_log[1:], strict=True))
    assert same_bg <= 6


@needs_song
def test_same_seed_and_same_history_rebuild_the_same_plan(mm):
    h = [{"blocks": draw_plan(mm, 9, "mixed", "any", {}, log=lambda *x: None).block_log}]
    a = draw_plan(mm, 11, "mixed", "any", {}, log=lambda *x: None, history=h)
    b = draw_plan(mm, 11, "mixed", "any", {}, log=lambda *x: None, history=h)
    assert a.block_log == b.block_log and a.palette_ids == b.palette_ids


def test_registry_replays_the_history_a_seed_saw(tmp_path):
    db = tmp_path / "r.sqlite"
    base = {"song_sha": "s", "song_name": "n", "intro_variant": "x", "theme": "t", "cast_key": "c", "palette_key": "p",
            "words": [], "out_file": "f", "duration": 1.0}
    for sd in (10, 20, 30):
        registry.record({**base, "seed": sd, "blocks": [{"letter": "A", "font": f"f{sd}"}]}, db)
    assert registry.history_before(999, path=db) == []
    h = registry.history_before(30, path=db)
    assert [r["seed"] for r in h] == [20, 10]
    assert h[0]["blocks"][0]["font"] == "f20"
