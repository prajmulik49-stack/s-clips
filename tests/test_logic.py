"""Pure-logic tests: stock selection, song block clock, Poly Pizza licence rules, env aliases."""
import numpy as np
import pytest

from engine.assets import polypizza
from engine.compose.block import BeatClock
from engine.pipeline import block_clock, word_id_for
from engine.qa.determinism import sample_frames
from engine.stock import library
from engine.stock.clients import Candidate


def cand(src, id_, page, tags="", dur=10.0, rank=0):
    return Candidate(src, id_, "http://x", page, "a", 1920, 1080, dur, tags, rank)


def test_stock_pick_requires_word_match_and_skips_children():
    cs = [cand("pexels", "1", "https://pexels.com/video/red-apples-1/", rank=0),
          cand("pexels", "2", "https://pexels.com/video/baby-eating-apple-2/", rank=1),
          cand("pixabay", "3", "https://pixabay.com/x", tags="fruit, salad", rank=0),
          cand("pixabay", "4", "https://pixabay.com/y", tags="apple, fruit", rank=1),
          cand("pexels", "5", "https://pexels.com/video/apple-short-5/", dur=1.0)]
    got = library.pick("apple", "food", cs, k=3)
    ids = [(c.src, c.id) for c in got]
    assert ids == [("pexels", "1"), ("pixabay", "4")]            # kid clip, off-topic, too-short dropped
    assert all(c.matched for c in got)


def test_stock_pick_unmatched_fallback_is_flagged():
    cs = [cand("pexels", "9", "https://pexels.com/video/something-9/")]
    got = library.pick("zipper", "object", cs, k=2)
    assert len(got) == 1 and not got[0].matched                  # recorded UNAPPROVED by build_word


def test_stock_pick_is_deterministic():
    cs = [cand("pixabay", str(i), f"https://p/{i}", tags="apple", rank=i % 3) for i in range(8)]
    a = [c.id for c in library.pick("apple", "food", cs, 2)]
    b = [c.id for c in library.pick("apple", "food", list(reversed(cs)), 2)]
    assert a == b


def test_block_clock_stretches_to_fit_and_falls_back():
    class B:
        def __init__(self, d):
            self.duration_s = d
    clock, n = block_clock(B(4.3), 30, 114.58, 2)                 # near nominal (4.19 s): fit exactly
    assert n == round(4.3 * 30) and clock.frames_per_beat * 8 == pytest.approx(n)
    clock, n = block_clock(B(5.8), 30, 114.58, 2)                 # long intro line: nominal tempo
    assert n == round(2 * 4 * 30 * 60 / 114.58)
    assert clock.f(8) == n


def test_beat_clock_never_drifts():
    c = BeatClock(30, 15.71)
    assert [c.f(k) for k in (0, 4, 8, 16)] == [0, 63, 126, 251]
    assert BeatClock(30, 15.0).f(16) == 240


def test_word_ids():
    assert word_id_for("X", "x-ray") == "x_x_ray" and word_id_for("A", "apple") == "a_apple"


def test_polypizza_licence_rules():
    res = [{"ID": "a", "Title": "Igloo", "Licence": "CC-BY 3.0", "Tri Count": 900, "Download": "u"},
           {"ID": "b", "Title": "Igloo big", "Licence": "CC0 1.0", "Tri Count": 5000, "Download": "u"},
           {"ID": "c", "Title": "Igloo", "Licence": "Proprietary", "Tri Count": 10, "Download": "u"},
           {"ID": "d", "Title": "Igloo", "Licence": "CC0 1.0", "Tri Count": 900000, "Download": "u"}]
    assert polypizza.choose(res, "igloo")["ID"] == "b"  # CC0 wins; unknown licence + huge mesh out


def test_sample_frames_spread_includes_ends():
    f = sample_frames(251, 12)
    assert f[0] == 0 and f[-1] == 250 and len(f) == 12 and f == sorted(set(f))
    assert sample_frames(5, 12) == [0, 1, 2, 3, 4]
    assert np.all(np.diff(f) > 0)


def test_env_key_aliases(monkeypatch):
    from engine import env
    monkeypatch.setattr(env, "_dotenv", lambda: {})          # ignore the real .env
    monkeypatch.delenv("POLY_PIZZA_KEY", raising=False)
    monkeypatch.setenv("POLY_PIZZA", "abc")
    assert env.key("POLY_PIZZA_KEY") == "abc"                 # spec name resolves via the user's alias
    monkeypatch.setenv("POLY_PIZZA_KEY", "xyz")
    assert env.key("POLY_PIZZA_KEY") == "xyz"                 # canonical name wins
