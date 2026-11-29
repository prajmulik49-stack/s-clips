"""M5: footage pool, variants, the 5-rung repeat ladder, shots, and a planner simulation of the ladder."""
import time

import cv2
import numpy as np
import pytest

from engine.core.params import build_context
from engine.core.seedtree import SeedTree
from engine.footage.ladder import ALL_VARIANT_IDS, LadderState, choose, choose_from, choose_state
from engine.footage.pool import Pool, Window
from engine.footage.shot import FootageShot
from engine.footage.variant import BASE_ID, Realised, Variant, all_variants, realise
from engine.unique.store import GenomeStore


def rng(n=1):
    return np.random.Generator(np.random.PCG64(n))


def wins(spec):
    """spec = {clip: n_windows} -> list of Window for word 'apple'."""
    return [Window("apple", clip, f"/x/{clip}_{k}.mp4", float(k), 2.6) for clip, n in spec.items() for k in range(n)]


# ───────────────────────── variants ─────────────────────────
def test_variant_space_is_384_cells_with_unique_ids_that_parse_back():
    vs = all_variants()
    assert len(vs) == 384 == len(ALL_VARIANT_IDS) and len({v.id for v in vs}) == 384
    assert all(Variant.parse(v.id) == v for v in vs[::37]) and Variant.parse(BASE_ID) is None


def test_realised_numbers_stay_inside_their_cell_and_differ_per_micro_seed():
    v = Variant(1, 2, 3, 0, 1)
    vals = []
    for seed in range(10):
        with build_context(SeedTree(seed).node("t/v")):
            r = realise(v)
        vals.append(r)
        assert r.mirror and 1.09 <= r.zoom <= 1.135 and 0.9 <= r.speed <= 0.9667 and -4.5 <= r.hue <= -1.5
    assert len({round(r.zoom, 6) for r in vals}) == 10
    assert realise(None) == Realised()


# ───────────────────────── ladder ─────────────────────────
def test_ladder_walks_rungs_1_2_3_then_4_in_order_with_no_repeat_before_rung_4():
    w = wins({"pexels:A": 2, "pexels:B": 1})
    usage: list[tuple] = []
    r = rng(5)
    rungs, triples = [], []
    for _ in range(3 + 3 * 384 + 5):
        c = choose_from(w, usage, r)
        rungs.append(c.rung)
        triples.append(c.triple)
        usage.append(c.triple)
    assert rungs[:3] == [1, 1, 2]                                     # two clips, then the unused window of a used clip
    assert set(rungs[3:3 + 3 * 384]) == {3}                          # every (window, variant) cell once
    assert len(set(triples[:3 + 3 * 384])) == 3 + 3 * 384            # nothing repeated until the ladder is exhausted
    assert set(rungs[3 + 3 * 384:]) == {4}
    assert triples[3 + 3 * 384] == triples[0]                         # rung 4 = the least recently used triple


def test_empty_pool_gives_the_macro_shot_and_extra_used_blocks_of_one_video_never_collide():
    assert choose_from([], [], rng()).rung == 5
    w = wins({"p:A": 1})
    first = choose_from(w, [], rng(2))
    second = choose_from(w, [], rng(2), extra_used=[first.triple])    # same video, second block of the same word
    assert first.rung == 1 and second.rung == 3 and first.triple != second.triple


def test_ladder_is_deterministic_for_a_seed_and_state_object_matches_the_list_api():
    w = wins({"p:A": 3, "p:B": 2})
    usage = [("p:A", 0.0, BASE_ID), ("p:A", 1.0, "m0z0p0s0g0")]
    a, b = choose_from(w, usage, rng(7)), choose_from(w, usage, rng(7))
    assert a.triple == b.triple
    assert choose_state(w, LadderState.from_usage(usage), rng(7)).triple == a.triple


def test_pool_and_registry_roundtrip(tmp_path):
    st = GenomeStore(tmp_path / "r.sqlite")
    pool = Pool(st)
    w1, w2 = Window("apple", "pexels:1", "a.mp4", 0.0, 2.6, "Pexels", "Ann", "http://x/1"), Window("apple", "pexels:1", "b.mp4", 5.0, 2.6)
    assert pool.add(w1) and pool.add(w2) and not pool.add(w1)       # a window is unique per (word, clip, start)
    assert pool.count("apple") == 2 and pool.words() == {"apple": 2}
    assert pool.windows("apple")[0].author == "Ann"
    pool.record_use(w1, BASE_ID, "v1", ts=1.0)
    pool.record_use(w2, "m1z0p0s0g0", "v1", ts=2.0)
    assert pool.usage("apple") == [("pexels:1", 0.0, BASE_ID, 1.0), ("pexels:1", 5.0, "m1z0p0s0g0", 2.0)]
    c = choose("apple", pool, rng(3))                                 # both windows used (base + variant): next is rung 3
    assert c.rung == 3
    st.close()
    pool2 = Pool(GenomeStore(tmp_path / "r.sqlite"))                  # persisted
    assert pool2.count() == 2 and len(pool2.usage("apple")) == 2


def test_import_v2_reads_approved_windows(tmp_path):
    clip = tmp_path / "x_cut.mp4"
    clip.write_bytes(b"x")
    y = tmp_path / "words.yaml"
    y.write_text(f"words:\n- word: apple\n  stock_clips:\n  - {{path: '{clip.as_posix()}', src: pexels, id: '9', approved: true, author: Bo, page_url: u}}\n"
                 f"  - {{path: '{clip.as_posix()}', src: pixabay, id: '8', approved: false}}\n", "utf-8")
    pool = Pool(GenomeStore(tmp_path / "r.sqlite"))
    assert pool.import_v2(y) == 1 and pool.windows("apple")[0].author == "Bo"


# ───────────────────────── shot ─────────────────────────
@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("clip") / "c.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (96, 64))
    for i in range(40):
        im = np.zeros((64, 96, 3), np.uint8)
        im[:, :, 2] = np.linspace(0, 255, 96)[None, :]                   # red ramp left -> right
        im[:, :, 1] = 40 + i * 5                                          # green grows with time
        vw.write(im)
    vw.release()
    return Window("apple", "t:1", str(p), 0.0, 1.3)


def test_shot_applies_mirror_crop_speed_and_grade_deterministically(clip):
    base = FootageShot(clip, Realised(), 96, 64, 30)
    f0 = base.frame(0)
    assert f0.shape == (64, 96, 3) and f0.dtype == np.uint8
    mir = FootageShot(clip, Realised(mirror=True), 96, 64, 30).frame(0)
    assert mir[:, :, 0].mean(axis=0)[0] > mir[:, :, 0].mean(axis=0)[-1]   # the red ramp is reversed
    zoom = FootageShot(clip, Realised(zoom=1.5), 96, 64, 30).frame(0)
    assert not np.array_equal(zoom, f0)
    fast = FootageShot(clip, Realised(speed=1.1), 96, 64, 30)
    assert not np.array_equal(fast.frame(20), FootageShot(clip, Realised(), 96, 64, 30).frame(20))
    graded = FootageShot(clip, Realised(hue=10.0, sat=1.08, gain=1.05), 96, 64, 30).frame(0)
    assert not np.array_equal(graded, f0)
    s = FootageShot(clip, Realised(zoom=1.1, speed=0.95), 96, 64, 30)
    a = [s.frame(i).copy() for i in (0, 5, 6, 7, 20)]                    # sequential, repeat and seek paths
    b = [FootageShot(clip, Realised(zoom=1.1, speed=0.95), 96, 64, 30).frame(i) for i in (0, 5, 6, 7, 20)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    for sh in (base, fast, s):
        sh.close()


# ───────────────────────── planner simulation ─────────────────────────
def test_planner_simulation_of_the_ladder_reports_rungs_and_is_fast():
    """300 videos x 26 words x 2 passes (the full 5,000-video run is tools/footage_sim.py)."""
    words = [f"w{i}" for i in range(26)]
    pools = {w: wins({f"p:{w}{k}": 2 for k in range(2)}) for w in words}       # 2 clips x 2 windows per word
    for w, ws in pools.items():
        pools[w] = [Window(w, x.clip_id, x.path, x.start, x.length) for x in ws]
    state = {w: LadderState() for w in words}
    r = rng(1)
    counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    worst = 0.0
    for v in range(300):
        t = time.perf_counter()
        extra: dict[str, list[tuple]] = {}
        for w in words:
            for _pass in range(2):                                          # the song sings every word twice
                c = choose_state(pools[w], state[w].copy_with(extra.get(w)), r)
                counts[c.rung] += 1
                extra.setdefault(w, []).append(c.triple)
        for w, ts in extra.items():
            for tr in ts:
                state[w].add(tr)
        worst = max(worst, time.perf_counter() - t)
    assert worst < 2.0                                                      # planner time per video
    assert counts[5] == 0 and counts[1] == 26 * 2 and counts[2] == 26 * 2 and counts[3] > 26 * 2
    assert sum(counts.values()) == 300 * 52


# ───────────────────────── block integration (needs GL) ─────────────────────────
def test_block_shows_the_footage_after_the_wipe_and_stays_a_pure_function_of_the_frame(clip):
    import catalog.grammars
    from engine.creative.block import Block3D
    from engine.render.gl import GL, GLUnavailableError, make_context
    from engine.render.toy import ToyRenderer
    from tests.test_block3d import plan
    catalog.grammars.load_all()
    try:
        ctx = make_context()
    except GLUnavailableError:
        pytest.skip("no OpenGL 3.3 on this machine")
    ga, gb = GL(320, 180, 2, ctx=ctx), GL(320, 180, 2, ctx=ctx)
    tr = ToyRenderer(ga)
    tree, log, p = plan(4, "A", "apple", "fruit_round")
    macro = Block3D(tr, p, tree, log, ga, gb)
    tree2, log2, p2 = plan(4, "A", "apple", "fruit_round")
    shot = FootageShot(clip, Realised(), 320, 180, 60)
    foot = Block3D(tr, p2, tree2, log2, ga, gb, footage=shot)
    try:
        f = min(foot.f_wipe + foot.wipe_len + 6, foot.n - 1)
        a = foot.render(f).copy()
        assert not np.array_equal(a, macro.render(f).copy())             # footage instead of the macro scene
        assert a[::-1, :, 0].mean() > 20 and a[::-1, :, 1].mean() > 20   # the synthetic clip is red + green
        pre = max(foot.f_wipe - 5, 0)
        assert np.array_equal(foot.render(pre), macro.render(pre))      # before the wipe nothing differs
        again = foot.render(f).copy()
        assert np.array_equal(a, again)
    finally:
        macro.release()
        foot.release()
