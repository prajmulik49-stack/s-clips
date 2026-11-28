"""Live 3D block (spec v3 M3): planning is deterministic per seed tree, frames are a pure function of (plan, frame), and the GPU
NV12 pack matches a numpy BT.709 reference. Needs a GL 3.3 context (skipped when the machine has none)."""
import numpy as np
import pytest

import catalog.grammars.animal_toy  # noqa: F401
import catalog.grammars.fruit_round  # noqa: F401
import catalog.grammars.vehicle  # noqa: F401
from engine.core.consts import FPS
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog, identical_fraction
from engine.creative.block import Block3D
from engine.creative.director import commit_plan, plan_block, plan_stage
from engine.render.gl import GL, GLUnavailableError, make_context
from engine.render.toy import ToyRenderer
from engine.unique.store import GenomeStore

W, H = 320, 180
BPM = 116.0


def plan(seed, letter, word, grammar, store=None):
    tree, log = SeedTree(seed), ParamLog()
    sg = plan_stage(tree, store, log)
    return tree, log, plan_block(tree, 0, letter, word, grammar, sg, store, log, BPM)


@pytest.fixture(scope="module")
def gl_env():
    try:
        ctx = make_context()
    except GLUnavailableError:
        pytest.skip("no OpenGL 3.3 on this machine")
    ga, gb = GL(W, H, 2, ctx=ctx), GL(W, H, 2, ctx=ctx)
    return ga, gb, ToyRenderer(ga)


def test_plan_is_deterministic_and_seed_sensitive():
    _, _, a = plan(5, "A", "apple", "fruit_round")
    _, _, b = plan(5, "A", "apple", "fruit_round")
    _, _, c = plan(6, "A", "apple", "fruit_round")
    assert (a.stage_g, a.upper_g, a.lower_g, a.obj_g, a.action, a.motion_g) == (b.stage_g, b.upper_g, b.lower_g, b.obj_g, b.action, b.motion_g)
    assert a.stage_g != c.stage_g and a.obj_g != c.obj_g
    assert a.upper_g != a.lower_g
    assert a.n_frames == pytest.approx(a.timeline.beats * 60.0 / BPM * FPS, abs=1.5)


def test_no_two_entities_share_motion_parameters():
    for seed in range(6):
        _, _, p = plan(seed, "B", "bus", "vehicle")
        m = p.motion_g
        assert m["up"] != m["lo"] and m["up"] != m["obj"] and m["lo"] != m["obj"]


def test_letters_use_fonts_that_read_as_the_letter():
    from engine.geom.legibility import legible_fonts
    for seed in range(8):
        _, _, p = plan(seed, "B", "bus", "vehicle")
        stems_up = {f.stem for f in legible_fonts("B")}
        stems_lo = {f.stem for f in legible_fonts("b")}
        assert p.upper_g["font"] in stems_up and p.lower_g["font"] in stems_lo or not (stems_up & stems_lo)


def test_two_videos_from_different_seeds_pass_the_audit():
    """abc audit-variation: <1 % of creative parameters identical between two videos."""
    logs = []
    for seed in (101, 202):
        tree, log, p = plan(seed, "A", "apple", "fruit_round")
        logs.append(log.to_json())
    frac, same, n = identical_fraction(*logs)
    assert n > 300 and frac < 0.01, (frac, same, n)


def test_frames_are_pure_functions_of_the_frame_number(gl_env):
    ga, gb, tr = gl_env
    tree, log, p = plan(3, "C", "cat", "animal_toy")
    blk = Block3D(tr, p, tree, log, ga, gb)
    try:
        order = [0, 10, 25, 40, 60, 90, blk.n - 1]
        first = {f: blk.render(f).copy() for f in order}
        again = {f: blk.render(f).copy() for f in reversed(order)}          # different order, same frames
        for f in order:
            assert np.array_equal(first[f], again[f]), f
        assert not np.array_equal(first[10], first[60])
    finally:
        blk.release()


def test_two_blocks_from_the_same_seed_are_identical_and_different_seeds_differ(gl_env):
    ga, gb, tr = gl_env
    blocks = []
    try:
        for seed in (9, 9, 10):
            tree, log, p = plan(seed, "A", "apple", "fruit_round")
            blocks.append(Block3D(tr, p, tree, log, ga, gb))
        f = 70
        x, y, z = (b.render(f).copy() for b in blocks)
        assert np.array_equal(x, y) and not np.array_equal(x, z)
    finally:
        for b in blocks:
            b.release()


def test_timeline_events_appear_in_order_on_beats(gl_env):
    ga, gb, tr = gl_env
    tree, log, p = plan(4, "A", "apple", "fruit_round")
    blk = Block3D(tr, p, tree, log, ga, gb)
    try:
        h = blk.f_hit
        assert 0 < h["up"] < h["lo"] < h["obj"] < h["cap"] < blk.f_wipe < blk.n
        assert blk.up_pose(0)["pos"][1] > 1.0                                  # the capital starts above the frame
        assert blk.lo_pose(h["lo"] - 1)["s"] == 0.0 or blk.lo_pose(h["lo"] - 1)["s"] < blk.lo_pose(h["lo"] + 12)["s"]
        assert blk.obj_pose(h["obj"] - 1)["s"] <= blk.obj_pose(h["obj"] + 20)["s"]
        beat = blk.beat
        assert all(abs(f / beat - round(f / beat * 4) / 4) < 0.6 / beat * 4 for f in h.values())   # quantised to beat fractions
    finally:
        blk.release()


def test_nv12_pack_matches_a_bt709_reference(gl_env):
    ga, gb, tr = gl_env
    tree, log, p = plan(8, "A", "apple", "fruit_round")
    blk = Block3D(tr, p, tree, log, ga, gb)
    try:
        f = 60
        rgba = blk.render(f).copy()                                   # bottom row first
        nv12 = blk.render_nv12(f).copy()                              # top row first, (1.5H, W)
        rgb = rgba[::-1, :, :3].astype(np.float64) / 255.0
        y = 16 + 219 * (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])
        assert nv12.shape == (H * 3 // 2, W)
        assert np.abs(nv12[:H].astype(np.float64) - y).mean() < 1.5
        c = rgb.reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3))
        yc = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        u = 128 + 224 * (c[..., 2] - yc) / 1.8556
        v = 128 + 224 * (c[..., 0] - yc) / 1.5748
        uv = nv12[H:].reshape(H // 2, W // 2, 2).astype(np.float64)
        assert np.abs(uv[..., 0] - u).mean() < 2.0 and np.abs(uv[..., 1] - v).mean() < 2.0
    finally:
        blk.release()


def test_committed_genomes_are_avoided_by_the_next_plan(tmp_path):
    st = GenomeStore(tmp_path / "r.sqlite")
    _, _, p1 = plan(21, "A", "apple", "fruit_round", st)
    commit_plan(st, p1, "v1")
    assert st.count("object", "apple") == 1 and st.count("stage") == 1 and st.count("letter", "A") == 2
    _, _, p2 = plan(21, "A", "apple", "fruit_round", st)                # same seed, but history now excludes p1
    assert p2.obj_g != p1.obj_g and p2.stage_g != p1.stage_g
    st.close()
