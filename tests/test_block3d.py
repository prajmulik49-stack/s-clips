"""Live 3D block (spec v3 M3): planning is deterministic, frames are a pure function of (plan, frame), and the GPU
NV12 pack matches a numpy BT.709 reference. Needs a GL 3.3 context (skipped when the machine has none)."""
import numpy as np
import pytest

import catalog.grammars.animal_toy  # noqa: F401
import catalog.grammars.fruit_round  # noqa: F401
import catalog.grammars.vehicle  # noqa: F401
from engine.block3d import Block3D, commit_plan, plan_block
from engine.render.gl import GL, GLUnavailableError, make_context
from engine.render.toy import ToyRenderer
from engine.unique.store import GenomeStore

W, H = 320, 180


@pytest.fixture(scope="module")
def gl_env():
    try:
        ctx = make_context()
    except GLUnavailableError:
        pytest.skip("no OpenGL 3.3 on this machine")
    ga, gb = GL(W, H, 2, ctx=ctx), GL(W, H, 2, ctx=ctx)
    return ga, gb, ToyRenderer(ga)


def test_plan_is_deterministic_and_seed_sensitive():
    a = plan_block(5, "A", "apple", "fruit_round")
    b = plan_block(5, "A", "apple", "fruit_round")
    c = plan_block(6, "A", "apple", "fruit_round")
    assert (a.stage_g, a.upper_g, a.lower_g, a.obj_g, a.action) == (b.stage_g, b.upper_g, b.lower_g, b.obj_g, b.action)
    assert a.stage_g != c.stage_g and a.obj_g != c.obj_g
    assert a.upper_g != a.lower_g
    assert a.n_frames == round(8 * 30 * 60 / 116)


def test_letters_use_fonts_that_read_as_the_letter():
    from engine.geom.legibility import legible_fonts
    for seed in range(8):
        p = plan_block(seed, "B", "bus", "vehicle")
        stems_up = {f.stem for f in legible_fonts("B")}
        stems_lo = {f.stem for f in legible_fonts("b")}
        assert p.upper_g["font"] in stems_up and p.lower_g["font"] in stems_lo or not (stems_up & stems_lo)


def test_frames_are_pure_functions_of_the_frame_number(gl_env):
    ga, gb, tr = gl_env
    plan = plan_block(3, "C", "cat", "animal_toy")
    blk = Block3D(tr, plan, ga, gb)
    try:
        order = [0, 10, 25, 40, 60, 90, blk.n - 1]
        first = {f: blk.render(f).copy() for f in order}
        again = {f: blk.render(f).copy() for f in reversed(order)}          # different order, same frames
        for f in order:
            assert np.array_equal(first[f], again[f]), f
        assert not np.array_equal(first[10], first[60])
    finally:
        blk.release()


def test_two_blocks_from_the_same_plan_are_identical_and_different_plans_differ(gl_env):
    ga, gb, tr = gl_env
    p1, p2 = plan_block(9, "A", "apple", "fruit_round"), plan_block(10, "A", "apple", "fruit_round")
    b1, b1b, b2 = Block3D(tr, p1, ga, gb), Block3D(tr, p1, ga, gb), Block3D(tr, p2, ga, gb)
    try:
        f = 70
        x, y, z = b1.render(f).copy(), b1b.render(f).copy(), b2.render(f).copy()
        assert np.array_equal(x, y) and not np.array_equal(x, z)
    finally:
        for b in (b1, b1b, b2):
            b.release()


def test_timeline_events_appear_in_order(gl_env):
    ga, gb, tr = gl_env
    blk = Block3D(tr, plan_block(4, "A", "apple", "fruit_round"), ga, gb)
    try:
        assert 0 < blk.f_up_land < blk.f_lo < blk.f_obj < blk.f_cap < blk.f_wipe < blk.n
        assert blk.up_pose(0)["pos"][1] > 3.0 and blk.up_pose(blk.f_up_land + 30)["pos"][1] == 0.0
        assert blk.lo_pose(blk.f_lo - 1)["s"] == 0.0 and blk.lo_pose(blk.f_lo + 12)["s"] > 1.0
        assert blk.obj_pose(blk.f_obj - 1)["s"] == 0.0
        assert blk.obj_pose(blk.f_obj + 20)["s"] == pytest.approx(1.0, abs=0.1)
    finally:
        blk.release()


def test_nv12_pack_matches_a_bt709_reference(gl_env):
    ga, gb, tr = gl_env
    blk = Block3D(tr, plan_block(8, "A", "apple", "fruit_round"), ga, gb)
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
    p1 = plan_block(21, "A", "apple", "fruit_round", st)
    commit_plan(st, p1, "v1")
    assert st.count("object", "apple") == 1 and st.count("stage") == 1 and st.count("letter", "A") == 2
    p2 = plan_block(21, "A", "apple", "fruit_round", st)                # same seed, but history now excludes p1
    assert p2.obj_g != p1.obj_g and p2.stage_g != p1.stage_g
    st.close()
