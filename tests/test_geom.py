"""Geometry kernel (spec v3 section 2): every primitive is a closed, outward-wound manifold with sane normals/bounds."""
import numpy as np
import pytest
from shapely.geometry import Polygon

from engine.geom import face, ops
from engine.geom import primitives as P
from engine.geom.legibility import reads_as
from engine.geom.mesh import Mesh, merge, mirror_x, transform
from engine.geom.text import extrude_polygon, font_paths, glyph_geometry, has_glyph, letter_mesh
from engine.geom.xform import compose, rot, scale, translate


def path_tube():
    return P.tube(np.array([[0, 0, 0], [0, 1, 0], [1, 2, 0], [2, 2, 1]], float), lambda u: 0.2 * (1 - 0.8 * u), 12)


CASES = {
    "sphere": (lambda: P.sphere(1.0, 40, 64), 4 / 3 * np.pi, 0.01),
    "capsule": (lambda: P.capsule(0.5, 1.5), np.pi * 0.25 * 1.5 + 4 / 3 * np.pi * 0.125, 0.02),
    "ellipsoid": (lambda: P.superellipsoid(1, 2, 0.5, 1, 1, 40, 64), 4 / 3 * np.pi * 1 * 2 * 0.5, 0.01),
    "box": (lambda: P.rounded_box(1, 2, 3, 0.3), None, None),
    "lathe": (lambda: P.lathe(np.array([[0, 0], [1, 0.2], [0.8, 1], [0, 1.2]]), 24), None, None),
    "tube": (path_tube, None, None),
    "pinched": (lambda: P.superellipsoid(1, 1, 1, 2.0, 2.0), None, None),
}


@pytest.mark.parametrize("name", list(CASES))
def test_primitive_is_a_closed_outward_manifold(name):
    make, vol, tol = CASES[name]
    m = make()
    assert m.is_closed_manifold(), f"{name} has boundary / non-manifold edges"
    assert m.signed_volume() > 0, f"{name} faces point inward"
    if vol is not None:
        assert m.signed_volume() == pytest.approx(vol, rel=tol)


@pytest.mark.parametrize("name", ["sphere", "capsule", "ellipsoid", "box"])
def test_normals_are_unit_length_and_point_outward(name):
    m = CASES[name][0]().with_normals()
    assert np.allclose(np.linalg.norm(m.nrm, axis=1), 1.0, atol=1e-4)
    centre = m.pos.mean(0)
    assert (np.einsum("ij,ij->i", m.pos - centre, m.nrm) > -1e-3).mean() > 0.98


def test_bounding_boxes_match_the_requested_size():
    assert P.rounded_box(1, 2, 3, 0.3).size() == pytest.approx([1, 2, 3], abs=1e-4)
    assert P.capsule(0.5, 1.5).size() == pytest.approx([1.0, 2.5, 1.0], abs=0.02)
    assert P.superellipsoid(1, 2, 0.5).size() == pytest.approx([2, 4, 1], abs=0.05)


def test_transform_scales_volume_and_a_mirror_keeps_faces_outward():
    s = P.sphere(1.0)
    v = s.signed_volume()
    assert transform(s, scale(2, 3, 4)).signed_volume() == pytest.approx(v * 24, rel=1e-4)
    mir = transform(s, scale(-1, 1, 1))
    assert mir.signed_volume() > 0 and mir.is_closed_manifold()
    moved = transform(s, compose(translate(5, 0, 0), rot("y", 40)))
    assert moved.signed_volume() == pytest.approx(v, rel=1e-4)
    assert moved.pos.mean(0) == pytest.approx([5, 0, 0], abs=1e-3)


def test_merge_and_mirror_x_keep_every_triangle():
    a, b = P.sphere(1.0, 10, 16), P.rounded_box(1, 1, 1)
    m = merge([a, b])
    assert m.n_triangles == a.n_triangles + b.n_triangles and m.n_vertices == a.n_vertices + b.n_vertices
    assert m.is_closed_manifold()
    mm = mirror_x(transform(a, translate(2, 0, 0)))
    assert mm.n_triangles == 2 * a.n_triangles and mm.pos[:, 0].min() < -1.5


def test_noise_displace_keeps_topology_and_stays_within_amplitude():
    s = P.sphere(1.0, 24, 40)
    n = P.noise_displace(s, freq=2.0, amp=0.1, seed=3)
    assert n.is_closed_manifold() and (n.idx == s.idx).all()
    r = np.linalg.norm(n.pos, axis=1)
    assert r.min() >= 0.88 and r.max() <= 1.12 and r.std() > 0.01
    assert not np.allclose(n.pos, P.noise_displace(s, 2.0, 0.1, seed=4).pos)


def test_value_noise_is_smooth_bounded_and_deterministic():
    p = np.random.default_rng(1).uniform(-5, 5, (500, 3))
    a = P.value_noise3(p, 7)
    assert a.min() >= -1.0001 and a.max() <= 1.0001 and np.array_equal(a, P.value_noise3(p, 7))
    assert np.abs(P.value_noise3(p + 1e-4, 7) - a).max() < 0.01


def test_extruded_square_with_a_hole_is_closed_with_the_expected_volume():
    poly = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], [[(1, 1), (1, 3), (3, 3), (3, 1)]])
    m = extrude_polygon(poly, depth=1.0, bevel=0.2, steps=4)
    assert m.is_closed_manifold() and m.signed_volume() > 0
    full = poly.area * 1.0
    assert 0.85 * full < m.signed_volume() < full                  # bevels remove a little material
    assert m.size() == pytest.approx([4, 4, 1], abs=0.02)


def test_googly_eye_parts_are_closed_and_the_pupil_stays_inside_the_eye():
    from engine.core.params import build_context
    from engine.core.seedtree import SeedTree
    from engine.creative.eyes import draw_eye_style
    for seed in range(6):
        with build_context(SeedTree(seed).node("t/eye")):
            style = draw_eye_style("eyes")
        for off in ((0, 0), (1, 1), (-1, 0.5)):
            white, pupil, hl = face.googly_eye(0.1, style, off)
            for m in (white, pupil, hl):
                assert m.is_closed_manifold() and m.signed_volume() > 0
            assert abs(pupil.pos[:, 0].max()) <= 0.1 + 1e-6 and abs(pupil.pos[:, 0].min()) <= 0.1 + 1e-6


# ───────────────────────── operators (spec v3 section 0: compositional recipes) ─────────────────────────
OPS_CASES = {
    "bend": lambda m: ops.bend(m, 1, 40.0, 0), "twist": lambda m: ops.twist(m, 1, 60.0), "taper": lambda m: ops.taper(m, 1, 0.4),
    "inflate": lambda m: ops.inflate(m, 0.08), "squash": lambda m: ops.squash(m, 1, 0.7),
}


@pytest.mark.parametrize("name", list(OPS_CASES))
def test_operators_keep_topology_closure_and_move_anchors(name):
    base = P.superellipsoid(0.6, 1.0, 0.5, 1, 1, 24, 36)
    base.anchors["side"] = np.array([0.5, 0.8, 0.2], np.float32)
    out = OPS_CASES[name](base)
    assert (out.idx == base.idx).all() and out.is_closed_manifold() and out.signed_volume() > 0
    assert np.isfinite(out.pos).all() and not np.allclose(out.pos, base.pos)
    assert not np.allclose(out.anchors["side"], base.anchors["side"])        # anchors follow the deformation


def test_radial_repeat_makes_n_copies():
    petal = transform(P.sphere(0.3, 10, 16), translate(0.8, 0, 0))
    ring = ops.radial_repeat(petal, 5, 1)
    assert ring.n_triangles == 5 * petal.n_triangles and ring.is_closed_manifold()


def test_recipes_are_deterministic_per_node_and_validated():
    from engine.core.params import build_context
    from engine.core.seedtree import SeedTree
    from engine.core.variation import ParamLog
    from engine.creative.recipe import apply_recipe, draw_recipe, sane, shape_with_recipe
    base = P.superellipsoid(0.6, 1.0, 0.5, 1, 1, 24, 36)

    def make(seed):
        log = ParamLog()
        with build_context(SeedTree(seed).node("t/r"), log):
            m, rec = shape_with_recipe(base, ["bend", "twist", "taper", "inflate", "squash"], "r", 0.8, [0, 1, 2])
        return m, rec, log
    a, ra, la = make(4)
    b, rb, lb = make(4)
    c, rc, _ = make(5)
    assert np.array_equal(a.pos, b.pos) and ra == rb and la.values == lb.values
    assert not np.array_equal(a.pos, c.pos)
    assert sane(base, a) and a.is_closed_manifold()
    with build_context(SeedTree(1).node("t/r2")):
        rec = draw_recipe(["bend", "twist"], "r2", 1.0, [1])
    assert 2 <= len(rec) <= 6 and np.isfinite(apply_recipe(base, rec).pos).all()


# ───────────────────────── letters ─────────────────────────
FONTS = font_paths()


@pytest.mark.skipif(not FONTS, reason="no fonts")
@pytest.mark.parametrize("ch", list("BOgAiQxMWRSa"))
def test_every_font_gives_closed_letters(ch):
    n = 0
    for f in FONTS:
        if not has_glyph(f, ch):
            continue
        m = letter_mesh(f, ch)
        assert m is not None, (f.stem, ch)
        assert m.is_closed_manifold() and m.signed_volume() > 0, (f.stem, ch)
        assert m.size()[2] == pytest.approx(0.28, abs=0.01)
        n += 1
    assert n >= 5


@pytest.mark.skipif(not FONTS, reason="no fonts")
def test_letter_is_normalised_and_the_eye_anchor_lies_on_the_glyph():
    from shapely.geometry import Point
    for f in FONTS[:4]:
        m = letter_mesh(f, "B")
        lo, hi = m.bbox()
        assert abs(lo[1]) < 0.05 and 0.85 < hi[1] < 1.25           # baseline at 0, cap height ~1
        assert abs((lo[0] + hi[0]) / 2) < 0.02                     # centred on x
        ex, ey = m.anchors["eye"][:2]
        from shapely import affinity
        g = glyph_geometry(str(f), "B")
        from engine.geom.text import cap_height
        s = 1.0 / cap_height(f)
        minx, _, maxx, _ = g.bounds
        g = affinity.scale(affinity.translate(g, -(minx + maxx) / 2, 0), s, s, origin=(0, 0))
        assert g.buffer(0.05).contains(Point(ex, ey))


@pytest.mark.skipif(not FONTS, reason="no fonts")
def test_b_has_two_counters_and_i_has_a_dot():
    f = FONTS[0]
    assert len(glyph_geometry(str(f), "B").interiors) == 2
    assert len(glyph_geometry(str(f), "i").geoms) == 2


def test_letter_geometry_is_deterministic():
    if not FONTS:
        pytest.skip("no fonts")
    a, b = letter_mesh(FONTS[0], "R"), letter_mesh(FONTS[0], "R")
    assert np.array_equal(a.pos, b.pos) and np.array_equal(a.idx, b.idx)


def test_reads_as_accepts_lookalikes_but_not_other_letters():
    assert reads_as("B", "B") and reads_as("Pp", "p") and reads_as("S", "s") and reads_as("I", "l")
    assert not reads_as("6", "B") and not reads_as("", "A") and not reads_as("D", "P")


def test_mesh_edge_analysis_detects_an_open_surface():
    m = P.lathe(np.array([[1, 0], [1, 1]]), 12, cap_ends=False)    # an open tube
    assert not m.is_closed_manifold()
    assert isinstance(m, Mesh)
