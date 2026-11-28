"""Uniqueness engine + grammars (spec v3 sections 1 and 3): genome distance, maximin, store, fingerprints, identity."""
import numpy as np
import pytest

import catalog.grammars.animal_toy  # noqa: F401
import catalog.grammars.fruit_round  # noqa: F401
import catalog.grammars.vehicle  # noqa: F401
from catalog.grammars.fruit_round import PALETTES
from engine.geom.grammar import GRAMMARS
from engine.unique import genome as G
from engine.unique.fingerprint import dhash64, hamming, too_similar
from engine.unique.store import GenomeStore, choose

SPEC = G.Spec([G.F("x", 0.0, 10.0), G.C("c", ["a", "b", "c"]), G.H("hue"), G.B("flag")])


def rng(n=1):
    return np.random.Generator(np.random.PCG64(n))


def test_distance_is_zero_for_equal_symmetric_and_within_unit_range():
    g = G.sample(SPEC, rng(1))
    assert G.distance(SPEC, g, g) == 0.0
    for i in range(40):
        a, b = G.sample(SPEC, rng(i)), G.sample(SPEC, rng(i + 100))
        d = G.distance(SPEC, a, b)
        assert 0.0 <= d <= 1.0 and d == pytest.approx(G.distance(SPEC, b, a))


def test_distance_components():
    base = {"x": 0.0, "c": "a", "hue": 0.0, "flag": False}
    w = SPEC.weights.sum()
    assert G.distance(SPEC, base, {**base, "x": 10.0}) == pytest.approx(1.0 * SPEC["x"].w / w)
    assert G.distance(SPEC, base, {**base, "c": "b"}) == pytest.approx(1.0 * SPEC["c"].w / w)
    assert G.distance(SPEC, base, {**base, "flag": True}) == pytest.approx(SPEC["flag"].w / w)


def test_hue_distance_is_circular():
    a = {"x": 0.0, "c": "a", "hue": 0.02, "flag": False}
    near = {**a, "hue": 0.98}                      # 0.04 turn away across the wrap
    far = {**a, "hue": 0.52}                       # opposite on the circle
    assert G.distance(SPEC, a, near) < 0.15 * G.distance(SPEC, a, far)
    assert G.distance(SPEC, a, far) == pytest.approx(SPEC["hue"].w / SPEC.weights.sum())


def test_encode_decode_roundtrip():
    for i in range(20):
        g = G.sample(SPEC, rng(i))
        back = G.decode(SPEC, G.encode(SPEC, g))
        assert back["c"] == g["c"] and back["flag"] == g["flag"]
        assert back["x"] == pytest.approx(g["x"]) and back["hue"] == pytest.approx(g["hue"])


def test_sample_honours_restrictions_and_is_deterministic():
    r = {"x": (2.0, 3.0), "c": ["b"], "hue": [(0.95, 1.05, 2), (0.3, 0.35, 1)], "flag": [False]}
    for i in range(60):
        g = G.sample(SPEC, rng(i), r)
        assert 2.0 <= g["x"] <= 3.0 and g["c"] == "b" and g["flag"] is False
        assert g["hue"] >= 0.95 or g["hue"] <= 0.05 or 0.3 <= g["hue"] <= 0.35
    assert G.sample(SPEC, rng(5), r) == G.sample(SPEC, rng(5), r)


def test_maximin_picks_the_candidate_farthest_from_history():
    hist = np.stack([G.encode(SPEC, {"x": 1.0, "c": "a", "hue": 0.1, "flag": False})])
    near = {"x": 1.2, "c": "a", "hue": 0.11, "flag": False}
    far = {"x": 9.0, "c": "c", "hue": 0.6, "flag": True}
    best, d = G.maximin(SPEC, [near, far], hist)
    assert best is far and d > 0.5
    first, d0 = G.maximin(SPEC, [near, far], np.zeros((0, SPEC.dim)))
    assert first is near and d0 == 1.0


def test_maximin_spreads_selections_better_than_random():
    gr = GRAMMARS["fruit_round"]
    restrict = gr.restrict("apple")

    def spread(k):
        r = rng(3)
        hist = np.zeros((0, gr.spec.dim))
        used = []
        for _ in range(60):
            g, _d = choose(gr.spec, r, hist, restrict, k)
            hist = np.vstack([hist, G.encode(gr.spec, g)[None, :]])
            used.append(g)
        vs = np.stack([G.encode(gr.spec, g) for g in used])
        return min(float(G.distances(gr.spec, vs[i], vs[i + 1:]).min()) for i in range(len(vs) - 1))
    assert spread(8) > spread(1) + 0.03


def test_store_remembers_genomes_and_hashes(tmp_path):
    st = GenomeStore(tmp_path / "r.sqlite")
    spec = GRAMMARS["fruit_round"].spec
    g = G.sample(spec, rng(1), GRAMMARS["fruit_round"].restrict("apple"))
    assert st.history("object", "apple", "fruit_round", spec).shape == (0, spec.dim)
    st.add("object", "apple", "fruit_round", spec, g, dhash=0xDEADBEEF12345678, video="v1")
    st.add("object", "apple", "fruit_round", spec, G.sample(spec, rng(2), GRAMMARS["fruit_round"].restrict("apple")))
    h = st.history("object", "apple", "fruit_round", spec)
    assert h.shape == (2, spec.dim) and st.count("object", "apple") == 2
    assert st.hashes("object", "apple") == [0xDEADBEEF12345678]
    st.close()
    st2 = GenomeStore(tmp_path / "r.sqlite")                       # persisted across processes
    assert st2.history("object", "apple", "fruit_round", spec).shape == (2, spec.dim)
    assert st2.history("object", "cat", "animal_toy", GRAMMARS["animal_toy"].spec).shape[0] == 0


def test_dhash_hamming_and_similarity():
    a = (np.random.default_rng(1).random((96, 96, 3)) * 255).astype(np.uint8)
    b = np.flip(a, axis=1).copy()
    assert hamming(dhash64(a), dhash64(a)) == 0
    assert hamming(dhash64(a), dhash64(b)) > 10
    assert too_similar(dhash64(a), [dhash64(a)]) and not too_similar(dhash64(a), [dhash64(b)])
    assert 0 <= dhash64(a) < 2 ** 64


# ───────────────────────── grammars ─────────────────────────
CASES = [("fruit_round", "apple"), ("fruit_round", "lemon"), ("animal_toy", "cat"), ("animal_toy", "elephant"),
         ("vehicle", "bus"), ("vehicle", "car"), ("vehicle", "truck")]


@pytest.mark.parametrize(("grammar", "word"), CASES)
def test_grammar_objects_are_closed_normalised_and_deterministic(grammar, word):
    gr = GRAMMARS[grammar]
    for i in range(8):
        g = G.sample(gr.spec, rng(i), gr.restrict(word))
        b = gr.build(g, word)
        for p in b.parts:
            assert p.mesh.is_closed_manifold(), (word, p.name)
        m = b.merged()
        lo, hi = m.bbox()
        assert abs(lo[1]) < 1e-3 and hi[1] <= 1.0 + 1e-3                  # standing on y=0, fits the slot
        assert max(hi[1], 0.6 * (hi[2] - lo[2]), 0.9 * (hi[0] - lo[0])) == pytest.approx(1.0, abs=0.02)
        assert lo[1] - 1e-3 <= b.eye_pos[1] <= hi[1] + 1e-3 and b.eye_radius > 0.01
        again = gr.build(g, word).merged()
        assert np.array_equal(m.pos, again.pos) and np.array_equal(m.idx, again.idx)


def test_identity_constraints_hold():
    cat = GRAMMARS["animal_toy"]
    for i in range(60):
        g = G.sample(cat.spec, rng(i), cat.restrict("cat"))
        assert g["species"] == "cat" and g["ear_type"] in ("pointy", "tall_pointy")
        assert g["horn"] == "none" and g["trunk"] == "none" and g["snout_len"] <= 0.05 + 1e-9
    ele = GRAMMARS["animal_toy"]
    for i in range(30):
        g = G.sample(ele.spec, rng(i), ele.restrict("elephant"))
        assert g["trunk"] in ("short", "long") and g["ear_type"] in ("big_round", "floppy")
    bus = GRAMMARS["vehicle"]
    for i in range(60):
        g = G.sample(bus.spec, rng(i), bus.restrict("bus"))
        assert g["kind"] == "bus" and g["win_n"] >= 5 and g["wheel_n"] in (4, 6) and g["cab_len"] >= 0.88
    apple = GRAMMARS["fruit_round"]
    arcs = PALETTES["apple"]["arcs"]
    for i in range(80):
        g = G.sample(apple.spec, rng(i), apple.restrict("apple"))
        h = g["hue1"]
        assert any((a <= h <= b) or (a <= h + 1 <= b) for a, b, *_ in arcs), h           # red / green / yellow families


def test_same_word_objects_differ_and_genomes_are_spread():
    gr = GRAMMARS["animal_toy"]
    r = rng(9)
    hist = np.zeros((0, gr.spec.dim))
    meshes = []
    for _ in range(12):
        g, _d = choose(gr.spec, r, hist, gr.restrict("cat"), 8)
        hist = np.vstack([hist, G.encode(gr.spec, g)[None, :]])
        meshes.append(gr.build(g, "cat").merged().pos.copy())
    sizes = {m.shape[0] for m in meshes}
    assert len(sizes) > 6                                                  # different geometry, not recoloured copies
    vs = hist
    assert min(float(G.distances(gr.spec, vs[i], vs[i + 1:]).min()) for i in range(len(vs) - 1)) > 0.15
