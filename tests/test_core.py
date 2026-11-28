"""Spec v3 section 0 infrastructure: seed tree independence, P() semantics, variation log + audit, no-creative-constants lint."""
import json
import sys
from pathlib import Path

import numpy as np

from engine.core.params import P, Param, build_context
from engine.core.seedtree import SeedTree
from engine.core.variation import ParamLog, audit, identical_fraction

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.lint_creative_constants import scan  # noqa: E402


def test_seed_tree_nodes_are_deterministic_and_independent_of_draw_order():
    a, b = SeedTree(5), SeedTree(5)
    x1 = a.node("video/block/1/object").rng.random(3)
    a.node("video/block/2/object").rng.random(1000)                 # drawing elsewhere must not matter
    b.node("video/block/2/object").rng.random(7)
    x2 = b.node("video/block/1/object").rng.random(3)
    assert np.array_equal(x1, x2)
    assert not np.array_equal(x1, SeedTree(6).node("video/block/1/object").rng.random(3))
    assert not np.array_equal(x1, SeedTree(5).node("video/block/1/letter").rng.random(3))


def test_streams_per_parameter_name_are_independent():
    n = SeedTree(1).node("t/x")
    assert n.stream("a") is n.stream("a") and not np.array_equal(SeedTree(1).node("t/x").stream("a").random(4), SeedTree(1).node("t/x").stream("b").random(4))


def test_p_is_a_descriptor_outside_and_samples_inside_a_context():
    d = P((0.5, 2.0), "k")
    assert isinstance(d, Param) and d.kind == "f" and (d.lo, d.hi) == (0.5, 2.0)
    assert P(["a", "b"], "c").kind == "c" and P.flag("f").kind == "b" and P.hue([(0.0, 0.5)], "h").kind == "h" and P((1, 4), "i", integer=True).kind == "i"
    log = ParamLog()
    with build_context(SeedTree(3).node("t/n"), log):
        v = P((0.5, 2.0), "k")
        v2 = P((0.5, 2.0), "k")                                    # same name twice -> an independent second draw
        h = P.hue([(0.9, 1.1)], "h")
        i = P((1, 4), "i", integer=True)
        c = P(["a", "b", "c"], "c")
    assert 0.5 <= v < 2.0 and v != v2 and 0.0 <= h < 1.0 and (h >= 0.9 or h <= 0.1)
    assert isinstance(i, int) and 1 <= i <= 4 and c in "abc"
    assert {"t/n/k", "t/n/k#1", "t/n/h", "t/n/i", "t/n/c"} <= set(log.values)
    with build_context(SeedTree(3).node("t/n")):                   # same node -> same values
        assert P((0.5, 2.0), "k") == v


def test_restrict_accepts_ranges_lists_arcs_and_descriptors():
    r = np.random.Generator(np.random.PCG64(1))
    f = P((0.0, 10.0), "x")
    assert all(2.0 <= f.sample(r, (2.0, 3.0)) <= 3.0 for _ in range(30))
    assert all(f.sample(r, P((7.0, 8.0), "y")) >= 7.0 for _ in range(30))
    h = P.hue([(0.0, 1.0)], "h")
    assert all(0.28 <= h.sample(r, [(0.3, 0.32, 1)]) <= 0.32 for _ in range(30))
    assert P.flag("b").sample(r, [False]) is False


def test_audit_counts_only_continuous_parameters_and_flags_copies(tmp_path):
    rng = np.random.default_rng(0)
    a = {"params": {f"video/p{i}": float(rng.random()) for i in range(400)} | {"video/flag": True, "video/kind": "x", "music/bpm": 116.0}}
    b = {"params": {f"video/p{i}": float(rng.random()) for i in range(400)} | {"video/flag": True, "video/kind": "x", "music/bpm": 116.0}}
    frac, same, n = identical_fraction(a, b)
    assert n == 400 and same == 0 and frac == 0.0                  # music/ excluded, discrete ignored
    c = {"params": dict(a["params"])}
    assert identical_fraction(a, c)[0] == 1.0
    for name, d in (("a", a), ("b", b), ("c", c)):
        (tmp_path / f"{name}.json").write_text(json.dumps(d), "utf-8")
    ok, bad = audit(tmp_path / "a.json", tmp_path / "b.json"), audit(tmp_path / "a.json", tmp_path / "c.json")
    assert ok["ok"] and not bad["ok"] and ok["discrete_collisions"] == 2


def test_lint_flags_creative_literals_but_accepts_p_calls(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("def f():\n    return 0.37 * 2\n\ndef g():\n    return (0.2, 0.4, 0.9)\n", "utf-8")
    good = tmp_path / "good.py"
    good.write_text("from engine.core.params import P\n\ndef f():\n    return P((0.2, 0.4), 'x') * 2\n", "utf-8")
    assert scan([bad]) and not scan([good])


def test_creative_layer_and_grammars_are_free_of_creative_constants():
    findings = scan([ROOT / "engine" / "creative", ROOT / "catalog" / "grammars"])
    assert findings == [], findings[:10]
