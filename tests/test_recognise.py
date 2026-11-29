"""M6: every one of the user's 26 song words has a dedicated grammar, builds pass the structural checks, and the identity rules actually
discriminate (own word accepted, other words rejected)."""
import numpy as np
import pytest

import catalog.grammars
from engine.core.seedtree import SeedTree
from engine.geom import primitives as prim
from engine.geom.grammar import GRAMMARS
from engine.geom.recognise import analyse, check, check_analysed, descriptors, rules_for, view_mask
from engine.lexicon import load_lexicon
from engine.unique import genome as G
from tools.identity_survey import SONG

catalog.grammars.load_all()
LEX = load_lexicon()


def entry(word):
    return LEX.match(word)[0]


def sample_builds(word, n, seed=3):
    ent = entry(word)
    gr = GRAMMARS[ent.grammar]
    tree = SeedTree(seed)
    rng = tree.node(f"t/{word}").rng
    return [(gr.build(g, ent.word, tree.node(f"t/{word}/{i}")), g) for i, g in enumerate(G.sample(gr.spec, rng, gr.restrict(ent.word)) for _ in range(n))]


def test_all_26_song_words_have_a_dedicated_known_grammar_and_identity_rules():
    assert len(SONG) == 26
    for w in SONG:
        e = entry(w)
        assert e.known and e.grammar != "generic_toy", w
        assert e.grammar in GRAMMARS, w
        assert rules_for(w) is not None, f"no identity rules for {w}"


def test_song_letters_are_a_to_z_in_order():
    assert [entry(w).letter for w in SONG] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@pytest.mark.parametrize("word", SONG)
def test_builds_are_valid_and_read_as_the_word(word):
    builds = sample_builds(word, 8)
    gr = GRAMMARS[entry(word).grammar]
    failed = [b.meta["recognition"] for b, _g in builds if b.meta["recognition"]]
    assert len(failed) <= 1, (word, failed[:2])                       # redraw makes failures rare, never silent
    for b, _g in builds:
        assert gr.verify(b) == [], (word, gr.verify(b))
        assert b.meta["recognition_tries"] >= 1


@pytest.mark.parametrize("word", ["apple", "eagle", "guitar", "octopus", "rocket", "kangaroo"])
def test_same_genome_different_micro_seed_gives_a_different_object_and_same_seed_the_same(word):
    ent = entry(word)
    gr = GRAMMARS[ent.grammar]
    g = G.sample(gr.spec, np.random.Generator(np.random.PCG64(5)), gr.restrict(ent.word))
    tree = SeedTree(2)
    a = gr.build(g, ent.word, tree.node("m/a")).merged().pos
    a2 = gr.build(g, ent.word, SeedTree(2).node("m/a")).merged().pos
    b = gr.build(g, ent.word, tree.node("m/b")).merged().pos
    assert np.array_equal(a, a2) and (a.shape != b.shape or not np.array_equal(a, b))


def test_identity_rules_accept_their_own_word_and_reject_the_others():
    """Cross-word matrix on a small sample: own-word acceptance high, other-word acceptance (almost) zero."""
    n = 3
    own, other, tot_o = 0, 0, 0
    for w in SONG:
        for b, _g in sample_builds(w, n, seed=9):
            an = analyse(b)
            for w2 in SONG:
                ok = not check_analysed(an, w2)
                if w2 == w:
                    own += ok
                else:
                    other += ok
                    tot_o += 1
    assert own / (n * len(SONG)) >= 0.9
    assert other / tot_o <= 0.01


def test_known_wrong_shapes_are_rejected():
    snake = sample_builds("snake", 1)[0][0]
    apple = sample_builds("apple", 1)[0][0]
    assert check(snake, "eagle") and check(snake, "car") and check(apple, "guitar") and check(apple, "snake")


def test_silhouette_descriptors_are_sane():
    s = prim.sphere(1.0, 24, 32)
    mask, ew, eh = view_mask(s.pos, s.idx, 0, 1)
    d = descriptors(mask, ew, eh)
    assert d["aspect"] == pytest.approx(1.0, abs=0.01) and d["solidity"] > 0.97 and d["holes"] == 0 and d["symmetry"] > 0.97
    ring = prim.lathe(np.array([[0.6, -0.1], [1.0, -0.1], [1.0, 0.1], [0.6, 0.1]]), 32, cap_ends=False)
    big = prim.sphere(1.0, 12, 16)
    assert big.n_triangles and ring.n_triangles
    box = prim.rounded_box(2.0, 1.0, 1.0, 0.1)
    mask, ew, eh = view_mask(box.pos, box.idx, 0, 1)
    assert descriptors(mask, ew, eh)["aspect"] == pytest.approx(2.0, abs=0.02)
