"""Lexicon extension from the songs of music/: multi-word names stay one object, every word has a grammar and identity rules, emoji_extrude builds
keep the emoji silhouette, and the lyric finder reads multi-word names and misheard letters."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import catalog.grammars
from engine.core.seedtree import SeedTree
from engine.emoji import emoji_index, find_emoji, layers
from engine.geom.grammar import GRAMMARS
from engine.geom.recognise import check, rules_for
from engine.lexicon import load_lexicon
from engine.music.lyrics import find_lyric_blocks
from engine.unique import genome as G

catalog.grammars.load_all()
LEX = load_lexicon()
ROOT = Path(__file__).resolve().parent.parent


def tok(text, s):
    return {"text": text, "s": s, "e": s + 0.3, "p": 0.9}


def line(letter, name, t, is_form="is"):
    out = [tok(letter, t), tok(is_form, t + 0.5), tok("for", t + 0.9)]
    out += [tok(w, t + 1.4 + 0.3 * i) for i, w in enumerate(name.split())]
    out += [tok("Ding,", t + 3.0), tok("ding", t + 3.3)]
    return out


def test_every_word_has_a_known_grammar_identity_rules_and_a_valid_emoji_if_it_uses_one():
    assert len(LEX.entries) >= 390
    for e in LEX.entries:
        assert e.grammar in GRAMMARS, e.word
        assert rules_for(e.build_as or e.word, e.grammar) is not None or e.grammar == "generic_toy", e.word
        assert rules_for(e.word, e.grammar) is not None or e.grammar == "generic_toy", e.word
        if e.grammar == "emoji_extrude":
            assert e.emoji and (ROOT / "assets/emoji/noto/2D/svg" / f"emoji_u{e.emoji.replace('-', '_')}.svg").exists(), e.word


def test_multi_word_names_are_single_objects_built_as_their_kind():
    for name, kind, grammar in (("ice cream truck", "truck", "vehicle"), ("yellow bus", "bus", "vehicle"), ("fire truck", "truck", "vehicle"), ("teddy bear", "bear", "animal_toy")):
        e = LEX.by_word[name.replace(" ", "")]
        assert e.word == name and e.build_as == kind and e.grammar == grammar
    for name in ("x marks the spot", "jack in the box", "x-ray fish", "koi fish"):
        assert LEX.match(name)[0].word == name and LEX.match(name)[0].known


def test_lyric_finder_keeps_whole_names_and_settles_letters_in_alphabet_order():
    words = line("I", "ice cream truck", 0) + line("J", "jack in the box", 5) + line("K", "night", 10) + line("L", "lifeguard", 15, "is") \
        + line("X", "x marks the spot", 20) + [tok("N's", 25), tok("for", 25.5), tok("nut", 26), tok("Crack,", 27), tok("crack", 27.3)]
    bl = find_lyric_blocks(words, LEX)
    assert [(b.letter, b.word) for b in bl][:5] == [("I", "ice cream truck"), ("J", "jack in the box"), ("K", "knight"), ("L", "lifeguard"), ("X", "x marks the spot")]
    assert bl[-1].word == "nut" and bl[-1].t_sfx is not None                       # the "N's for nut" form
    assert bl[0].t_word > bl[0].t_is and bl[0].entry.build_as == "truck"


def test_misheard_sung_letter_does_not_break_the_alphabet_order():
    words = line("L", "lamp", 0) + line("N", "mouse", 5) + line("N", "nail", 10)             # the singer's "M" was transcribed as "N"
    bl = find_lyric_blocks(words, LEX)
    assert [b.letter for b in bl] == ["L", "M", "N"] and len({b.pass_index for b in bl}) == 1


def test_emoji_lookup_and_layers():
    assert find_emoji("ant") == "1f41c" and find_emoji("birthday cake") and find_emoji("fire engine")
    assert len(emoji_index()) > 1000
    ls = layers("1f41c")
    allx = [p.bounds for layer in ls for p in ([layer.geom] if layer.geom.geom_type == "Polygon" else layer.geom.geoms)]
    assert len(ls) >= 5 and max(b[3] for b in allx) - min(b[1] for b in allx) == pytest.approx(1.0, abs=0.35)


@pytest.mark.parametrize("word", ["ant", "owl", "pizza", "dice", "cake", "x marks the spot", "reindeer", "hen"])
def test_emoji_extrude_keeps_the_emoji_silhouette_and_varies_per_build(word):
    e = LEX.match(word)[0]
    gr = GRAMMARS["emoji_extrude"]
    rng = np.random.Generator(np.random.PCG64(3))
    tree = SeedTree(4)
    sigs = set()
    for i in range(3):
        g = G.sample(gr.spec, rng)
        b = gr.build(g, e.word, tree.node(f"t/{word}/{i}"))
        assert b.meta["recognition"] == [] and check(b, e.word) == []
        assert {p.name for p in b.parts} == {"outline", "layer"} and b.meta["emoji"] == e.emoji
        sigs.add(round(float(b.merged().pos.sum()), 3))
    assert len(sigs) == 3


def test_new_dedicated_words_build_as_their_kind_and_pass_their_rules():
    for word in ("kitten", "pony", "taxi", "ice cream truck", "yellow bus", "ukulele", "falcon", "teddy bear"):
        e = LEX.match(word)[0]
        gr = GRAMMARS[e.grammar]
        rng = np.random.Generator(np.random.PCG64(5))
        g = G.sample(gr.spec, rng, gr.restrict(e.build_as))
        b = gr.build(g, e.build_as, SeedTree(6).node(f"k/{word}"))
        assert b.meta["recognition"] == [], (word, b.meta["recognition"])


def test_vocab_harvest_is_covered_if_present():
    p = ROOT / ".work" / "vocab.json"
    if not p.exists():
        pytest.skip("run tools/harvest_vocab.py first")
    names = json.loads(p.read_text("utf-8"))["vocab"]
    kept = [n for n in names if n not in {"belle", "bending", "blocks", "cool to check it's", "ink and", "ivus", "l", "mini", "nectar", "over", "seabird", "vol", "yo", "yooka"}]
    missing = [n for n in kept if LEX.match(n)[0].known is False and n not in {"e-gretts", "opussum", "ugly fruit", "ukulele string", "night", "ironing bar"}]
    assert missing == []
    yml = yaml.safe_load((ROOT / "catalog" / "lexicon.yaml").read_text("utf-8"))["words"]
    assert len({e["word"] for e in yml}) == len(yml)
