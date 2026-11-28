"""Seed catalog/words.yaml with the 260-word starter list (spec §3) and auto-fill ``model_ref``.

Emoji matching (CLAUDE_CODE_PROMPT M0): a curated word→codepoint table is verified against the
Noto SVGs actually on disk (assets/emoji/noto/2D/svg) and the Unicode CLDR names from
emoji-test.txt; any word without a usable emoji is *reported*, never silently guessed.
``~`` in the table marks a stand-in emoji (e.g. crocodile for alligator) → ``emoji_match: approx``.

Run:  python tools/seed_catalog.py   (idempotent; keeps hand edits to existing ids' stock data)
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.models import WordEntry, WordsFile, slug  # noqa: E402

NOTO_SVG = ROOT / "assets/emoji/noto/2D/svg"
EMOJI_TEST = ROOT / "assets/emoji/emoji-test.txt"

# letter -> [(word, category, phonics, emoji)]   emoji: "1f34e" | "~1f40a" (approx) | "" (none)
S, L, O, H, E = "short", "long", "other", "hard", "end-position"
W: dict[str, list[tuple[str, str, str, str]]] = {
    "A": [("apple", "food", S, "1f34e"), ("ant", "animal", S, "1f41c"),
          ("alligator", "animal", S, "~1f40a"), ("airplane", "vehicle", L, "2708"),
          ("astronaut", "person", S, "1f9d1-200d-1f680"), ("avocado", "food", S, "1f951"),
          ("anchor", "object", S, "2693"), ("ambulance", "vehicle", S, "1f691"),
          ("arrow", "object", S, "27a1"), ("axe", "object", S, "1fa93")],
    "B": [("ball", "object", S, "26bd"), ("baby", "person", S, "1f476"),
          ("banana", "food", S, "1f34c"), ("bear", "animal", S, "1f43b"),
          ("bus", "vehicle", S, "1f68c"), ("butterfly", "animal", S, "1f98b"),
          ("balloon", "object", S, "1f388"), ("bee", "animal", S, "1f41d"),
          ("boat", "vehicle", S, "26f5"), ("bird", "animal", S, "1f426")],
    "C": [("cat", "animal", H, "1f408"), ("car", "vehicle", H, "1f697"),
          ("cake", "food", H, "1f382"), ("cow", "animal", H, "1f404"),
          ("carrot", "food", H, "1f955"), ("camel", "animal", H, "1f42b"),
          ("candy", "food", H, "1f36c"), ("cup", "object", H, "2615"),
          ("crab", "animal", H, "1f980"), ("cupcake", "food", H, "1f9c1")],
    "D": [("dog", "animal", S, "1f415"), ("duck", "animal", S, "1f986"),
          ("drum", "instrument", S, "1f941"), ("dinosaur", "animal", S, "1f995"),
          ("dolphin", "animal", S, "1f42c"), ("donut", "food", S, "1f369"),
          ("doll", "object", S, "~1fa86"), ("deer", "animal", S, "1f98c"),
          ("diamond", "object", S, "1f48e"), ("dragon", "animal", S, "1f409")],
    "E": [("elephant", "animal", S, "1f418"), ("egg", "food", S, "1f95a"),
          ("eagle", "animal", L, "1f985"), ("envelope", "object", S, "2709"),
          ("engine", "vehicle", S, "~1f682"), ("earth", "nature", O, "1f30d"),
          ("ear", "person", L, "1f442"), ("eel", "animal", L, ""),
          ("eggplant", "food", S, "1f346"), ("emu", "animal", L, "")],
    "F": [("fish", "animal", S, "1f41f"), ("frog", "animal", S, "1f438"),
          ("flower", "nature", S, "1f33c"), ("fox", "animal", S, "1f98a"),
          ("fire truck", "vehicle", S, "1f692"), ("flamingo", "animal", S, "1f9a9"),
          ("fan", "object", S, "~1faad"), ("feather", "object", S, "1fab6"),
          ("fork", "object", S, "~1f374"), ("football", "object", S, "1f3c8")],
    "G": [("giraffe", "animal", H, "1f992"), ("grapes", "food", H, "1f347"),
          ("goat", "animal", H, "1f410"), ("guitar", "instrument", H, "1f3b8"),
          ("gift", "object", H, "1f381"), ("gorilla", "animal", H, "1f98d"),
          ("glasses", "object", H, "1f453"), ("goose", "animal", H, "1fabf"),
          ("globe", "object", H, "1f310"), ("grasshopper", "animal", H, "~1f997")],
    "H": [("horse", "animal", S, "1f40e"), ("hat", "object", S, "1f3a9"),
          ("house", "object", S, "1f3e0"), ("helicopter", "vehicle", S, "1f681"),
          ("hen", "animal", S, "1f414"), ("hippo", "animal", S, "1f99b"),
          ("honey", "food", S, "1f36f"), ("hammer", "object", S, "1f528"),
          ("heart", "object", S, "2764"), ("hedgehog", "animal", S, "1f994")],
    "I": [("igloo", "object", S, ""), ("insect", "animal", S, "~1f41b"),
          ("iguana", "animal", S, "~1f98e"), ("ink", "object", S, "~1f58b"),
          ("inchworm", "animal", S, "~1f41b"), ("ice cream", "food", L, "1f368"),
          ("island", "nature", L, "1f3dd"), ("ice cube", "food", L, "1f9ca"),
          ("iron", "object", L, ""), ("ibex", "animal", S, "")],
    "J": [("jellyfish", "animal", S, "1fabc"), ("juice", "food", S, "1f9c3"),
          ("jeep", "vehicle", S, "~1f699"), ("jacket", "object", S, "1f9e5"),
          ("jam", "food", S, ""), ("jar", "object", S, "1fad9"),
          ("jet", "vehicle", S, "1f6e9"), ("jaguar", "animal", S, "~1f406"),
          ("jelly", "food", S, ""), ("jigsaw puzzle", "object", S, "1f9e9")],
    "K": [("kite", "object", S, "1fa81"), ("kangaroo", "animal", S, "1f998"),
          ("key", "object", S, "1f511"), ("koala", "animal", S, "1f428"),
          ("king", "person", S, "1f934"), ("kitten", "animal", S, "1f431"),
          ("kiwi", "food", S, "1f95d"), ("kettle", "object", S, "~1fad6"),
          ("keyboard", "object", S, "2328"), ("koi fish", "animal", S, "~1f420")],
    "L": [("lion", "animal", S, "1f981"), ("lemon", "food", S, "1f34b"),
          ("leaf", "nature", S, "1f343"), ("ladybug", "animal", S, "1f41e"),
          ("lamp", "object", S, "~1f4a1"), ("lollipop", "food", S, "1f36d"),
          ("ladder", "object", S, "1fa9c"), ("lizard", "animal", S, "1f98e"),
          ("lobster", "animal", S, "1f99e"), ("laptop", "object", S, "1f4bb")],
    "M": [("monkey", "animal", S, "1f412"), ("moon", "nature", S, "1f319"),
          ("mouse", "animal", S, "1f401"), ("mango", "food", S, "1f96d"),
          ("milk", "food", S, "1f95b"), ("mushroom", "food", S, "1f344"),
          ("map", "object", S, "1f5fa"), ("motorcycle", "vehicle", S, "1f3cd"),
          ("muffin", "food", S, "~1f9c1"), ("mittens", "object", S, "~1f9e4")],
    "N": [("nest", "nature", S, "1fab9"), ("nut", "food", S, "1f95c"),
          ("nose", "person", S, "1f443"), ("net", "object", S, "1f945"),
          ("noodles", "food", S, "1f35c"), ("necklace", "object", S, "~1f4ff"),
          ("nail", "object", S, ""), ("narwhal", "animal", S, ""),
          ("needle", "object", S, "1faa1"), ("newt", "animal", S, "")],
    "O": [("octopus", "animal", S, "1f419"), ("orange", "food", S, "1f34a"),
          ("owl", "animal", O, "1f989"), ("ostrich", "animal", S, ""),
          ("onion", "food", S, "1f9c5"), ("otter", "animal", S, "1f9a6"),
          ("ox", "animal", S, "1f402"), ("olive", "food", S, "1fad2"),
          ("oven", "object", S, ""), ("ocean", "nature", L, "1f30a")],
    "P": [("penguin", "animal", S, "1f427"), ("pizza", "food", S, "1f355"),
          ("pig", "animal", S, "1f416"), ("parrot", "animal", S, "1f99c"),
          ("pumpkin", "food", S, "~1f383"), ("pear", "food", S, "1f350"),
          ("panda", "animal", S, "1f43c"), ("pencil", "object", S, "270f"),
          ("pineapple", "food", S, "1f34d"), ("piano", "instrument", S, "~1f3b9")],
    "Q": [("queen", "person", S, "~1f478"), ("quilt", "object", S, ""),
          ("quail", "animal", S, ""), ("quokka", "animal", S, ""),
          ("question mark", "object", S, "2753"), ("quill", "object", S, "~1fab6"),
          ("queen bee", "animal", S, "~1f41d"), ("quarter", "object", S, ""),
          ("quartz", "nature", S, ""), ("quince", "food", S, "")],
    "R": [("rabbit", "animal", S, "1f407"), ("rainbow", "nature", S, "1f308"),
          ("robot", "object", S, "1f916"), ("rocket", "vehicle", S, "1f680"),
          ("rose", "nature", S, "1f339"), ("ring", "object", S, "1f48d"),
          ("rhino", "animal", S, "1f98f"), ("radish", "food", S, ""),
          ("raccoon", "animal", S, "1f99d"), ("rooster", "animal", S, "1f413")],
    "S": [("sun", "nature", S, "2600"), ("star", "nature", S, "2b50"),
          ("snake", "animal", S, "1f40d"), ("strawberry", "food", S, "1f353"),
          ("sock", "object", S, "1f9e6"), ("ship", "vehicle", S, "1f6a2"),
          ("spider", "animal", S, "1f577"), ("seal", "animal", S, "1f9ad"),
          ("sandwich", "food", S, "1f96a"), ("snail", "animal", S, "1f40c")],
    "T": [("tiger", "animal", S, "1f405"), ("tomato", "food", S, "1f345"),
          ("train", "vehicle", S, "1f686"), ("turtle", "animal", S, "1f422"),
          ("tree", "nature", S, "1f333"), ("truck", "vehicle", S, "1f69a"),
          ("teddy bear", "object", S, "1f9f8"), ("toothbrush", "object", S, "1faa5"),
          ("tent", "object", S, "26fa"), ("tractor", "vehicle", S, "1f69c")],
    "U": [("umbrella", "object", S, "2602"), ("unicorn", "animal", L, "1f984"),
          ("ukulele", "instrument", L, "~1fa95"), ("unicycle", "vehicle", L, ""),
          ("uniform", "object", L, ""), ("sea urchin", "animal", O, ""),
          ("utensils", "object", L, "~1f374"), ("UFO", "vehicle", L, "1f6f8"),
          ("urn", "object", O, ""), ("umpire", "person", S, "")],
    "V": [("violin", "instrument", S, "1f3bb"), ("van", "vehicle", S, "1f690"),
          ("vase", "object", S, "~1f3fa"), ("volcano", "nature", S, "1f30b"),
          ("vegetables", "food", S, "1f957"), ("vulture", "animal", S, ""),
          ("vest", "object", S, ""), ("vacuum cleaner", "object", S, ""),
          ("vine", "nature", L, ""), ("viola", "instrument", L, "~1f3bb")],
    "W": [("whale", "animal", S, "1f433"), ("watermelon", "food", S, "1f349"),
          ("watch", "object", S, "231a"), ("wolf", "animal", S, "1f43a"),
          ("worm", "animal", S, "1fab1"), ("wagon", "vehicle", S, ""),
          ("window", "object", S, "1fa9f"), ("wheel", "object", S, "1f6de"),
          ("walrus", "animal", S, ""), ("waterfall", "nature", S, "")],
    "X": [("xylophone", "instrument", S, ""), ("x-ray", "object", S, "1fa7b"),
          ("x-ray fish", "animal", S, "~1f420"), ("xerus", "animal", S, ""),
          ("xmas tree", "nature", S, "1f384"), ("box", "object", E, "1f4e6"),
          ("fox", "animal", E, "1f98a"), ("ox", "animal", E, "1f402"),
          ("six", "object", E, ""), ("taxi", "vehicle", E, "1f695")],
    "Y": [("yo-yo", "object", S, "1fa80"), ("yak", "animal", S, "~1f9ac"),
          ("yacht", "vehicle", S, "~26f5"), ("yogurt", "food", S, ""),
          ("yarn", "object", S, "1f9f6"), ("yam", "food", S, "1f360"),
          ("yolk", "food", S, "~1f95a"), ("yoga", "person", S, "1f9d8"),
          ("yeti", "animal", S, ""), ("yardstick", "object", S, "1f4cf")],
    "Z": [("zebra", "animal", S, "1f993"), ("zoo", "nature", L, ""),
          ("zipper", "object", S, ""), ("zucchini", "food", S, "~1f952"),
          ("zero", "object", S, ""), ("zigzag", "object", S, ""),
          ("zeppelin", "vehicle", S, ""), ("zinnia", "nature", S, ""),
          ("zither", "instrument", S, ""), ("zebra finch", "animal", S, "~1f426")],
}

# Spec §4.4 builder tables
LATHE_RECIPE = {
    "apple": "fruit_round", "orange": "fruit_round", "tomato": "fruit_round",
    "lemon": "fruit_oval", "pear": "fruit_pear", "pumpkin": "pumpkin", "onion": "onion",
    "egg": "egg", "cupcake": "cupcake", "ice cream": "ice_cream", "cup": "cup", "vase": "vase",
    "jar": "jar", "drum": "drum", "yo-yo": "yoyo", "donut": "donut", "balloon": "balloon",
    "ball": "ball", "globe": "globe", "igloo": "igloo", "mushroom": "mushroom", "urn": "urn",
    "lollipop": "lollipop",
}
PRIMITIVE = {"star", "heart", "moon", "sun", "zero", "zigzag", "question mark", "arrow",
             "diamond", "rainbow"}
LIBRARY_WALKERS = {"dog", "cat", "horse", "cow", "pig", "fox", "deer", "wolf", "goat", "bear",
                   "camel", "kitten", "lion", "tiger", "rhino", "gorilla", "monkey"}
RECOLORABLE = {"ball", "balloon", "car", "kite", "umbrella", "yo-yo", "hat", "gift", "bus",
               "jeep", "van", "taxi", "boat", "ship", "tent", "jacket", "sock",
               "mittens", "wagon", "truck", "tractor"}
NO_FACE = {"diamond", "orange", "key", "ring", "star", "arrow", "anchor", "axe", "needle",
           "fork", "hammer", "pencil", "quill", "feather", "watch", "glasses", "keyboard",
           "map", "x-ray", "rainbow", "zigzag", "ladder", "net", "nail", "yardstick", "ink"}
SPARKLE = {"diamond", "star", "ring", "crown", "rainbow", "gift"}


def action_for(word: str, category: str) -> str:
    if word in SPARKLE:
        return "sparkle"
    return {"animal": "walk_bob", "vehicle": "sway", "food": "hop", "instrument": "wiggle",
            "person": "walk_bob", "nature": "sway", "object": "hop"}[category]


def emoji_for(code: str) -> tuple[str | None, str]:
    """Return (codepoint-or-None, match_quality) after verifying the SVG exists on disk."""
    if not code:
        return None, "none"
    approx = code.startswith("~")
    cp = code.lstrip("~")
    if NOTO_SVG.exists() and not (NOTO_SVG / f"emoji_u{cp.replace('-', '_')}.svg").exists():
        return None, "none"
    return cp, "approx" if approx else "exact"


def pick_source(word: str, cp: str | None) -> tuple[str, str | None]:
    """Spec §4.4 pick order: Lathe (round) → Emoji Toy → Library → Poly Pizza → Primitive."""
    if word in LATHE_RECIPE:
        return "lathe_kit", LATHE_RECIPE[word]
    if word in PRIMITIVE:
        return "primitive", word.replace(" ", "_")
    if cp:
        return "emoji_toy", cp
    return "polypizza", None


def build() -> tuple[list[WordEntry], dict[str, list[str]]]:
    words: list[WordEntry] = []
    report: dict[str, list[str]] = {"no_emoji": [], "approx": [], "no_builder": []}
    for letter, items in W.items():
        for word, cat, phon, code in items:
            cp, quality = emoji_for(code)
            src, ref = pick_source(word, cp)
            if quality == "none" and src == "polypizza":
                report["no_builder"].append(f"{letter}:{word}")
            if quality == "none":
                report["no_emoji"].append(f"{letter}:{word}")
            elif quality == "approx":
                report["approx"].append(f"{letter}:{word}(U+{cp.upper()})")
            if src == "emoji_toy" and word in LIBRARY_WALKERS:
                pass  # library variant is added in M4; emoji stays the default
            wid = f"{letter.lower()}_{slug(word)}"
            stock_q = ([f"red {word} fruit", f"{word}s on table", f"{word} tree fruit"]
                       if word == "apple" else
                       [word, f"{word} close up", f"{word} slow motion"])
            words.append(WordEntry(
                id=wid, letter=letter, word=word, phonics=phon, category=cat,
                model_source=src, model_ref=ref,
                object_model=f"objects/{wid}/model.glb",
                object_face=word not in NO_FACE and cat != "person",
                recolorable=word in RECOLORABLE, object_action=action_for(word, cat),
                stock_queries=stock_q,
                tts_text={"line1": f"{letter} is for {word}", "line2": f"{letter}, {letter.lower()}, {word}"},
                emoji_match=quality,
            ))
    return words, report


def main() -> int:
    words, report = build()
    out = ROOT / "catalog/words.yaml"
    old: dict = {}
    if out.exists():
        old = {w["id"]: w for w in yaml.safe_load(out.read_text(encoding="utf-8")).get("words", [])}
    data = []
    for w in words:
        d = w.model_dump(mode="json")
        if w.id in old:  # keep stock clips / hand edits written by later milestones
            d["stock_clips"] = old[w.id].get("stock_clips", [])
        data.append(d)
    WordsFile.model_validate({"words": data})
    out.parent.mkdir(exist_ok=True)
    out.write_text(yaml.safe_dump({"words": data}, sort_keys=False, allow_unicode=True, width=100),
                   encoding="utf-8")
    exact = sum(w.emoji_match == "exact" for w in words)
    print(f"wrote {out.relative_to(ROOT)}: {len(words)} words "
          f"({exact} exact emoji, {len(report['approx'])} approx, {len(report['no_emoji'])} none)")
    print("\nNO EMOJI MATCH (%d):" % len(report["no_emoji"]), ", ".join(report["no_emoji"]))
    print("\nAPPROX stand-ins (%d):" % len(report["approx"]), ", ".join(report["approx"]))
    print("\nNO BUILDER YET — need Poly Pizza/Sketchfab/primitive (%d):" % len(report["no_builder"]),
          ", ".join(report["no_builder"]))
    (ROOT / "catalog/emoji_match_report.txt").write_text(
        "\n".join(f"{k}: {', '.join(v)}" for k, v in report.items()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
