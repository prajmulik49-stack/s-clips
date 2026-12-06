"""Upload kit for one finished video: title, description (with chapters), tags and a 1280x720 thumbnail.

Every part is built from what this video actually shows (its letters, its words, its first-appearance times, one of
its own frames, its own caption font) and the title / thumbnail text are chosen farthest from the last ``HISTORY``
videos', so the channel page never looks like one template repeated. Nothing here is misleading: "A to Z" is only
claimed when the video covers (nearly) the whole alphabet, and only words that are sung in the video are named.
"""
from __future__ import annotations

import colorsys
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from engine.core.consts import FPS
from engine.core.hashing import stable_int

HISTORY = 500
CANDIDATES = 60
TITLE_MAX = 100              # YouTube's limit
TITLE_SOFT = 72              # longer titles are cut off in search results
FULL_ALPHABET = 24           # letters needed before a title may say "A to Z"
CHAPTER_MIN_S = 10.0         # YouTube ignores chapters shorter than this
THUMB_W, THUMB_H = 1280, 720
# words Whisper sometimes hears in a song that are not good to advertise in a title
NOT_FEATURED = {"yeah", "yippie", "laugh", "update", "unlock", "glow", "tampering", "kingfish", "night", "shh", "pop",
                "the", "and", "you", "for"}

TEMPLATES: dict[str, str] = {
    "abc_more": "ABC Song for Kids | {L1} for {W1}, {L2} for {W2} & More",
    "three_words": "{W1}, {W2} and {W3}! Alphabet Phonics Song for Toddlers",
    "learn_with": "Learn Letters with {W1} and {W2} | ABC Phonics Song",
    "is_for": "Sing the ABCs: {L1} Is for {W1} | Kids Alphabet Song",
    "letter_trio": "Phonics Song for Kids: {L1} {L2} {L3} with {W1}, {W2} and {W3}",
    "dance_party": "Alphabet Dance Party with {W1} & {W2} | ABC Song for Preschool",
    "exclaim": "{L1} for {W1}! Fun ABC Song for Toddlers and Kids",
    "baby": "Baby ABC Song with {W1} | Letter Sounds for Kids",
    "dancing_letters": "Dancing Letters ABC Song | {W1}, {W2} & {W3}",
    "sounds": "Letter Sounds Song | {L1} {W1}, {L2} {W2}, {L3} {W3} | Phonics for Kids",
    "question": "What Starts with {L1}? {W1}! | ABC Phonics Song for Kids",
    "singalong": "ABC Sing-Along for Kids with {W1}, {W2} and Friends",
    "a_to_z": "Learn the Alphabet A to Z | {W1}, {W2}, {W3} | Kids ABC Song",
    "a_to_z2": "ABC Phonics Song A to Z with {W1} and {W2} | Toddler Learning",
}
FULL_ONLY = {"a_to_z", "a_to_z2"}

THUMB_TEXTS = ["ABC SONG", "LEARN ABC", "{L1} is for {W1}!", "{L1}{l1} {L2}{l2} {L3}{l3}", "SING ABC!", "{W1}!",
               "ABC + {W1}", "PHONICS!", "LET'S SING ABC"]

OPENINGS = [
    "Sing and dance along with the alphabet! In this song every letter comes to life with a word for its sound.",
    "A colourful ABC phonics song for toddlers and preschoolers: hear each letter, see its word, and sing along.",
    "Let's learn letters together! Each letter dances on screen with a friend whose name starts with that letter.",
    "An animated alphabet song for little learners. Watch the letters bounce to the beat and meet a word for each one.",
    "Practise letter sounds with this upbeat kids' ABC song, made for singing, dancing and pointing at the screen.",
]
CLOSINGS = [
    "Pause on any letter and ask your little one to say the word out loud!",
    "Tip for parents: sing the letter sound first, then the word, and let your child copy you.",
    "Can your child find something at home that starts with the same letter?",
    "Sing it again and try clapping on every letter!",
    "Which word was your favourite? Try making up a new word for each letter together.",
]
BASE_TAGS = ["abc song", "alphabet song", "phonics song", "abc for kids", "learn abc", "kids songs", "toddler learning",
             "preschool learning", "letter sounds", "abc phonics", "alphabet for toddlers", "kindergarten songs",
             "learn letters", "abcd song", "nursery songs", "educational video for kids", "sing along"]
HASHTAGS = ["#abcsong", "#phonics", "#kidssongs", "#alphabet", "#learnabc", "#toddlerlearning", "#preschool"]


@dataclass
class UploadKit:
    title: str
    description: str
    tags: list[str]
    thumbnail: Path
    template: str
    thumb_text: str


def _words(slots) -> list[tuple[str, str, float]]:
    """(LETTER, word, first time in s) per letter, in song order."""
    out, seen = [], set()
    for s in slots:
        L, w = s.lyric.letter.upper(), s.lyric.word
        if L not in seen:
            seen.add(L)
            out.append((L, w, s.t0))
    return out


def _featurable(w: str) -> bool:
    return w.isalpha() and 3 <= len(w) <= 10 and w.lower() not in NOT_FEATURED


def _fill(tpl: str, feat: list[tuple[str, str, float]]) -> str:
    d = {}
    for i, (L, w, _) in enumerate(feat, 1):
        d[f"L{i}"], d[f"l{i}"], d[f"W{i}"] = L, L.lower(), w.capitalize()
    return tpl.format(**d)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def _pick_title(rng, words, history) -> tuple[str, str, list]:
    feat_pool = [x for x in words if _featurable(x[1])] or words
    full = len(words) >= FULL_ALPHABET
    names = [k for k in TEMPLATES if full or k not in FULL_ONLY]
    recent_tpl = [h[1] for h in history[:max(1, len(TEMPLATES) // 2)]]
    best, best_score = None, -1.0
    for _ in range(CANDIDATES):
        k = names[int(rng.integers(0, len(names)))]
        idx = sorted(rng.choice(len(feat_pool), size=min(3, len(feat_pool)), replace=False))
        feat = [feat_pool[i] for i in idx]
        while len(feat) < 3:
            feat.append(feat[-1])
        title = _fill(TEMPLATES[k], feat)
        if len(title) > TITLE_MAX:
            continue
        sim = max((_similarity(title, h[0]) for h in history), default=0.0)
        score = (1.0 - sim) - (0.5 if k in recent_tpl else 0.0) - (0.2 if len(title) > TITLE_SOFT else 0.0)
        if title in {h[0] for h in history}:
            score -= 2.0
        if score > best_score:
            best, best_score = (title, k, feat), score
    return best


def _chapters(words, duration: float) -> list[str]:
    marks = [(0.0, "Let's sing!")]
    for L, w, t in words:
        if t - marks[-1][0] >= CHAPTER_MIN_S and duration - t >= CHAPTER_MIN_S:
            marks.append((t, f"{L} for {w}"))
    if len(marks) < 3:
        return []
    return [f"{int(t // 60)}:{int(t % 60):02d} {name}" for t, name in marks]


def _description(rng, words, duration, feat) -> str:
    pairs = ", ".join(f"{L} for {w}" for L, w, _ in words)
    parts = [OPENINGS[int(rng.integers(0, len(OPENINGS)))], "", f"In this video: {pairs}."]
    ch = _chapters(words, duration)
    if ch:
        parts += ["", *ch]
    tags = list(rng.choice(HASHTAGS, size=3, replace=False))
    parts += ["", CLOSINGS[int(rng.integers(0, len(CLOSINGS)))], "", " ".join(tags)]
    return "\n".join(parts)


def _tags(rng, feat, words) -> list[str]:
    tags = list(rng.choice(BASE_TAGS, size=10, replace=False))
    tags += [f"{w.lower()} song" for _, w, _ in feat[:2]] + [f"letter {L.lower()}" for L, _, _ in feat]
    out, total = [], 0
    for t in dict.fromkeys(tags):
        if total + len(t) + 1 > 480:            # YouTube allows 500 characters of tags
            break
        out.append(t)
        total += len(t) + 1
    return out


def _vivid(rng) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.75, 0.95)), float(rng.uniform(0.85, 1.0)))


def _frame(video: Path, t: float, out: Path) -> Image.Image:
    from engine.compose.render import ffmpeg_exe
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                    "-vf", f"scale={THUMB_W}:{THUMB_H}", str(out)], check=True)
    return Image.open(out).convert("RGB")


def _thumbnail(rng, video: Path, slots, plans, feat, history, out: Path, duration: float) -> str:
    from engine.geom.text import font_paths
    from engine.render.textquad import text_image
    recent = {h[2] for h in history[:len(THUMB_TEXTS) // 2]}
    options = [t for t in THUMB_TEXTS if t not in recent] or THUMB_TEXTS
    raw = options[int(rng.integers(0, len(options)))]
    text = _fill(raw, feat)
    if len(text) > 18:
        text = "ABC SONG"
    word = feat[0][1]
    slot = next((s for s in slots if s.lyric.word == word), slots[len(slots) // 2])
    t = min((slot.f0 + slot.f1) / 2 / FPS, max(0.0, duration - 1.0))
    img = _frame(video, t, out.with_suffix(".frame.png"))
    out.with_suffix(".frame.png").unlink(missing_ok=True)
    plan = next((p for p in plans if p.word == word), plans[0] if plans else None)
    fonts = {p.stem: p for p in font_paths()}
    font = fonts.get(plan.caption.font) if plan is not None else None
    font = font or next(iter(fonts.values()))
    c1, c2 = _vivid(rng), _vivid(rng)
    parts = text.split(" ", 1)
    px = int(THUMB_H * rng.uniform(0.16, 0.21))
    tx = text_image([(parts[0], c1)] + ([(parts[1], c2)] if len(parts) > 1 else []), px, font, stroke=max(6, px // 10))
    if tx.width > THUMB_W * 0.92:
        k = THUMB_W * 0.92 / tx.width
        tx = tx.resize((int(tx.width * k), int(tx.height * k)), Image.LANCZOS)
    shadow = Image.new("RGBA", tx.size, (0, 0, 0, 0))
    shadow.putalpha(tx.getchannel("A").point(lambda a: int(a * 0.55)).filter(ImageFilter.GaussianBlur(px // 12)))
    # always in the top band: the video's own caption sits near the bottom of every frame
    x = int((THUMB_W - tx.width) * rng.choice([0.04, 0.5, 0.96]))
    y = int(THUMB_H * rng.uniform(0.02, 0.06))
    base = img.convert("RGBA")
    base.alpha_composite(shadow, (x + px // 20, y + px // 16))
    base.alpha_composite(tx, (x, y))
    base.convert("RGB").save(out, "JPEG", quality=90)
    return raw


def build(video: Path, seed: int, slots, plans, duration: float, store) -> UploadKit:
    """Write ``<video>.txt`` (title / description / tags, ready to paste) and ``<video>.jpg`` next to the video."""
    rng = np.random.default_rng(stable_int(f"publish/{seed}", 31))
    history = store.published(HISTORY) if store is not None else []
    words = _words(slots)
    title, tpl, feat = _pick_title(rng, words, history)
    desc = _description(rng, words, duration, feat)
    tags = _tags(rng, feat, words)
    thumb = video.with_suffix(".jpg")
    thumb_text = _thumbnail(rng, video, slots, plans, feat, history, thumb, duration)
    kit = UploadKit(title, desc, tags, thumb, tpl, thumb_text)
    video.with_suffix(".txt").write_text(
        f"TITLE\n{title}\n\nDESCRIPTION\n{desc}\n\nTAGS\n{', '.join(tags)}\n\nTHUMBNAIL\n{thumb.name}\n\n"
        "SETTINGS\nAudience: Yes, it's made for kids\n", encoding="utf-8")
    if store is not None:
        store.add_publish(video.name, title, tpl, thumb_text)
    return kit
