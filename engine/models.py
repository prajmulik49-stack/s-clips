"""Pydantic schemas for the catalog, manifest and timeline (spec §3, §6, §8).

All data files are validated through these models so a bad edit fails loudly at load time,
not 20 minutes into a render.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

Phonics = Literal["short", "long", "other", "end-position", "hard"]
Category = Literal["food", "animal", "vehicle", "object", "nature", "person", "instrument"]
ModelSource = Literal["emoji_toy", "lathe_kit", "library", "polypizza", "sketchfab", "primitive"]
ObjectAction = Literal["hop", "sway", "spin", "walk_bob", "wiggle", "sparkle"]
Entrance = Literal["drop", "pop", "slide", "spin"]
Transition = Literal["shape_wipe", "flash", "iris", "slide"]
HexColor = str


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ───────────────────────────── catalog/words.yaml ─────────────────────────────
class StockClip(_Model):
    path: str
    src: Literal["pexels", "pixabay", "local"]
    id: str
    start: float = 0.0
    score: float | None = None
    approved: bool = False
    author: str = ""
    page_url: str = ""
    duration: float = 0.0
    review: Literal["auto", "human", "rejected"] = "auto"


class TtsText(_Model):
    line1: str
    line2: str


class WordEntry(_Model):
    id: str
    letter: str
    word: str
    phonics: Phonics = "short"
    category: Category = "object"
    model_source: ModelSource
    model_ref: str | None = None  # emoji codepoint (1f34e), kit recipe name, or library file
    object_model: str | None = None
    object_face: bool = True
    object_head_anchor: tuple[float, float, float] = (0.0, 0.0, 0.92)
    recolorable: bool = False
    object_action: ObjectAction = "hop"
    stock_queries: list[str] = Field(default_factory=list)
    stock_clips: list[StockClip] = Field(default_factory=list)
    tts_text: TtsText
    emoji_match: Literal["exact", "approx", "none"] = "none"  # honesty about stand-in emoji

    @field_validator("letter")
    @classmethod
    def _letter(cls, v: str) -> str:
        if len(v) != 1 or v not in LETTERS:
            raise ValueError("letter must be a single A-Z")
        return v

    @model_validator(mode="after")
    def _id_matches(self) -> WordEntry:
        if self.id != f"{self.letter.lower()}_{slug(self.word)}":
            raise ValueError(f"id {self.id!r} != letter_slug(word)")
        return self


class WordsFile(_Model):
    words: list[WordEntry]

    @model_validator(mode="after")
    def _unique(self) -> WordsFile:
        ids = [w.id for w in self.words]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate word ids: {sorted(dup)}")
        return self

    def for_letter(self, letter: str) -> list[WordEntry]:
        return [w for w in self.words if w.letter == letter.upper()]

    def by_id(self, word_id: str) -> WordEntry:
        for w in self.words:
            if w.id == word_id:
                return w
        raise KeyError(word_id)


# ───────────────────────────── catalog/fonts.yaml ─────────────────────────────
class FontEntry(_Model):
    id: str
    family: str
    file: str  # path under assets/fonts
    license: str = "OFL-1.1"
    source_url: str = ""
    single_storey_ag: bool = False
    weight: int = 700
    legible: dict[str, bool] = Field(default_factory=dict)  # filled by the OCR gate
    ocr_failures: dict[str, str] = Field(default_factory=dict)  # glyph -> what OCR read instead


class FontsFile(_Model):
    caption_font: str
    fonts: list[FontEntry]

    def get(self, font_id: str) -> FontEntry:
        for f in self.fonts:
            if f.id == font_id:
                return f
        raise KeyError(font_id)


# ───────────────────────────── catalog/palettes.yaml ──────────────────────────
class Palette(_Model):
    id: str
    colors: list[HexColor]
    caption_pairs: list[tuple[HexColor, HexColor]] = Field(default_factory=list)

    @field_validator("colors")
    @classmethod
    def _hex(cls, v: list[str]) -> list[str]:
        for c in v:
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", c):
                raise ValueError(f"bad colour {c!r}")
        return v


class PalettesFile(_Model):
    palettes: list[Palette]


class BackgroundEntry(_Model):
    id: str
    sky_top: HexColor
    sky_bottom: HexColor
    floor_tint: HexColor
    mood: Literal["pastel", "day", "sunset", "mint"] = "pastel"
    file: str | None = None  # rendered plate (assets/backgrounds)


class BackgroundsFile(_Model):
    backgrounds: list[BackgroundEntry]


# ───────────────────────────── manifest.json ──────────────────────────────────
class BlockPlan(_Model):
    letter: str
    word_id: str
    pass_index: int = 0
    font: str
    upper_color: HexColor
    lower_color: HexColor
    entrance: Entrance = "drop"
    object_entrance: Literal["pop", "drop"] = "pop"
    object_variant: str = "default"
    object_tint: HexColor | None = None
    stock_clip: str | None = None
    background: str
    transition: Transition = "shape_wipe"
    caption_colors: tuple[HexColor, HexColor]
    bars: int = 4


class Manifest(_Model):
    schema_version: int = 1
    video_index: int
    seed: int
    format: Literal["A", "B", "block_test", "parade_test"]
    theme: str = "mixed"
    bed: str = "song"
    voice: str = "none"
    fps: int = 30
    bpm: int = 120
    resolution: tuple[int, int] = (1920, 1080)
    blocks: list[BlockPlan]
    asset_versions: dict[str, str] = Field(default_factory=dict)


# ───────────────────────────── timeline.json ──────────────────────────────────
class Span(_Model):
    start_s: float
    end_s: float


class TimelineBlock(_Model):
    """One letter block. In song mode ``start_s``/``end_s`` are authoritative (the vocal drifts a
    little from any rigid grid); ``bar_start``/``bars`` are the nearest-bar view of the same span.
    Generated mode (exact 120 BPM) has ``end_s - start_s == bars * 2.0``.
    """

    letter: str
    word: str
    pass_index: int = 0
    start_s: float
    end_s: float
    bar_start: int = 0
    bars: int = 4
    local_bpm: float = 120.0
    l1_span: Span | None = None          # "A is for apple"
    l2_span: Span | None = None          # "A, a, apple" or the sound-effect words ("Crunch Crunch")
    sfx_words: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    source: Literal["whisper", "grid", "override", "generated"] = "grid"

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class TimelineSegment(_Model):
    kind: Literal["intro", "abc_recital", "outro", "parade", "end_card", "bridge"]
    start_s: float
    end_s: float


class Timeline(_Model):
    mode: Literal["song", "generated"]
    audio: str | None = None
    fps: int = 30
    global_bpm: float                     # comb-filter estimate over the whole file
    tempo_stable: bool = True             # False → blocks must be placed by seconds, not by grid
    tempo_by_window: list[tuple[float, float]] = Field(default_factory=list)  # (t_s, bpm)
    grid_bpm: int = 120                   # the engine's frame grid (generated mode)
    first_downbeat_s: float = 0.0
    duration_s: float
    n_bars: int
    passes: int = 1
    blocks: list[TimelineBlock] = Field(default_factory=list)
    segments: list[TimelineSegment] = Field(default_factory=list)
    needs_review: bool = False
    notes: list[str] = Field(default_factory=list)


# ───────────────────────────── loaders ────────────────────────────────────────
def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_words(path: str | Path = "catalog/words.yaml") -> WordsFile:
    return WordsFile.model_validate(load_yaml(path))


def load_fonts(path: str | Path = "catalog/fonts.yaml") -> FontsFile:
    return FontsFile.model_validate(load_yaml(path))


def load_palettes(path: str | Path = "catalog/palettes.yaml") -> PalettesFile:
    return PalettesFile.model_validate(load_yaml(path))


def load_backgrounds(path: str | Path = "catalog/backgrounds.yaml") -> BackgroundsFile:
    return BackgroundsFile.model_validate(load_yaml(path))
