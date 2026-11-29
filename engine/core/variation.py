"""Variation log: every sampled creative parameter of a video (spec v3 section 0.7).

``ParamLog`` is filled by ``P(...)`` (engine/core/params.py) and by the genome loader; it becomes ``variation_report.json``.
``identical_fraction`` / ``audit`` implement ``abc audit-variation``: compare two videos' logs and fail when more than 1 %
of their creative parameters are identical (parameters derived from the music - timing - are excluded by prefix).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MUSIC_PREFIXES = ("music/", "timeline/")                     # music-derived values may legitimately match across videos


class ParamLog:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.entities: dict[str, str] = {}                  # entity path -> genome id / descriptor

    def record(self, path: str, value) -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        elif isinstance(value, (tuple, np.ndarray)):
            value = [float(x) if isinstance(x, (float, np.floating)) else x for x in list(value)]
        self.values[path] = value

    def entity(self, path: str, ident: str) -> None:
        self.entities[path] = ident

    def __len__(self) -> int:
        return len(self.values)

    def to_json(self) -> dict:
        return {"count": len(self.values), "entities": self.entities, "params": self.values}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), default=str), encoding="utf-8")

    def summary(self) -> str:
        groups: dict[str, int] = {}
        for k in self.values:
            g = k.split("/")[0] if "/" in k else "misc"
            groups[g] = groups.get(g, 0) + 1
        return f"{len(self.values)} sampled creative parameters (" + ", ".join(f"{k} {v}" for k, v in sorted(groups.items())) + ")"


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def _is_continuous(v) -> bool:
    return isinstance(v, float) or (isinstance(v, list) and bool(v) and all(isinstance(x, float) for x in v))


def identical_fraction(a: dict, b: dict, exclude: tuple[str, ...] = MUSIC_PREFIXES, continuous_only: bool = True) -> tuple[float, int, int]:
    """(fraction identical, n identical, n compared) over parameters present in both logs.

    Small-domain draws (booleans, enums, beat-quantised integers) collide by pure chance in two honest videos, so by default only
    *continuous* parameters count towards the limit; ``discrete_collisions`` in ``audit`` reports the rest."""
    pa, pb = a["params"], b["params"]
    keys = [k for k in pa if k in pb and not k.startswith(exclude) and (not continuous_only or _is_continuous(pa[k]))]
    if not keys:
        return 0.0, 0, 0
    same = sum(_same(pa[k], pb[k]) for k in keys)
    return same / len(keys), same, len(keys)


def report_path(video_or_report: Path) -> Path:
    """``X.mp4`` -> its report ``X_variation_report.json`` (next to the video), falling back to ``variation_report.json`` there."""
    p = Path(video_or_report)
    if p.suffix.lower() == ".json":
        return p
    from engine.config import ROOT
    for cand in (ROOT / "reports" / f"{p.stem}_variation_report.json", p.with_name(p.stem + "_variation_report.json"), p.with_name("variation_report.json")):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no variation report next to {p}")


def audit(path_a: Path, path_b: Path, limit: float = 0.01) -> dict:
    a, b = (json.loads(report_path(p).read_text("utf-8")) for p in (path_a, path_b))
    frac, same, n = identical_fraction(a, b)
    dfrac, dsame, dn = identical_fraction(a, b, continuous_only=False)
    only_a, only_b = len(set(a["params"]) - set(b["params"])), len(set(b["params"]) - set(a["params"]))
    return {"identical_fraction": round(frac, 5), "identical": same, "compared": n, "all_params_identical_fraction": round(dfrac, 5),
            "discrete_collisions": dsame - same, "only_in_a": only_a, "only_in_b": only_b, "limit": limit, "ok": frac <= limit}
