"""Tiny .env loader (no dependency). Keys are read from the repo's .env or the real environment and
are only ever sent to the API they belong to. Never logged, never committed (.gitignore)."""
from __future__ import annotations

import os
from functools import lru_cache

from engine.config import ROOT

ALIASES = {"POLY_PIZZA_KEY": ("POLY_PIZZA_KEY", "POLY_PIZZA"),
           "PEXELS_API_KEY": ("PEXELS_API_KEY", "PEXELS_KEY"),
           "PIXABAY_API_KEY": ("PIXABAY_API_KEY", "PIXABAY_KEY"),
           "SKETCHFAB_API_TOKEN": ("SKETCHFAB_API_TOKEN", "SKETCHFAB_TOKEN")}


@lru_cache(maxsize=1)
def _dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    p = ROOT / ".env"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                out[k.strip()] = v.strip().strip("\"'")
    return out


def key(name: str) -> str | None:
    for n in ALIASES.get(name, (name,)):
        v = os.environ.get(n) or _dotenv().get(n)
        if v:
            return v
    return None
