"""Poly Pizza client (spec §4.4 builder 4): search -> pick CC0 (preferred) / CC-BY -> download GLB.

Licence + attribution are recorded in ``assets/models/credits.json`` (CC-BY needs a credit line).
Deterministic: candidates sorted by (licence preference, title match, tri count, id).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from engine import env
from engine.config import ROOT

API = "https://api.poly.pizza/v1.1"
MODELS = ROOT / "assets/models/polypizza"
CREDITS = ROOT / "assets/models/credits.json"


def search(query: str, limit: int = 8) -> list[dict]:
    k = env.key("POLY_PIZZA_KEY")
    if not k:
        raise RuntimeError("POLY_PIZZA key missing in .env")
    r = requests.get(f"{API}/search/{query}", headers={"x-auth-token": k},
                     params={"Limit": limit}, timeout=30)
    r.raise_for_status()
    time.sleep(0.5)
    return r.json().get("results", [])


def choose(results: list[dict], word: str, max_tris: int = 30000) -> dict | None:
    w = word.lower()
    cands = []
    for m in results:
        lic = (m.get("Licence") or "").upper()
        if "CC0" in lic:
            lp = 0
        elif "CC-BY" in lic or "CC BY" in lic:
            lp = 1
        else:
            continue                                  # unknown licence: never used
        tris = int(m.get("Tri Count") or 0)
        if tris > max_tris or not m.get("Download"):
            continue
        title_match = 0 if w in (m.get("Title") or "").lower() else 1
        cands.append((lp, title_match, tris, m["ID"], m))
    cands.sort(key=lambda t: t[:4])
    return cands[0][4] if cands else None


def fetch(word: str, queries: list[str], log=print) -> Path | None:
    for q in queries:
        m = choose(search(q), word)
        if not m:
            continue
        dest = MODELS / f"{m['ID']}.glb"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(m["Download"], timeout=90)
            r.raise_for_status()
            dest.write_bytes(r.content)
        credits = json.loads(CREDITS.read_text("utf-8")) if CREDITS.exists() else {}
        creator = m.get("Creator")
        credits[m["ID"]] = {"word": word, "title": m.get("Title"), "licence": m.get("Licence"),
                            "creator": creator.get("Username") if isinstance(creator, dict) else creator,
                            "attribution": m.get("Attribution"), "source": "poly.pizza"}
        CREDITS.parent.mkdir(parents=True, exist_ok=True)
        CREDITS.write_text(json.dumps(credits, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"[polypizza] {word}: '{m.get('Title')}' ({m.get('Licence')}) -> {dest.name}")
        return dest
    return None
