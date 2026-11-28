"""Determinism: same manifest + same assets = identical frames (spec §2 / prompt hard constraint).

* two independently built scenes give byte-identical frames
* random access (eye physics re-simulated) equals sequential rendering
* frame hashes match tests/golden/block_A_360p.json (regenerate with ABC_UPDATE_GOLDEN=1)
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from engine.config import ROOT

pytestmark = pytest.mark.skipif(
    not (ROOT / "assets/letters/nunito/U_A/front.png").exists()
    or not (ROOT / "assets/objects/a_apple/meta.json").exists(),
    reason="needs rendered M1/M2 assets")

GOLDEN = Path(__file__).parent / "golden" / "block_A_360p.json"
FRAMES = [0, 9, 14, 40, 66, 76, 100, 150, 195, 233]


def _scene():
    from engine.compose.block import BlockSpec
    from engine.compose.factories import BlockFactory
    spec = BlockSpec(letter="A", word="apple", word_id="a_apple", font="nunito",
                     upper_color="#e01b1b", lower_color="#e01b1b", background="sky_blue", seed=7)
    return BlockFactory(spec, 360, 30, 15.71, 251)()


def _h(im) -> str:
    return hashlib.sha256(im.tobytes()).hexdigest()[:16]


def test_two_scenes_identical_and_random_access_equals_sequential():
    a, b = _scene(), _scene()
    seq = {f: _h(a.render(f)) for f in range(0, max(FRAMES) + 1) if f in FRAMES}
    rnd = {f: _h(b.render(f)) for f in reversed(FRAMES)}      # out of order → eye physics reset
    assert seq == rnd


def test_golden_frame_hashes():
    sc = _scene()
    got = {str(f): _h(sc.render(f)) for f in FRAMES}
    if os.environ.get("ABC_UPDATE_GOLDEN") or not GOLDEN.exists():
        GOLDEN.write_text(json.dumps(got, indent=1))
        pytest.skip("golden written")
    assert got == json.loads(GOLDEN.read_text())
