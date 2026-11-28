"""Stable hashing helpers (platform- and run-independent; Python's ``hash`` is neither)."""
from __future__ import annotations

import hashlib

import numpy as np


def stable_int(text: str, bits: int = 32) -> int:
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") & ((1 << bits) - 1)


def stable_ints(path: str) -> list[int]:
    """One 32-bit integer per path part - the ``spawn_key`` of a seed-tree node."""
    return [stable_int(p) for p in path.split("/") if p]


def array_hash(*arrays: np.ndarray) -> str:
    """Hex digest of arrays' bytes (vertex hashes for the micro test, frame hashes for the golden test)."""
    h = hashlib.blake2b(digest_size=12)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
