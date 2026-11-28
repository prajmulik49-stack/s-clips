"""Video-level novelty gate (spec v3 section 1): a fingerprint of a whole video - palette histogram, stage genome, per-block object
genome ids, motion summary and dHashes of 12 sampled frames - compared with every earlier video in ``registry.sqlite``. When the plan
is too close to an earlier video the director re-plans (a fresh stream of the seed tree) before anything is rendered / kept."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from engine.core.consts import (
    NOVELTY_FRAME_BITS,
    NOVELTY_FRAMES,
    NOVELTY_HUE_BINS,
    NOVELTY_PALETTE,
    NOVELTY_STAGE,
)
from engine.core.hashing import stable_int
from engine.unique import genome as G
from engine.unique.fingerprint import dhash64, hamming


@dataclass
class VideoFingerprint:
    palette: list[float]          # saturation-weighted hue histogram of the sampled frames (sums to 1)
    stage: list[float]            # encoded stage genome
    objects: list[str]            # per-block object genome ids ("word:hash")
    motion: list[float]           # mean encoded motion genome
    hashes: list[int]             # dHashes of the sampled frames

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> VideoFingerprint:
        d = json.loads(s)
        return VideoFingerprint(d["palette"], d["stage"], d["objects"], d["motion"], [int(h) for h in d["hashes"]])


def genome_id(word: str, genome: G.Genome) -> str:
    return f"{word}:{stable_int(json.dumps(genome, sort_keys=True, default=str), 48):012x}"


def sample_indices(n_frames: int, k: int = NOVELTY_FRAMES) -> list[int]:
    return sorted({int(round((i + 0.5) * n_frames / k)) for i in range(k)})


def palette_hist(frames: list[np.ndarray], bins: int = NOVELTY_HUE_BINS) -> list[float]:
    h = np.zeros(bins)
    for fr in frames:
        hsv = cv2.cvtColor(np.ascontiguousarray(fr[..., :3]), cv2.COLOR_RGB2HSV_FULL).reshape(-1, 3).astype(np.float64)
        idx = np.minimum((hsv[:, 0] / 256.0 * bins).astype(int), bins - 1)
        np.add.at(h, idx, hsv[:, 1] * hsv[:, 2] / (255.0 * 255.0))
    return (h / max(h.sum(), 1e-9)).tolist()


def make_fingerprint(frames: list[np.ndarray], stage_vec: np.ndarray, object_ids: list[str], motion_vecs: list[np.ndarray]) -> VideoFingerprint:
    small = [cv2.resize(np.ascontiguousarray(f[..., :3]), (160, 90), interpolation=cv2.INTER_AREA) for f in frames]
    return VideoFingerprint(palette_hist(small), [float(x) for x in stage_vec], list(object_ids),
                            [float(x) for x in np.mean(motion_vecs, axis=0)] if motion_vecs else [], [dhash64(f) for f in small])


def distances(a: VideoFingerprint, b: VideoFingerprint, stage_spec: G.Spec) -> dict:
    n = min(len(a.hashes), len(b.hashes))
    frame_bits = float(np.mean([hamming(x, y) for x, y in zip(a.hashes[:n], b.hashes[:n], strict=True)])) / 64.0 if n else 1.0
    palette = 0.5 * float(np.abs(np.array(a.palette) - np.array(b.palette)).sum())
    stage = float(G.distances(stage_spec, np.array(a.stage), np.array(b.stage)[None, :])[0]) if len(a.stage) == len(b.stage) else 1.0
    shared = len(set(a.objects) & set(b.objects))
    return {"frame_bits": frame_bits, "palette": palette, "stage": stage, "shared_objects": shared}


def too_close(fp: VideoFingerprint, known: list[VideoFingerprint], stage_spec: G.Spec) -> str | None:
    """None when the video is novel, else the reason it is too close to an earlier one."""
    for i, k in enumerate(known):
        d = distances(fp, k, stage_spec)
        if d["shared_objects"]:
            return f"video #{i}: shares {d['shared_objects']} object genome(s)"
        if d["frame_bits"] < NOVELTY_FRAME_BITS:
            return f"video #{i}: sampled frames look alike (mean dHash distance {d['frame_bits']:.2f})"
        if d["palette"] < NOVELTY_PALETTE and d["stage"] < NOVELTY_STAGE:
            return f"video #{i}: same palette ({d['palette']:.2f}) and stage genome ({d['stage']:.2f})"
    return None
