"""Hierarchical seed tree (spec v3 section 0.5).

``video_seed -> SeedSequence(entropy=video_seed, spawn_key=<stable hash of each path part>)``. A node is addressed by a
stable name such as ``video/block/3/object``; its generator never depends on how many numbers *other* nodes drew, so adding a
random draw to one entity cannot change another entity (tests and reproduction stay stable). ``Node.stream(name)`` gives
every named parameter its own independent generator inside the node. The global ``random`` module is never used.
"""
from __future__ import annotations

import numpy as np

from engine.core.hashing import stable_ints


class Node:
    def __init__(self, tree: SeedTree, path: str):
        self.tree, self.path = tree, path
        self._rng: np.random.Generator | None = None
        self._streams: dict[str, np.random.Generator] = {}

    def _generator(self, path: str) -> np.random.Generator:
        ss = np.random.SeedSequence(entropy=self.tree.seed, spawn_key=tuple(stable_ints(path)))
        return np.random.Generator(np.random.PCG64(ss))

    @property
    def rng(self) -> np.random.Generator:
        """The node's own generator (sequential draws; use for structural sampling inside this entity)."""
        if self._rng is None:
            self._rng = self._generator(self.path)
        return self._rng

    def stream(self, name: str) -> np.random.Generator:
        """An independent generator for one named parameter of this node (same name -> same stream)."""
        g = self._streams.get(name)
        if g is None:
            g = self._streams[name] = self._generator(f"{self.path}/@{name}")
        return g

    def child(self, name: str) -> Node:
        return self.tree.node(f"{self.path}/{name}")

    def __repr__(self) -> str:
        return f"Node({self.path!r})"


class SeedTree:
    def __init__(self, video_seed: int):
        self.seed = int(video_seed)
        self._nodes: dict[str, Node] = {}

    def node(self, path: str) -> Node:
        n = self._nodes.get(path)
        if n is None:
            n = self._nodes[path] = Node(self, path)
        return n
