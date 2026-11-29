"""The store itself. Holds a fixed number of items and decides what to drop."""
from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Item:
    key: str
    vec: np.ndarray
    text: str
    born: float                      # logical time of first write
    last_seen: float
    strength: float = 1.0            # grows each time the item is retrieved
    merged: int = 1                  # how many writes collapsed into this one

    def age(self, now: float) -> float:
        return now - self.last_seen


class Store:
    """A bounded associative memory.

    Everything is kept in one array so scoring is a single matmul. That matters
    more than it sounds: the whole point of the decay policies is that they run
    on every query, so they have to be cheap or they are not worth having.
    """

    def __init__(self, dim: int, capacity: int, policy):
        self.dim = dim
        self.capacity = capacity
        self.policy = policy
        self.items: list[Item] = []
        self._mat: np.ndarray | None = None   # (n, dim), L2-normalised, rebuilt lazily
        self._dirty = True
        self.clock = 0.0
        self.evictions = 0
        self.merges = 0

    # --- writing ---------------------------------------------------------

    def write(self, key: str, vec: np.ndarray, text: str = "") -> None:
        self.clock += 1.0
        vec = _unit(vec)

        hit = self.policy.absorb(self, vec)
        if hit is not None:
            # near-duplicate of something we already hold: reinforce rather than
            # store a second copy. This is most of where the budget saving comes from.
            hit.strength += 1.0
            hit.last_seen = self.clock
            hit.merged += 1
            hit.vec = _unit(hit.vec * (hit.merged - 1) / hit.merged + vec / hit.merged)
            self._dirty = True
            self.merges += 1
            return

        self.items.append(Item(key, vec, text, self.clock, self.clock))
        self._dirty = True
        while len(self.items) > self.capacity:
            self._evict()

    def _evict(self) -> None:
        i = self.policy.victim(self)
        self.items.pop(i)
        self._dirty = True
        self.evictions += 1

    # --- reading ---------------------------------------------------------

    def query(self, vec: np.ndarray, k: int = 5) -> list[tuple[Item, float]]:
        if not self.items:
            return []
        self.clock += 1.0
        sims = self._matrix() @ _unit(vec)
        order = np.argsort(-sims)[:k]
        out = []
        for i in order:
            it = self.items[int(i)]
            out.append((it, float(sims[int(i)])))
        # retrieval is itself a reinforcement signal; without this, a policy that
        # uses access history has nothing to go on
        if out:
            top = out[0][0]
            top.strength += 1.0
            top.last_seen = self.clock
        return out

    def _matrix(self) -> np.ndarray:
        if self._dirty or self._mat is None:
            self._mat = np.vstack([it.vec for it in self.items]) if self.items \
                else np.zeros((0, self.dim), np.float32)
            self._dirty = False
        return self._mat

    def __len__(self) -> int:
        return len(self.items)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v
