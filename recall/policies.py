"""Forgetting policies.

Each one answers two questions: when a write arrives, does it fold into
something we already hold (absorb), and when we are over budget, what goes
(victim). Everything else about the store is identical, so any difference in
the benchmark is attributable to these two methods.
"""
from __future__ import annotations
import math
import numpy as np


class Fifo:
    """Drop whatever arrived first. The baseline nobody admits to shipping."""
    name = "fifo"

    def absorb(self, store, vec):
        return None

    def victim(self, store) -> int:
        return int(np.argmin([it.born for it in store.items]))


class Lru:
    """Drop whatever was touched longest ago."""
    name = "lru"

    def absorb(self, store, vec):
        return None

    def victim(self, store) -> int:
        return int(np.argmin([it.last_seen for it in store.items]))


class Decay:
    """Keep what is both strong and recent.

    score = strength * exp(-age / tau)

    tau is in writes, not seconds, because the store has no wall clock and a
    memory that forgets faster when the user is busy is wrong in an obvious way.
    """
    name = "decay"

    def __init__(self, tau: float = 400.0):
        self.tau = tau

    def absorb(self, store, vec):
        return None

    def score(self, store) -> np.ndarray:
        now = store.clock
        return np.array([it.strength * math.exp(-it.age(now) / self.tau)
                         for it in store.items], np.float32)

    def victim(self, store) -> int:
        return int(np.argmin(self.score(store)))


class DecayConsolidate(Decay):
    """Decay, plus: fold a write into an existing item when it is close enough.

    The threshold is the whole design. Too low and distinct facts get merged
    into mush; too high and it never fires and you are just running Decay with
    extra matmuls. See the README for where it actually breaks.
    """
    name = "decay+consolidate"

    def __init__(self, tau: float = 400.0, threshold: float = 0.92):
        super().__init__(tau)
        self.threshold = threshold

    def absorb(self, store, vec):
        if not store.items:
            return None
        sims = store._matrix() @ vec
        i = int(np.argmax(sims))
        if float(sims[i]) >= self.threshold:
            return store.items[i]
        return None


ALL = {
    "fifo": Fifo,
    "lru": Lru,
    "decay": Decay,
    "decay+consolidate": DecayConsolidate,
}
