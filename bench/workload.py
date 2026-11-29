"""The workload.

A memory benchmark is only as honest as its access pattern. Two things about
real usage decide whether forgetting is worth anything at all:

  1. Topics recur unevenly. A handful come up constantly, most come up once.
     Modelled here as a Zipf draw over topics.
  2. Facts get restated. People tell you the same thing in different words.
     Modelled as several writes drawn from one topic centroid with noise.

Both are what make a decay policy beat FIFO. Take them out and every policy
converges, which is worth knowing: if your traffic really is uniform and
never repeats, do not bother with any of this.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class Workload:
    dim: int
    n_topics: int
    writes: list          # (topic_id, vec, text)
    queries: list         # (topic_id, vec)


def build(dim=128, n_topics=400, n_writes=8000, n_queries=2000,
          zipf_s=1.25, restate_noise=0.029, query_noise=0.048, seed=7,
          family_size=1, family_spread=0.0) -> Workload:
    """family_size > 1 groups topics into families whose centroids sit close
    together (family_spread controls how close). With families of 1 the
    centroids are independent and nearly orthogonal, which is the easy case
    and cannot expose over-merging. See README."""
    rng = np.random.default_rng(seed)

    if family_size <= 1:
        centroids = rng.normal(size=(n_topics, dim)).astype(np.float32)
    else:
        n_fam = (n_topics + family_size - 1) // family_size
        anchors = rng.normal(size=(n_fam, dim)).astype(np.float32)
        anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
        centroids = np.vstack([
            anchors[i // family_size] + rng.normal(0, family_spread, dim).astype(np.float32)
            for i in range(n_topics)])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    # Zipf over topics, truncated to the topic count
    ranks = np.arange(1, n_topics + 1)
    p = 1.0 / ranks ** zipf_s
    p /= p.sum()

    def sample(topic, noise):
        v = centroids[topic] + rng.normal(0, noise, dim).astype(np.float32)
        return v / np.linalg.norm(v)

    writes = []
    for i in range(n_writes):
        t = int(rng.choice(n_topics, p=p))
        writes.append((t, sample(t, restate_noise), f"t{t}:w{i}"))

    queries = []
    for _ in range(n_queries):
        t = int(rng.choice(n_topics, p=p))
        queries.append((t, sample(t, query_noise)))

    return Workload(dim, n_topics, writes, queries)
