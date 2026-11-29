# recall

A bounded associative memory that is built to forget, and a benchmark that
measures whether forgetting well is worth anything.

Every vector store I have used is designed to remember. Under a fixed budget
that is only half the problem — something has to go, and which thing goes
turns out to matter more than I expected, though not for the reason I assumed
when I started.

## The question

Given a memory that holds at most *N* items, and a stream of writes and
queries where some topics recur and some appear once, which eviction policy
answers the most queries correctly?

Four policies, identical in every other respect:

| Policy | Rule |
|---|---|
| `fifo` | drop whatever arrived first |
| `lru` | drop whatever was read longest ago |
| `decay` | drop the lowest `strength * exp(-age / tau)`; strength grows on each read |
| `decay+consolidate` | same, but a write close enough to an existing item folds into it instead of taking a new slot |

## Result

8,000 writes, 1,000 interleaved queries, 400 topics, 128 dimensions,
Zipf(1.25) over topics. recall@1:

| Capacity | fifo | lru | decay | decay+consolidate | held |
|---|---|---|---|---|---|
| 100 | 0.732 | 0.743 | 0.763 | **0.852** | 100 |
| 200 | 0.801 | 0.805 | 0.804 | **0.905** | 200 |
| 400 | 0.849 | 0.851 | 0.853 | **0.939** | 400 |
| 800 | 0.896 | 0.892 | 0.893 | **0.958** | 800 |
| 1600 | 0.929 | 0.929 | 0.928 | **0.959** | 1251 |

Two things in that table surprised me.

**Decay on its own does nothing.** It beats FIFO by 3 points at the tightest
budget and by nothing at all above 200 items. I had assumed the recency term
was the interesting part; it is not. All of the benefit comes from
consolidation, which is the one policy that reduces what gets stored rather
than choosing more cleverly among what is stored.

**At capacity 1600 the consolidating store never fills.** It holds 1,251 items
and ignores the rest of the budget, because 6,749 of the 8,000 writes folded
into something already there. The workload has roughly 1,250 distinct things
in it and everything else is restatement. Once you are storing the distinct
things, more budget buys nothing.

The cost is real: consolidation runs a similarity check against the whole
store on every write, which is 3–5x the time per operation (67 µs vs 19 µs at
capacity 100, 371 µs vs 69 µs at 800). On this scale that is nothing. At a
million items it is the whole design problem, and you would want an ANN index
for the absorb step rather than the dense matmul used here.

## Where it breaks

Merging is the only policy here that destroys information deliberately, so it
is the only one that can be badly wrong. Sweeping the threshold at capacity
200, on a workload where topics are grouped into families of 8 with nearby
centroids:

| Threshold | recall@1 | merges | evictions |
|---|---|---|---|
| 0.80 | 0.876 | 7,430 | 370 |
| 0.88 | **0.936** | 7,363 | 437 |
| 0.92 | 0.906 | 6,451 | 1,349 |
| 0.94 | 0.846 | 3,561 | 4,239 |
| 0.96 | 0.797 | 0 | 7,800 |
| fifo (reference) | 0.802 | — | — |

An inverted U. Too high and nothing merges, so you are paying for the
similarity check and getting FIFO. Too low and distinct topics in the same
family collapse into each other: at 0.80 it still merges aggressively but
loses 6 points against the peak, because some of what it merged were different
facts that happened to be about related things.

I only found this after fixing the benchmark. See below.

## Two mistakes in the benchmark, which are worth more than the result

**The first workload was noise.** I set the restatement perturbation to
sigma=0.18 because it looked like a reasonable amount of variation. In 128
dimensions a unit vector perturbed by sigma has mean cosine
`1/sqrt(1 + sigma^2 * d)` to its centroid, so 0.18 gives 0.44 — the
"restatements" had almost nothing to do with the thing they were restating.
Consolidation never fired once across the entire sweep, every policy scored
within 0.01 of every other, and I nearly concluded that forgetting policies
do not matter. The fix was to pick sigma from that formula instead of by
feel: 0.029 for a restatement (~0.95) and 0.048 for a query (~0.88).

**The second workload could not fail.** With independent random centroids,
cross-topic cosine has a mean of 0.085, so even a threshold of 0.70 never
merges two different topics — consolidation looked unconditionally good
because the benchmark gave it nothing to get wrong. Real embeddings are not
like that; related topics sit near each other. Adding topic families with
nearby centroids is what produced the inverted U above.

The general lesson is the one I keep relearning: a benchmark where your idea
cannot lose is not evidence that your idea is good.

## Caveats

- recall@1 and recall@5 are identical at every point measured. Items are keyed
  by topic and the clusters are well separated, so if the topic is in the store
  at all it comes back at rank 1. The @5 column carries no information on this
  workload and I have left it out of the tables rather than pad them.
- Synthetic embeddings throughout. No sentence encoder, no real corpus. This
  measures the policies, not an end-to-end system, and the family structure is
  my guess at what real embedding geometry looks like rather than a measurement
  of one.
- Single-threaded, in-process, no persistence. The absorb step is a dense
  matmul over the full store.
- `tau` is fixed at 400 writes and I did not sweep it. Given that decay
  contributes almost nothing on this workload, I doubt it would change the
  conclusion, but I have not checked.

## Running it

```
python3 bench/run.py          # the capacity sweep
python3 bench/threshold.py    # the threshold sweep
python3 -m pytest tests/      # tests
```

Needs numpy and nothing else.

## Layout

```
recall/store.py       the store: write, query, evict
recall/policies.py    the four policies; absorb() and victim() are the whole interface
bench/workload.py     synthetic writes and queries, with the sigma derivation
bench/run.py          capacity sweep
bench/threshold.py    threshold sweep
results/              json output from both
```

MIT.
