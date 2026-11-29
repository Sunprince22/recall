"""Run every policy over the same workload at a range of budgets."""
from __future__ import annotations
import json, sys, time, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from recall.store import Store
from recall.policies import ALL
from bench.workload import build


def evaluate(policy_name, wl, capacity, interleave=8):
    pol = ALL[policy_name]()
    st = Store(wl.dim, capacity, pol)

    qi = 0
    hits1 = hits5 = asked = 0
    t0 = time.perf_counter()

    # interleave queries with writes so recency means something
    for n, (topic, vec, text) in enumerate(wl.writes):
        st.write(f"{topic}", vec, text)
        if n % interleave == 0 and qi < len(wl.queries):
            qtopic, qvec = wl.queries[qi]; qi += 1
            res = st.query(qvec, k=5)
            if res:
                asked += 1
                got = [int(it.key) for it, _ in res]
                if got[0] == qtopic: hits1 += 1
                if qtopic in got:    hits5 += 1

    dt = time.perf_counter() - t0
    return {
        "policy": policy_name,
        "capacity": capacity,
        "recall@1": round(hits1 / asked, 4) if asked else 0.0,
        "recall@5": round(hits5 / asked, 4) if asked else 0.0,
        "queries": asked,
        "held": len(st),
        "evictions": st.evictions,
        "merges": st.merges,
        "sec": round(dt, 3),
        "us_per_op": round(1e6 * dt / (len(wl.writes) + asked), 1),
    }


def main():
    wl = build()
    caps = [100, 200, 400, 800, 1600]
    rows = []
    for cap in caps:
        for name in ALL:
            r = evaluate(name, wl, cap)
            rows.append(r)
            print(f"{name:>18}  cap={cap:>5}  r@1={r['recall@1']:.3f}  "
                  f"r@5={r['recall@5']:.3f}  held={r['held']:>5}  "
                  f"merges={r['merges']:>5}  {r['us_per_op']:>6.1f} us/op", flush=True)
    out = pathlib.Path(__file__).resolve().parents[1] / "results" / "sweep.json"
    out.write_text(json.dumps({"workload": {
        "dim": wl.dim, "topics": wl.n_topics,
        "writes": len(wl.writes), "queries": len(wl.queries)}, "rows": rows}, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
