"""Where does consolidation stop helping and start destroying facts?

Merging is the only policy here that loses information on purpose, so it is
the only one with a way to be badly wrong. This sweeps the threshold at a
fixed budget to find the edge.
"""
from __future__ import annotations
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from recall.store import Store
from recall.policies import DecayConsolidate
from bench.workload import build
from bench.run import evaluate
from recall.policies import ALL


def main():
    wl = build()
    rows = []
    for th in [0.70, 0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99]:
        ALL["_probe"] = lambda th=th: DecayConsolidate(threshold=th)
        r = evaluate("_probe", wl, 200)
        r["threshold"] = th
        rows.append(r)
        print(f"  th={th:.2f}  r@1={r['recall@1']:.3f}  held={r['held']:>4}  "
              f"merges={r['merges']:>5}  evictions={r['evictions']:>5}", flush=True)
    del ALL["_probe"]
    out = pathlib.Path(__file__).resolve().parents[1] / "results" / "threshold.json"
    out.write_text(json.dumps(rows, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
