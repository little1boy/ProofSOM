# -*- coding: utf-8 -*-
"""Local label agreement distribution on the candidate pool (Fig. 3c).

Following Algorithm 1, candidates of all classes are sampled with seed 13 and
capped at 1000 per class, featurized, and the k = 10 neighbourhood is computed
over the whole pool before agreement is summarized per class. Computing the
neighbourhood inside a single class would give 1 for every candidate and would
not show the class-boundary effect the figure is meant to report.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(os.path.dirname(HERE), "data")
os.chdir(DATA)

import numpy as np  # noqa: E402
import iot_lib as I  # noqa: E402

CAP, KNN, SEED = 1000, 10, 13
rng = random.Random(SEED)
cats = I.dataset_meta("edge")[4]

ix = I.build_index("edge")
wanted = set()
for c in cats:
    idxs = ix["pool"].get(c, [])
    if len(idxs) > CAP:
        idxs = rng.sample(idxs, CAP)
    wanted |= set(idxs)

rows = {i: f for i, f in I._collect("edge", wanted)}
rows = [rows[i] for i in sorted(rows)]
names = I.feature_names("edge")
vecs, _, _ = I.featurize_iot(rows, names)
M = np.array([vecs[r["idx"]] for r in rows])
n = len(rows)

CH = 512
nn = np.zeros((n, KNN), dtype=np.int64)
for lo in range(0, n, CH):
    hi = min(lo + CH, n)
    d2 = np.sum((M[lo:hi, None, :] - M[None, :, :]) ** 2, axis=2)
    for j in range(hi - lo):
        d2[j, lo + j] = np.inf
    nn[lo:hi] = np.argsort(d2, axis=1)[:, :KNN]
q = np.array([sum(1 for j in nn[i] if rows[j]["category"] == rows[i]["category"]) / KNN
              for i in range(n)])

print("pool of %d candidates, k = %d" % (n, KNN))
print("q mean %.4f sd %.4f" % (q.mean(), q.std()))
print("  q=1.0 %.3f | q>=0.8 %.3f | 0.5<=q<0.8 %.3f | q<0.5 %.3f"
      % ((q == 1).mean(), (q >= 0.8).mean(),
         ((q >= 0.5) & (q < 0.8)).mean(), (q < 0.5).mean()))

out = {"n": n, "mean": float(q.mean()), "std": float(q.std()),
       "all": {"q_eq_1": float((q == 1).mean()), "q_ge_0.8": float((q >= 0.8).mean()),
               "mid": float(((q >= 0.5) & (q < 0.8)).mean()),
               "q_lt_0.5": float((q < 0.5).mean())}}

for c in ["DDoS", "malware"]:
    mask = np.array([r["category"] == c for r in rows])
    qc = q[mask]
    if len(qc) == 0:
        continue
    print()
    print("%s class, %d candidates" % (c, len(qc)))
    print("  mean %.4f  median %.2f  min %.2f" % (qc.mean(), np.median(qc), qc.min()))
    print("  q>=0.8 %.3f | 0.5<=q<0.8 %.3f | q<0.5 %.3f"
          % ((qc >= 0.8).mean(), ((qc >= 0.5) & (qc < 0.8)).mean(), (qc < 0.5).mean()))
    out[c] = {"n": int(len(qc)), "mean": float(qc.mean()),
              "median": float(np.median(qc)), "min": float(qc.min()),
              "q_ge_0.8": float((qc >= 0.8).mean()),
              "mid": float(((qc >= 0.5) & (qc < 0.8)).mean()),
              "q_lt_0.5": float((qc < 0.5).mean())}
    hist, edges = np.histogram(qc, bins=np.arange(0, 1.11, 0.1))
    for i, h in enumerate(hist):
        if h:
            print("    %.1f-%.1f %4d %s" % (edges[i], edges[i + 1], h, "#" * int(h / 5)))

json.dump(out, open(os.path.join(HERE, "qdist.json"), "w"), indent=1)
print("\nsaved qdist.json")
