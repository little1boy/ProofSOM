# -*- coding: utf-8 -*-
"""统计候选池的 q(x) 分布，回应 R2-1(iii)。

按 Alg.1 的流程，先取各类候选（seed 13，每类 cap 1000）合成一个池，
在整池上算 k=10 邻域，再按类统计一致度。只在单类内部算会得到全 1，
那样没有意义。
"""
import json
import os
import random
import sys

DATA = r"D:\workbuddy text\proofsom\代码\data"
CODE2 = r"D:\workbuddy text\proofsom\代码\code2"
sys.path.insert(0, CODE2)
os.chdir(DATA)

import numpy as np
import iot_lib as I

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

print("池共 %d 条，k=%d" % (n, KNN))
print("全体 q 均值 %.4f 标准差 %.4f" % (q.mean(), q.std()))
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
    print("%s 类 %d 条" % (c, len(qc)))
    print("  均值 %.4f  中位 %.2f  最小 %.2f" % (qc.mean(), np.median(qc), qc.min()))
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

json.dump(out, open(os.path.join(CODE2, "qdist.json"), "w"), indent=1)
print("\nsaved qdist.json")
