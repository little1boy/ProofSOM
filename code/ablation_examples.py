# -*- coding: utf-8 -*-
"""
ablation_examples.py — 为 VI.B 消融生成对照示例文件:
  random   : 候选池每类随机取 K 条（无清洗、无凝练）
  consonly : 仅邻域共识清洗（含保底），随后每类随机取 K 条（无 medoid 凝练）
  medonly  : 跳过共识清洗，直接对候选池做 K-medoids 凝练
用法: python ablation_examples.py --ds edge --variant random --k 1 --seed 13
"""
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iot_lib as I
from select_examples import k_medoids

CAP = 1000
KNN = 10


def consensus_filter(rows, names):
    """与 build_pool_iot 相同的共识清洗, 返回每类保留行列表。"""
    import numpy as np
    n = len(rows)
    vecs, _, _ = I.featurize_iot(rows, names)
    M = np.array([vecs[rows[j]["idx"]] for j in range(n)])
    CH = 512
    nn = np.zeros((n, KNN), dtype=np.int64)
    for lo in range(0, n, CH):
        hi = min(lo + CH, n)
        d2 = np.sum((M[lo:hi, None, :] - M[None, :, :]) ** 2, axis=2)
        for j in range(hi - lo):
            d2[j, lo + j] = np.inf
        nn[lo:hi] = np.argsort(d2, axis=1)[:, :KNN]
    tau = 0.8 if n >= 500 else 0.5
    keep = {}
    for i in range(n):
        frac = sum(1 for j in nn[i]
                   if rows[j]["category"] == rows[i]["category"]) / KNN
        keep[rows[i]["idx"]] = frac
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    out = {}
    for c, lst in by_cat.items():
        kept = [r for r in lst if keep[r["idx"]] >= tau]
        if len(kept) < 10:
            kept = sorted(lst, key=lambda r: -keep[r["idx"]])[:max(10, len(kept))]
        out[c] = kept
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["edge", "medsec", "cic", "ton"])
    ap.add_argument("--variant", required=True,
                    choices=["random", "consonly", "medonly"])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"examples_iot_{args.ds}_s{args.seed}_{args.variant}_k{args.k}.json"
    names = I.feature_names(args.ds)
    cats = I.DS[args.ds]["cats"]
    rng = random.Random(args.seed)
    ix = I.build_index(args.ds)
    pool_picks = {}
    for c in cats:
        idxs = ix["pool"].get(c, [])
        if len(idxs) > CAP:
            idxs = rng.sample(idxs, CAP)
        pool_picks[c] = idxs
    wanted = set()
    for c in cats:
        wanted |= set(pool_picks[c])
    rows = {i: f for i, f in I._collect(args.ds, wanted)}
    cand = [rows[i] for i in sorted(wanted)]
    seen = set()
    dedup = []
    for r in cand:
        k = tuple(r["features"])
        if k not in seen:
            seen.add(k)
            dedup.append(r)
    print(f"[{args.ds}] candidates {len(dedup)}", flush=True)

    if args.variant == "random":
        pools = collections.defaultdict(list)
        for r in dedup:
            pools[r["category"]].append(r)
    elif args.variant == "consonly":
        pools = consensus_filter(dedup, names)
        for c in cats:
            if c not in pools:
                pools[c] = []
    else:  # medonly
        pools = {}
        for c in cats:
            rows_c = [r for r in dedup if r["category"] == c]
            if not rows_c:
                pools[c] = []
                continue
            vecs, _, _ = I.featurize_iot(rows_c, names)
            med_ids = k_medoids(vecs, args.k, seed=7)
            pos = {r["idx"]: p for p, r in enumerate(rows_c)}
            pools[c] = [rows_c[pos[m]] for m in med_ids]

    examples = []
    for c in cats:
        lst = pools.get(c, [])
        pick = rng.sample(lst, min(args.k, len(lst))) if lst else []
        for r in pick:
            examples.append({"values": r["features"], "category": r["category"]})
    with open(out, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)
    print(f"saved {out}: {len(examples)} examples "
          f"({[e['category'] for e in examples]})", flush=True)


if __name__ == "__main__":
    main()
