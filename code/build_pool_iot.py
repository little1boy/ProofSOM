# -*- coding: utf-8 -*-
"""
build_pool_iot.py — ExCon 候选池构建（物联网数据集）。
共识清洗(kNN 标签一致) + 自适应阈值 + 稀有类保底，与 NSL-KDD 版同一算法。
用法: python build_pool_iot.py --ds edge --seed 13 --out pool_iot_edge_s13.json
"""
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iot_lib as I

CAP = 1000
KNN = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["edge", "medsec", "cic", "ton", "nba"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"pool_iot_{args.ds}_s{args.seed}.json"
    rng = random.Random(args.seed)
    names = I.feature_names(args.ds)
    cats = I.dataset_meta(args.ds)[4]
    ben_cat = "normal" if args.ds == "edge" else "Benign"

    # 池侧候选（cap 抽样）
    ix = I.build_index(args.ds)
    pool = {}
    for c in cats:
        idxs = ix["pool"].get(c, [])
        if len(idxs) > CAP:
            idxs = rng.sample(idxs, CAP)
        pool[c] = idxs
    print(f"pool candidates per cat: " + " ".join(f"{c}={len(pool[c])}" for c in cats))
    wanted = set()
    for c in cats:
        wanted |= set(pool[c])
    rows = {i: f for i, f in I._collect(args.ds, wanted)}
    rows = [rows[i] for i in sorted(wanted)]
    print(f"materialized {len(rows)}")

    # 去重
    seen = set()
    dedup = []
    for r in rows:
        k = tuple(r["features"])
        if k not in seen:
            seen.add(k)
            dedup.append(r)
    print(f"after dedup: {len(dedup)}")

    # featurize + 共识
    vecs, num_cols, cat_cols = I.featurize_iot(dedup, names)
    n = len(dedup)
    print(f"featurize: {len(num_cols)} numeric cols, {len(cat_cols)} categorical")
    import numpy as np
    M = np.array([vecs[dedup[j]["idx"]] for j in range(n)])
    # 分块计算 kNN（避免 O(n^2*d) 全矩阵内存爆炸）
    CH = 512
    nn = np.zeros((n, KNN), dtype=np.int64)
    for lo in range(0, n, CH):
        hi = min(lo + CH, n)
        d2 = np.sum((M[lo:hi, None, :] - M[None, :, :]) ** 2, axis=2)
        for j in range(hi - lo):
            d2[j, lo + j] = np.inf
        nn[lo:hi] = np.argsort(d2, axis=1)[:, :KNN]
    # Two-level threshold per class pool as in Alg. 1: tau_hi when the class
    # pool holds at least 500 candidates, tau_lo otherwise.
    cat_size = {c: len(pool[c]) for c in cats}
    keep = {}
    for i in range(n):
        frac = sum(1 for j in nn[i] if dedup[j]["category"] == dedup[i]["category"]) / KNN
        keep[dedup[i]["idx"]] = frac
    kept_idx = [r["idx"] for r in dedup
                if keep[r["idx"]] >= (0.8 if cat_size[r["category"]] >= 500 else 0.5)]
    print(f"after consensus (per-class tau, kept {len(kept_idx)} of {n}): {len(kept_idx)}")

    # 稀有类保底: 每类按一致率取 top-10
    by_cat = collections.defaultdict(list)
    for r in dedup:
        if r["idx"] in kept_idx:
            by_cat[r["category"]].append(r)
    clean = {}
    for c in cats:
        lst = sorted(by_cat.get(c, []), key=lambda r: -keep[r["idx"]])
        if len(lst) < 10:
            # 保底: 从该类别全体(含被过滤)按一致率补足
            allc = sorted([r for r in dedup if r["category"] == c], key=lambda r: -keep[r["idx"]])
            lst = allc[:max(10, len(lst))]
        clean[c] = [{"idx": r["idx"], "features": r["features"], "category": r["category"]}
                    for r in lst]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False)
    print(f"=== cleaned pool per category (seed {args.seed}) ===")
    for c in cats:
        print(f"  {c}: {len(clean[c])}")
    print("saved:", out)


if __name__ == "__main__":
    main()
