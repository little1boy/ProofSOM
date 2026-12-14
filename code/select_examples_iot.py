# -*- coding: utf-8 -*-
"""select_examples_iot.py — 物联网数据集的参考示例凝练（重写版，非原文）

原始 select_examples.py 面向 NSL-KDD，从 build_pool（NSL 版）取 featurize，
类别也写死为 NSL 的五类，无法直接用于 IoT 数据集。此处沿用同一算法
（farthest-first 初始化加 PAM 式交替更新），数据接口换成 iot_lib。

输出格式与 select_examples.py 一致，即
    [{"values": [...], "category": "..."}, ...]
供 sweep_iot.py 的 --examples-file 使用。
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iot_lib as I


def k_medoids(vecs, k, seed=7, iters=30):
    """farthest-first 初始化 + PAM 式交替更新。返回 medoid 的 idx。"""
    import numpy as np
    idx = list(vecs.keys())
    M = np.array([vecs[i] for i in idx], dtype=np.float64)
    rng = random.Random(seed)
    med = [rng.randrange(len(idx))]
    for _ in range(k - 1):
        dmin = np.array([min(np.sum((M[i] - M[m]) ** 2) for m in med)
                         for i in range(len(idx))])
        med.append(int(np.argmax(dmin)))
    for _ in range(iters):
        d2 = np.sum((M[:, None, :] - M[None, med, :]) ** 2, axis=2)
        assign = np.argmin(d2, axis=1)
        new_med = []
        for c in range(k):
            members = np.where(assign == c)[0]
            if len(members) == 0:
                new_med.append(med[c])
                continue
            sub = M[members]
            cost = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=2).sum(axis=1)
            new_med.append(int(members[np.argmin(cost)]))
        if set(new_med) == set(med):
            break
        med = new_med
    return [idx[m] for m in med]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["edge", "medsec", "ton"])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pool = json.load(open(args.pool, encoding="utf-8"))
    cats = I.dataset_meta(args.ds)[4]
    names = I.feature_names(args.ds)
    out = args.out or "examples_iot_%s_s13_k%d.json" % (args.ds, args.k)

    examples = []
    for cat in cats:
        rows = pool.get(cat, [])
        if not rows:
            print("[warn] %s 池为空，跳过" % cat)
            continue
        if len(rows) < args.k:
            print("[warn] %s 只有 %d 条，少于 k=%d" % (cat, len(rows), args.k))
        vecs, _, _ = I.featurize_iot(rows, names)
        med_ids = k_medoids(vecs, args.k, seed=args.seed)
        for mi in med_ids:
            r = next(x for x in rows if x["idx"] == mi)
            examples.append({"values": r["features"], "category": r["category"]})
        print("  %-14s 池 %4d 条 -> 取 %d 条" % (cat, len(rows), len(med_ids)))

    with open(out, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)
    print("%s: %d 条示例" % (out, len(examples)))
    print("类别", [e["category"] for e in examples])


if __name__ == "__main__":
    main()
