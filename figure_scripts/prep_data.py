# -*- coding: utf-8 -*-
"""
prep_data.py — 从 code2 的 preds jsonl 重算全部绘图数据（去 CIC，3 数据集）。
输出: figure_scripts/fig_data.json
- 验证 TABLE II 的 P/R/F1/FPR（给定 θ）
- 混淆矩阵（cat_choice vs category, test split）
- 两问/三问 p_attack 对照（非干扰散点）
"""
import json, os, sys
from collections import Counter

CODE2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_data.json")

DS = {
    "edge":   {"theta": 0.35, "name": "Edge-IIoTset"},
    "medsec": {"theta": 0.72, "name": "MedSec-25"},
    "ton":    {"theta": 0.50, "name": "TON_IoT"},
}

def load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs

out = {"datasets": {}}
for ds, meta in DS.items():
    r3 = load(os.path.join(CODE2, f"preds_iot_{ds}_s13_ev7_3q.jsonl"))
    r2 = load(os.path.join(CODE2, f"preds_iot_{ds}_s13_ev7_2q.jsonl"))
    test3 = [r for r in r3 if r.get("split") == "test"]
    test2 = {r["idx"]: r for r in r2 if r.get("split") == "test"}
    theta = meta["theta"]

    # --- 检测指标 ---
    tp = fp = fn = tn = 0
    for r in test3:
        pred = r["p_attack"] >= theta
        if r["attack"] and pred: tp += 1
        elif r["attack"]: fn += 1
        elif pred: fp += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    print(f"[{ds}] n={len(test3)} P={prec:.4f} R={rec:.4f} F1={f1:.4f} FPR={fpr:.4f} (theta={theta})")

    # --- novel recall ---
    novel = [r for r in test3 if r.get("novel")]
    n_novel_hit = sum(1 for r in novel if r["p_attack"] >= theta)
    print(f"[{ds}] novel: {n_novel_hit}/{len(novel)}")

    # --- 类别准确率 + 混淆矩阵 ---
    cats = sorted({r["category"] for r in test3})
    cm = Counter()
    cat_acc = 0
    for r in test3:
        cm[(r["category"], r.get("cat_choice") or "none")] += 1
        if r.get("cat_choice") == r["category"]:
            cat_acc += 1
    print(f"[{ds}] cat_acc={cat_acc/len(test3):.4f}  cats={cats}")

    # --- 非干扰: 3q vs 2q p_attack 对照 ---
    pairs = []
    for r in test3:
        q = test2.get(r["idx"])
        if q is not None:
            pairs.append([r["p_attack"], q["p_attack"]])
    dps = [a - b for a, b in pairs]
    mean_d = sum(dps) / len(dps) if dps else 0.0
    maxd = max(abs(d) for d in dps) if dps else 0.0
    print(f"[{ds}] 2q/3q pairs={len(pairs)} mean|dp|={mean_d:.6f} max|dp|={maxd:.6f}")

    out["datasets"][ds] = {
        "name": meta["name"], "theta": theta, "n": len(test3),
        "P": round(prec, 4), "R": round(rec, 4), "F1": round(f1, 4),
        "FPR": round(fpr, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "novel_hit": n_novel_hit, "novel_n": len(novel),
        "cat_acc": round(cat_acc / len(test3), 4),
        "cats": cats,
        "confusion": {f"{a}->{b}": c for (a, b), c in sorted(cm.items())},
        "noninterf": pairs,
    }

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("saved:", OUT)
