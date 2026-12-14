# -*- coding: utf-8 -*-
"""
emit_eval.py — 发射规则对比（纯计算，不需要模型）
读 sweep.py 产出的 JSONL，对比多组发射规则在 test 上的 F1/recall/FPR，
并用 dev 池做 FPR 匹配（θ 在 dev 上按目标 FPR 估计，再用于 test）。
规则:
  bare     : p >= θ
  cat      : p >= θ 且 cat_conf >= cmin
  ev       : p >= θ 且 ev_none <= nmax（模型声称有字段支撑）
  ev_mass  : p >= θ 且 ev_top3_mass >= mmin
用法: python emit_eval.py --preds preds_t1.jsonl
"""
import argparse, json


def load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def metrics(recs, theta, rule="bare", cmin=0.0, nmax=1.0, mmin=0.0):
    tp = fp = fn = tn = 0
    abstain = 0
    for r in recs:
        if rule == "cat" and r["cat_conf"] < cmin:
            abstain += 1; continue
        if rule == "ev" and (r["ev_none"] is None or r["ev_none"] > nmax):
            abstain += 1; continue
        if rule == "ev_mass" and r["ev_top3_mass"] < mmin:
            abstain += 1; continue
        pred = r["p_attack"] >= theta
        if r["attack"] and pred: tp += 1
        elif r["attack"]: fn += 1
        elif pred: fp += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"F1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "FPR": round(fpr, 4), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "abstain": abstain, "n": len(recs)}


def theta_for_fpr(recs, target, rule="bare", cmin=0.0, nmax=1.0, mmin=0.0):
    """在 dev 的 benign 子集上找满足 FPR<=target 的最小 theta。"""
    benign_ps = sorted(r["p_attack"] for r in recs if not r["attack"]
                       and not (rule == "cat" and r["cat_conf"] < cmin)
                       and not (rule == "ev" and (r["ev_none"] is None or r["ev_none"] > nmax))
                       and not (rule == "ev_mass" and r["ev_top3_mass"] < mmin))
    n = len(benign_ps)
    if n == 0:
        return 1.0
    for p in benign_ps:
        cnt = sum(1 for x in benign_ps if x >= p)
        if cnt <= target * n:
            return p
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    args = ap.parse_args()
    recs = load(args.preds)
    dev = [r for r in recs if r["split"] == "dev"]
    test = [r for r in recs if r["split"] == "test"]

    rules = [
        ("bare",    {"rule": "bare"}),
        ("cat",     {"rule": "cat", "cmin": 0.6}),
        ("ev",      {"rule": "ev", "nmax": 0.2}),
        ("ev_mass", {"rule": "ev_mass", "mmin": 0.5}),
    ]
    out = {}
    for name, kw in rules:
        row = {}
        for fpr_target in (None, 0.05, 0.01):
            if fpr_target is None:
                theta = 0.5
                label = "theta_0.5"
            else:
                theta = theta_for_fpr(dev, fpr_target, **kw)
                label = f"devFPR{fpr_target}_theta{round(theta, 3)}"
            row[label] = metrics(test, theta, **kw)
        out[name] = row
        print(f"--- rule {name} ---")
        for k, v in row.items():
            print(f"  {k}: F1={v['F1']} rec={v['recall']} FPR={v['FPR']} abstain={v['abstain']}")

    with open(args.preds.replace(".jsonl", "_emit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved:", args.preds.replace(".jsonl", "_emit.json"))


if __name__ == "__main__":
    main()
