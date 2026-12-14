# -*- coding: utf-8 -*-
"""从 preds jsonl 算论文口径的指标。

阈值取数据集对应的 θ（Edge 0.35）。攻击判定用 p_attack >= θ，
类别取 cat_choice，novel 召回按 novel 标记统计。
"""
import argparse
import json

THETA = {"edge": 0.35, "ton": 0.50, "medsec": 0.72}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--ds", default="edge")
    ap.add_argument("--theta", type=float, default=None)
    args = ap.parse_args()
    th = args.theta if args.theta is not None else THETA[args.ds]

    recs = [json.loads(l) for l in open(args.preds, encoding="utf-8")]
    recs = [r for r in recs if r.get("split") == "test"] or recs
    tp = fp = tn = fn = 0
    cat_ok = cat_n = 0
    nov_hit = nov_n = 0
    lat = []
    ev_none = []
    for r in recs:
        pred = r["p_attack"] >= th
        truth = bool(r["attack"])
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
        else:
            tn += 1
        if r.get("cat_choice") is not None:
            cat_n += 1
            if r["cat_choice"] == r["category"]:
                cat_ok += 1
        if r.get("novel"):
            nov_n += 1
            if pred:
                nov_hit += 1
        if r.get("latency_s"):
            lat.append(r["latency_s"])
        if r.get("ev_none") is not None:
            ev_none.append(r["ev_none"])

    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    acc = (tp + tn) / len(recs)

    print("样本 %d 条，θ=%.2f" % (len(recs), th))
    print("  TP %d  FP %d  TN %d  FN %d" % (tp, fp, tn, fn))
    print("  P %.4f  R %.4f  F1 %.4f  FPR %.4f  Acc %.4f" % (p, rc, f1, fpr, acc))
    print("  类别准确率 %.4f (%d/%d)" % (cat_ok / cat_n if cat_n else 0, cat_ok, cat_n))
    if nov_n:
        print("  novel 召回 %.4f (%d/%d)" % (nov_hit / nov_n, nov_hit, nov_n))
    if lat:
        lat.sort()
        print("  单流耗时 中位 %.2fs  均值 %.2fs  范围 %.2f 到 %.2f"
              % (lat[len(lat) // 2], sum(lat) / len(lat), lat[0], lat[-1]))
    if ev_none:
        print("  none 概率 均值 %.4f（引用一致性需 anchor_eval 复核）"
              % (sum(ev_none) / len(ev_none)))


if __name__ == "__main__":
    main()
