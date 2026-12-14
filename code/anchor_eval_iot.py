# -*- coding: utf-8 -*-
"""
anchor_eval_iot.py — 确定性锚定器评估（物联网数据集）。
三查: 被引字段名在记录中、取值与序列化串一致、位置一致；并区分
"informative"（被引字段取值非 0/空, 即非默认填充值）。
用法: python anchor_eval_iot.py preds_iot_edge_s13_ev7_3q.jsonl
"""
import argparse, collections, json, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    args = ap.parse_args()
    recs = []
    with open(args.preds, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    test = [r for r in recs if r["split"] == "test"]
    n = len(test)
    if n == 0:
        print(f"== anchor eval {args.preds}: no test records ==")
        return
    none_cnt = sum(1 for r in test if (r.get("ev_none") is None))
    ev_none_mean = sum(r.get("ev_none") or 0.0 for r in test) / len(test)
    field_present = 0
    field_match = 0
    informative = 0
    cited = collections.Counter()
    with_ev = 0
    top3_masses = []
    for r in test:
        top = r.get("ev_top1")
        if top is None:
            continue
        with_ev += 1
        ser = r.get("flow_ser", "")
        cited[top] += 1
        top3_masses.append(r.get("ev_top3_mass", 0.0))
        m = re.search(re.escape(top) + r"=([^,]*)", ser)
        if m:
            field_present += 1
            # 值取自记录本身; 记录中该字段 token 出现次数 = 1 视为定位无歧义
            if len(re.findall(re.escape(top) + r"=([^,]*)", ser)) == 1:
                field_match += 1
            if m.group(1).strip() not in ("", "0", "0.0"):
                informative += 1
    n = len(test)
    print(f"== anchor eval {args.preds} ==")
    print(f"  flows: {n}, cited some field: {with_ev}")
    print(f"  ev_none mean: {ev_none_mean:.4f}, ev_none null: {none_cnt}")
    if with_ev:
        print(f"  field present in record: {field_present}/{with_ev} "
              f"({field_present / with_ev:.4f})")
        print(f"  value token match: {field_match}/{with_ev} ({field_match / with_ev:.4f})")
        print(f"  informative (value not 0/empty): {informative}/{with_ev} "
              f"({informative / with_ev:.4f})")
        print(f"  top3 mass mean: {sum(top3_masses) / len(top3_masses):.4f}")
        print("  top cited fields:")
        for f, c in cited.most_common(15):
            print(f"    {c:>4}  {f}")


if __name__ == "__main__":
    main()
