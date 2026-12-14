# -*- coding: utf-8 -*-
"""
sweep_iot.py — 物联网数据集多维信号扫描（dev 池 + test 池逐流三问/两问）。
记录 schema 与 sweep.py 一致，另附 flow_ser（序列化原记录，供锚定核验）与 idx。
用法: python sweep_iot.py --ds edge --k 1 --n 200 --seed 7 --tag t --out preds.jsonl --inline
"""
import argparse, json, os, random, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iot_lib as I
import nsl_lib as L

SERVER = "http://127.0.0.1:8090"


def post(payload, timeout=900):
    req = urllib.request.Request(SERVER + "/v1/systemone",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def query(flow, examples, ds, inline, no_ev):
    base = {
        "idx": flow["idx"],
        "label": flow["label"],
        "attack": flow["attack"],
        "category": flow["category"],
        "novel": flow.get("novel", False),
        "flow_ser": I.serialize_flow(flow, ds, inline),
    }
    if no_ev:
        body = I.build_request(flow, examples, ds, inline=inline)
        t0 = time.perf_counter()
        resp = post(body)
        dt = time.perf_counter() - t0
        ans = resp.get("answers", {})
        att = ans.get("is_attack", {})
        cat = ans.get("category", {})
        base.update({
            "p_attack": float(att.get("noul", 0.5)),
            "cat_choice": cat.get("choice"),
            "cat_conf": float(cat.get("confidence", 0.0)),
            "cat_probs": cat.get("probabilities", {}),
            "ev_none": None, "ev_top1": None, "ev_top1_p": None,
            "ev_top3_mass": 0.0, "ev_probs": {},
            "latency_s": round(dt, 3),
        })
        return base
    body = I.build_request_qev(flow, examples, ds, inline=inline)
    t0 = time.perf_counter()
    resp = post(body)
    dt = time.perf_counter() - t0
    ans = resp.get("answers", {})
    att = ans.get("is_attack", {})
    cat = ans.get("category", {})
    ev = ans.get("evidence", {})
    ev_probs = ev.get("probabilities", {}) or {}
    top = sorted(ev_probs.items(), key=lambda kv: -kv[1])
    base.update({
        "p_attack": float(att.get("noul", 0.5)),
        "cat_choice": cat.get("choice"),
        "cat_conf": float(cat.get("confidence", 0.0)),
        "cat_probs": cat.get("probabilities", {}),
        "ev_none": ev.get("none_probability"),
        "ev_top1": top[0][0] if top else None,
        "ev_top1_p": top[0][1] if top else None,
        "ev_top3_mass": round(sum(p for _, p in top[:3]), 4) if top else 0.0,
        "ev_probs": ev_probs,
        "latency_s": round(dt, 3),
    })
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["edge", "medsec", "cic", "ton", "nba"])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--inline", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="t")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-only", action="store_true", help="只测 test 池, 跳过 dev 池")
    ap.add_argument("--examples-file", required=True, help="示例清单 JSON")
    ap.add_argument("--no-ev", action="store_true", help="两问协议(不提问证据)")
    ap.add_argument("--eval-cache", default=None, help="预采样评估集 JSONL（跳过在线采样）")
    ap.add_argument("--dev-cache", default=None, help="预采样 dev 池 JSONL（跳过在线采样）")
    args = ap.parse_args()

    examples = L.load_examples_from_file(args.examples_file)
    print(f"[examples] loaded {len(examples)} from {args.examples_file}", flush=True)

    if args.eval_cache:
        test_flows = [json.loads(l) for l in open(args.eval_cache, encoding="utf-8")]
    else:
        test_flows = I.sample_eval(args.ds, args.n, args.seed)
    print(f"[eval] {len(test_flows)} flows (seed {args.seed})", flush=True)

    out = open(args.out, "w", encoding="utf-8")
    count = 0
    pools = [("test", test_flows)]
    if not args.test_only:
        if args.dev_cache:
            dev = [json.loads(l) for l in open(args.dev_cache, encoding="utf-8")]
        else:
            dev = I.sample_dev(args.ds, seed=7)
        pools = [("dev", dev), ("test", test_flows)]
    for split, pool in pools:
        for i, f in enumerate(pool):
            rec = query(f, examples, args.ds, args.inline, args.no_ev)
            rec["split"] = split
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count % 50 == 0:
                print(f"[{args.tag}] {count} records", flush=True)
    out.close()
    print(f"done: {count} records -> {args.out}")


if __name__ == "__main__":
    main()
