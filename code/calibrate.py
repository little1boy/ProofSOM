# -*- coding: utf-8 -*-
"""
calibrate.py — 步骤1(延迟核实) + 步骤2(校准验证)
- 延迟: 同一请求重复3次计时
- 校准: 训练侧 dev 池(100 benign + 100 attack)估计 θ_cal(目标FPR 0%/1%/5%)
  再用测试侧 200 流(seed 42, k=1)对比 0.5 阈值 vs θ_cal 的 F1/precision/recall/coverage/FPR
"""
import json, os, random, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsl_lib as L

SERVER = "http://127.0.0.1:8090"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nsl-kdd")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrate_results.json")


def post(payload, timeout=120):
    req = urllib.request.Request(SERVER + "/v1/systemone",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def query(flow, examples):
    body = L.build_request(flow, examples, include_label=False)
    t0 = time.perf_counter()
    resp = post(body)
    dt = time.perf_counter() - t0
    p = float(resp["answers"]["is_attack"]["noul"])
    return p, dt


def metrics(preds, theta):
    tp = fp = fn = tn = 0
    for f, p in preds:
        pred = p >= theta
        if f["attack"] and pred: tp += 1
        elif f["attack"]: fn += 1
        elif pred: fp += 1
        else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"F1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "coverage": rec, "FPR": round(fpr, 4), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main():
    train = L.load_nsl(os.path.join(DATA, "KDDTrain+.txt"))
    test = L.load_nsl(os.path.join(DATA, "KDDTest+.txt"))
    novel = L.compute_novel(train, test)
    for r in test:
        r["novel"] = novel.get(r["name"], False)
    examples = L.sample_examples(train, 1, 42)

    # ---- 步骤1: 延迟核实（同一流重复 3 次）----
    probe_flow = L.sample_eval(test, 200, 42)[0]
    lats = []
    for i in range(3):
        p, dt = query(probe_flow, examples)
        lats.append(round(dt * 1000, 2))
        print(f"[latency] check {i+1}: p={p:.3f}  {dt*1000:.1f} ms")

    # ---- 步骤2: 校准验证 ----
    # dev 池（训练侧）
    rng = random.Random(7)
    benign_pool = [r for r in train if not r["attack"]]
    attack_pool = [r for r in train if r["attack"]]
    rng.shuffle(benign_pool); rng.shuffle(attack_pool)
    dev = benign_pool[:100] + attack_pool[:100]
    dev_preds = []
    for i, f in enumerate(dev):
        p, _ = query(f, examples)
        dev_preds.append((f, p))
        if (i + 1) % 50 == 0:
            print(f"[dev] {i+1}/200")
    dev_bp = sorted(p for f, p in dev_preds if not f["attack"])
    dev_ap = sorted(p for f, p in dev_preds if f["attack"])
    n_b = len(dev_bp)

    def theta_for_fpr(target):
        for p in dev_bp:
            cnt = sum(1 for x in dev_bp if x >= p)
            if cnt <= target * n_b:
                return round(p, 4), round(cnt / n_b, 4)
        return 1.0, 0.0

    th0, fpr0 = theta_for_fpr(0.0)
    th1, fpr1 = theta_for_fpr(0.01)
    th5, fpr5 = theta_for_fpr(0.05)
    print(f"[calib] benign n={n_b}  p范围=[{dev_bp[0]:.3f}, {dev_bp[-1]:.3f}]")
    print(f"[calib] theta(FPR<=0%) = {th0} (实测FPR {fpr0})")
    print(f"[calib] theta(FPR<=1%) = {th1} (实测FPR {fpr1})")
    print(f"[calib] theta(FPR<=5%) = {th5} (实测FPR {fpr5})")

    # 测试侧 200 流重测
    test_flows = L.sample_eval(test, 200, 42)
    test_preds = []
    for i, f in enumerate(test_flows):
        p, _ = query(f, examples)
        test_preds.append((f, p))
        if (i + 1) % 50 == 0:
            print(f"[test] {i+1}/200")

    m05 = metrics(test_preds, 0.5)
    m0 = metrics(test_preds, th0)
    m1 = metrics(test_preds, th1)
    m5 = metrics(test_preds, th5)

    # dev 池上的 ECE（校准基线）
    dev_ece, _ = L.ece_from([p for _, p in dev_preds], [1 if f["attack"] else 0 for f, _ in dev_preds])

    results = {
        "latency_ms_checks": lats,
        "dev_pool": {"n": len(dev), "benign": n_b,
                     "benign_p_min": dev_bp[0], "benign_p_max": dev_bp[-1],
                     "attack_p_median": sorted(dev_ap)[len(dev_ap)//2] if dev_ap else None,
                     "ece": dev_ece},
        "thresholds": {"FPR0": {"theta": th0, "dev_fpr": fpr0},
                       "FPR1": {"theta": th1, "dev_fpr": fpr1},
                       "FPR5": {"theta": th5, "dev_fpr": fpr5}},
        "test_metrics": {"theta_0.5": m05, "theta_FPR0": m0, "theta_FPR1": m1, "theta_FPR5": m5},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n===== CALIBRATE RESULTS =====")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
