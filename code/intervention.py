# -*- coding: utf-8 -*-
"""
intervention.py — S3 沙箱因果干预实验（Instant, inline, k=1）
- 100 流(60攻击+40良性, 测试侧, seed 42) × 41 字段掩码重放
- 每流先取基线判决, 再逐字段掩码后重测: flip(θ=0.5) 与 Δp
- 掩码基准: 数值字段→训练侧良性均值; 枚举字段(protocol_type/service/flag)→良性众数
- 干预一致性: 随机 100 个(流,字段)对重复干预, 比较翻转一致率
- Δ_j = mean(s_j) - flip_rate: s_j 取自 preds_k1_inline.jsonl 同批流的 evidence 概率
输出: intervention_results.json
"""
import json, os, random, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsl_lib as L

SERVER = "http://127.0.0.1:8090"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nsl-kdd")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intervention_results.json")
CAT_FIELDS = {"protocol_type", "service", "flag"}
N_ATTACK, N_BENIGN = 60, 40
THETA = 0.5


def post(payload, timeout=300):
    req = urllib.request.Request(SERVER + "/v1/systemone",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fmt_like(orig: str, num: float) -> str:
    """把掩码基准数值格式化成与原始值相同的字符串形态（位数对齐, 消除格式伪影）。"""
    if "." in orig:
        nd = len(orig.split(".")[1])
        return f"{num:.{nd}f}"
    return str(int(round(num)))


def ask(flow, examples, masked_field=None):
    feats = list(flow["features"])
    if masked_field is not None:
        j = L.FEATURES.index(masked_field)
        if masked_field in CAT_FIELDS:
            feats[j] = BASELINE[masked_field]
        else:
            try:
                b = float(BASELINE[masked_field])
                feats[j] = fmt_like(flow["features"][j], b)
            except ValueError:
                feats[j] = BASELINE[masked_field]
    body = L.build_request({**flow, "features": feats}, examples, include_label=False, inline=True)
    t0 = time.perf_counter()
    resp = post(body)
    dt = time.perf_counter() - t0
    p = float(resp["answers"]["is_attack"]["noul"])
    return p, dt


def main():
    global BASELINE
    train = L.load_nsl(os.path.join(DATA, "KDDTrain+.txt"))
    test = L.load_nsl(os.path.join(DATA, "KDDTest+.txt"))
    novel = L.compute_novel(train, test)
    for r in test:
        r["novel"] = novel.get(r["name"], False)
    examples = L.sample_examples(train, 1, 42)

    # 掩码基准（训练侧良性统计）
    benign_train = [r for r in train if not r["attack"]]
    BASELINE = {}
    for j, name in enumerate(L.FEATURES):
        vals = [r["features"][j] for r in benign_train]
        if name in CAT_FIELDS:
            BASELINE[name] = max(set(vals), key=vals.count)
        else:
            nums = [float(v) for v in vals if v.replace(".", "", 1).isdigit()]
            BASELINE[name] = f"{sum(nums) / len(nums):.3f}" if nums else "0"
    print("baseline done")

    # 100 流: 60 攻击 + 40 良性（测试侧）
    rng = random.Random(42)
    atk = [r for r in test if r["attack"]]; ben = [r for r in test if not r["attack"]]
    rng.shuffle(atk); rng.shuffle(ben)
    flows = atk[:N_ATTACK] + ben[:N_BENIGN]
    print(f"flows: {len(flows)} (attack {N_ATTACK}, benign {N_BENIGN})")

    # 为这 100 流收集 s_j（evidence 概率），与干预结果对齐计算 Δ_j
    s_j = {name: [] for name in L.FEATURES}
    print("collecting s_j (evidence probs) for the 100 flows...")
    for i, f in enumerate(flows):
        body = L.build_request_qev(f, examples, include_label=False, inline=True)
        resp = post(body)
        ev = resp.get("answers", {}).get("evidence", {})
        probs = ev.get("probabilities", {}) or {}
        for name in L.FEATURES:
            s_j[name].append(float(probs.get(name, 0.0)))
        if (i + 1) % 25 == 0:
            print(f"[s_j] {i+1}/{len(flows)}")

    # 主干预循环
    base_p = {}
    flips = {name: [] for name in L.FEATURES}          # 每字段翻转记录
    delta_p = {name: [] for name in L.FEATURES}
    split_flips = {name: {"attack": [], "benign": []} for name in L.FEATURES}
    print("starting interventions...")
    count = 0
    for f in flows:
        fid = id(f)
        p0, _ = ask(f, examples)
        base_p[fid] = p0
        for name in L.FEATURES:
            pm, _ = ask(f, examples, masked_field=name)
            flip = int((p0 >= THETA) != (pm >= THETA))
            flips[name].append(flip)
            delta_p[name].append(pm - p0)
            split_flips[name]["attack" if f["attack"] else "benign"].append(flip)
            count += 1
            if count % 500 == 0:
                print(f"[interv] {count} requests")
    print(f"interventions done: {count} requests")

    # 干预一致性: 随机 100 对重复
    rng2 = random.Random(7)
    consist_hits = 0
    for _ in range(100):
        f = rng2.choice(flows)
        name = rng2.choice(L.FEATURES)
        p0 = base_p[id(f)]
        pm1, _ = ask(f, examples, masked_field=name)
        pm2, _ = ask(f, examples, masked_field=name)
        if int((p0 >= THETA) != (pm1 >= THETA)) == int((p0 >= THETA) != (pm2 >= THETA)):
            consist_hits += 1
    consistency = consist_hits / 100

    # 汇总 τ_j 与 Δ_j
    table = {}
    for name in L.FEATURES:
        fr = sum(flips[name]) / len(flips[name])
        s_mean = sum(s_j[name]) / len(s_j[name])
        table[name] = {
            "flip_rate": round(fr, 4),
            "flip_attack": round(sum(split_flips[name]["attack"]) / max(1, len(split_flips[name]["attack"])), 4),
            "flip_benign": round(sum(split_flips[name]["benign"]) / max(1, len(split_flips[name]["benign"])), 4),
            "mean_delta_p": round(sum(delta_p[name]) / len(delta_p[name]), 4),
            "mean_s": round(s_mean, 4),
            "delta_assoc": round(s_mean - fr, 4),   # 关联膨胀量 Δ_j
        }
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["flip_rate"])

    results = {
        "setup": {"n_flows": len(flows), "n_attack": N_ATTACK, "n_benign": N_BENIGN,
                  "fields": len(L.FEATURES), "theta": THETA, "baseline": BASELINE,
                  "requests": count + 100 + len(flows)},
        "consistency": consistency,
        "top10_flip": [(n, t["flip_rate"], t["flip_attack"], t["flip_benign"]) for n, t in ranked[:10]],
        "top10_delta_assoc": sorted(table.items(), key=lambda kv: -kv[1]["delta_assoc"])[:10],
        "table": table,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n===== 干预结果 =====")
    print("consistency:", consistency)
    print("top10 因果字段(flip_rate):")
    for n, t in ranked[:10]:
        print(f"  {n:28s} flip={t['flip_rate']:.3f} (attack {t['flip_attack']:.3f} / benign {t['flip_benign']:.3f})  Δp={t['mean_delta_p']:+.3f}  s={t['mean_s']:.3f}  Δ={t['delta_assoc']:+.3f}")
    print("\ntop10 关联膨胀(Δ_j = s - flip):")
    for n, t in sorted(table.items(), key=lambda kv: -kv[1]["delta_assoc"])[:10]:
        print(f"  {n:28s} s={t['mean_s']:.3f} flip={t['flip_rate']:.3f} Δ={t['delta_assoc']:+.3f}")


if __name__ == "__main__":
    main()
