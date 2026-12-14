# -*- coding: utf-8 -*-
"""用当年案例流 idx=154538 校准，对比论文记录的 p_a=0.8091。

论文与当年 preds 中该流的记录为
    p_attack = 0.80910114085834
    cat_choice = DDoS, cat_conf = 0.7259409690048919
    ev_top1 = ip.src_host, ev_top1_p = 0.3828, ev_none = 0.09703795561200583
    flow_ser 含 frame.time=2021 23:23:19.558587000, ip.src_host=202.141.240.108
"""
import csv
import json
import os
import sys
import urllib.request

DATA = r"D:\workbuddy text\proofsom\代码\data"
CODE2 = r"D:\workbuddy text\proofsom\代码\code2"
sys.path.insert(0, CODE2)
os.chdir(DATA)

import iot_lib as I  # noqa: E402

TARGET = 154538
CSV = "Edge-IIoTset dataset/ML-EdgeIIoT-dataset.csv"

row = None
with open(CSV, encoding="utf-8", errors="replace", newline="") as f:
    r = csv.reader(f)
    next(r)
    for i, x in enumerate(r):
        if i == TARGET:
            row = x
            break
if row is None:
    print("未找到行", TARGET)
    sys.exit(1)

print("读到第 %d 行，前两列" % TARGET, row[:2])
flow = I.row_to_flow("edge", TARGET, row)
ser = I.serialize_flow(flow, "edge", True)
print("序列化片段", ser[:90])
print("真值 label=%s category=%s attack=%s" % (flow["label"], flow["category"], flow["attack"]))

examples = json.load(open(os.path.join(CODE2, "examples_iot_edge_s13_k1.json"), encoding="utf-8"))
print("示例 %d 条，类别 %s" % (len(examples), [e["category"] for e in examples]))

body = I.build_request_qev(flow, examples, "edge", inline=True)
req = urllib.request.Request(
    "http://127.0.0.1:8090/v1/systemone",
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=900) as resp:
    data = json.loads(resp.read().decode("utf-8"))

a = data["answers"]
att = a["is_attack"]["noul"]
cat = a["category"]
ev = a["evidence"]
probs = ev.get("probabilities", {}) or {}
top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]

print()
print("本次结果")
print("  p_attack      %.6f" % att)
print("  cat           %s  conf %.4f" % (cat["choice"], cat["confidence"]))
print("  ev_top1       %s  p %.4f" % (top[0][0], top[0][1]))
print("  ev_none       %.6f" % (ev.get("none_probability") or 0))
print("  timing        %s ms" % data.get("timing_ms", {}).get("wall"))
print()
print("当年记录")
print("  p_attack      0.809101")
print("  cat           DDoS  conf 0.7259")
print("  ev_top1       ip.src_host  p 0.3828")
print("  ev_none       0.097038")
print()
print("差值 p_attack %.6f" % (att - 0.80910114085834))
