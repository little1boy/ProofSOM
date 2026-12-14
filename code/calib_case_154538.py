# -*- coding: utf-8 -*-
"""Single-flow calibration on the case-study flow of Edge-IIoTset (index 154538).

The manuscript reports, under the reference condition,
    p_attack = 0.80910114085834
    cat_choice = DDoS, cat_conf = 0.7259409690048919
    ev_top1 = ip.src_host, ev_top1_p = 0.3828, ev_none = 0.09703795561200583
with frame.time = 2021 23:23:19.558587000 and ip.src_host = 202.141.240.108 in
the serialized record. This script rebuilds the three-question request for the
same row and prints the answer next to those values. A decision server has to
be running on port 8090, see the README.
"""
import csv
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(os.path.dirname(HERE), "data")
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
    print("row %d not found" % TARGET)
    sys.exit(1)

print("row %d, first two columns" % TARGET, row[:2])
flow = I.row_to_flow("edge", TARGET, row)
ser = I.serialize_flow(flow, "edge", True)
print("serialized excerpt", ser[:90])
print("label=%s category=%s attack=%s" % (flow["label"], flow["category"], flow["attack"]))

examples = json.load(open(os.path.join(HERE, "examples_iot_edge_s13_k1.json"), encoding="utf-8"))
print("%d examples, categories %s" % (len(examples), [e["category"] for e in examples]))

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
print("measured")
print("  p_attack      %.6f" % att)
print("  cat           %s  conf %.4f" % (cat["choice"], cat["confidence"]))
print("  ev_top1       %s  p %.4f" % (top[0][0], top[0][1]))
print("  ev_none       %.6f" % (ev.get("none_probability") or 0))
print("  timing        %s ms" % data.get("timing_ms", {}).get("wall"))
print()
print("manuscript")
print("  p_attack      0.809101")
print("  cat           DDoS  conf 0.7259")
print("  ev_top1       ip.src_host  p 0.3828")
print("  ev_none       0.097038")
print()
print("delta p_attack %.6f" % (att - 0.80910114085834))
