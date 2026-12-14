# -*- coding: utf-8 -*-
"""
fig_mlbaseline.py — V-B 同预算少样本 ML 基线对比图。
ProofSOM (K=1 参考塑形) vs. RF / XGBoost（仅用与 SOM 判决时相同的 K=1 参考示例训练），
同一 200 流测试集、同一阈值协议。(a) F1 (b) FPR。
数据来源：code2/baseline_ml_fewshot_results.json（已实测）。
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
import style_common as S

S.setup()
INK, BLUE, ORANGE = S.INK, S.BLUE, S.ORANGE
GREY1, GREY2, GREY3 = S.GREY1, S.GREY2, S.GREY3

NAMES = ["Edge-IIoTset", "MedSec-25", "TON_IoT"]

# ProofSOM：主协议 TABLE II；RF/XGB：K=1 同预算（baseline_ml_fewshot_results.json）
F1 = {
    "ProofSOM": [0.895, 0.872, 0.897],
    "RF (K=1)":  [0.869, 0.813, 0.826],
    "XGB (K=1)": [0.773, 0.773, 0.773],
}
FPR = {
    "ProofSOM": [0.081, 0.027, 0.243],
    "RF (K=1)":  [0.514, 0.784, 0.581],
    "XGB (K=1)": [1.000, 1.000, 1.000],
}
COLORS = {"ProofSOM": BLUE, "RF (K=1)": ORANGE, "XGB (K=1)": GREY2}

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
x = np.arange(3)
w = 0.26
series = list(F1.keys())

# ---- (a) F1 ----
ax = axes[0]
for j, s in enumerate(series):
    vals = F1[s]
    ax.bar(x + (j - 1) * w, vals, w, color=COLORS[s], label=s)
    for i in range(3):
        ax.text(x[i] + (j - 1) * w, vals[i] + 0.006, f"{vals[i]:.3f}",
                ha="center", fontsize=5.6, color=INK, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(NAMES, fontsize=6.6)
ax.set_ylim(0.72, 0.97)
ax.set_ylabel("F1", fontsize=7.5)
ax.set_title("(a) F1 under the identical $K{=}1$ budget", fontsize=8.2, pad=4)
S.despine(ax)
ax.tick_params(labelsize=6.6)
ax.tick_params(axis="x", length=0)

# ---- (b) FPR ----
ax = axes[1]
for j, s in enumerate(series):
    vals = FPR[s]
    ax.bar(x + (j - 1) * w, vals, w, color=COLORS[s])
    for i in range(3):
        ax.text(x[i] + (j - 1) * w, vals[i] + 0.02, f"{vals[i]:.3f}",
                ha="center", fontsize=5.6, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(NAMES, fontsize=6.6)
ax.set_ylim(0, 1.14)
ax.set_ylabel("False-positive rate", fontsize=7.5)
ax.set_title("(b) FPR: XGB degenerates to all-attack", fontsize=8.2, pad=4)
S.despine(ax)
ax.tick_params(labelsize=6.6)
ax.tick_params(axis="x", length=0)

fig.legend(series, loc="lower center", ncol=3, frameon=False, fontsize=7.0,
           handlelength=1.2, columnspacing=1.4, bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(pad=0.5)

S.save(fig, "fig_mlbaseline")
