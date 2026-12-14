# -*- coding: utf-8 -*-
"""
fig_evidence.py — Fig. 6 证据锚定与核验（3 数据集）。
(a) informative 率 / ev_none / top-3 mass 指标柱
(b) 构造性扰动拒绝矩阵（每数据集 200 条测试流全拒绝）
(c) Top-5 高频被引证据项（来自 fig5_data.json，去掉 CIC）
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import style_common as S

S.setup()
INK, BLUE, ORANGE = S.INK, S.BLUE, S.ORANGE
GREEN, VERM, GREY1, GREY3 = S.GREEN, S.VERM, S.GREY1, S.GREY3
PALE_B = S.PALE_BLUE

SHORT = ["Edge-IIoTset", "MedSec-25", "TON_IoT"]
INFORM = [0.990, 0.375, 0.925]
EV_NONE = [0.065, 0.029, 0.072]
TOP3 = [0.74, 0.46, 0.94]
D5 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig5_data.json"),
                    encoding="utf-8"))
KEYS = ["edge", "medsec", "ton"]

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 0.95], hspace=0.55, wspace=0.62)
ax_a = fig.add_subplot(gs[0, 0:2])
ax_b = fig.add_subplot(gs[0, 2:4])
ax_c = [fig.add_subplot(gs[1, i]) for i in range(3)]

# (a) 证据指标
x = np.arange(3); w = 0.26
ax_a.bar(x - w, INFORM, w, color=BLUE, label="Informative rate")
ax_a.bar(x, EV_NONE, w, color=GREY3, label="ev_none (mean)")
ax_a.bar(x + w, TOP3, w, color=GREY1, label="Top-3 mass")
ax_a.text(1, 0.41, "37.5%", ha="center", fontsize=6.6, color=VERM)
ax_a.set_xticks(x)
ax_a.set_xticklabels(SHORT, fontsize=6.4)
ax_a.set_ylim(0, 1.08)
ax_a.set_ylabel("Proportion", fontsize=7.5)
ax_a.set_title("(a) Evidence quality indicators", fontsize=8.5, pad=4)
ax_a.legend(fontsize=6, frameon=False, loc="upper left", handlelength=1.3)
S.despine(ax_a); ax_a.tick_params(labelsize=6.5)

# (b) 扰动拒绝矩阵
checks = ["Value rewrite", "Position duplication", "Unknown identifier"]
codes = ["VALUE_MISMATCH", "POSITION_AMBIGUOUS", "UNKNOWN_IDENTIFIER"]
for i in range(3):
    for j in range(3):
        ax_b.add_patch(Rectangle((j - 0.5, 2 - i - 0.5), 1.0, 1.0,
                                 facecolor=PALE_B, edgecolor="none"))
        ax_b.text(j, 2 - i, "200/200", ha="center", va="center", fontsize=5.8)
    ax_b.text(3.5, 2 - i, codes[i], va="center", fontsize=5.4, color=VERM)
ax_b.set_xlim(-0.7, 7.6)
ax_b.set_ylim(-0.7, 2.7)
ax_b.set_xticks(range(3))
ax_b.set_xticklabels(SHORT, fontsize=5.8)
ax_b.set_yticks([2, 1, 0])
ax_b.set_yticklabels(checks, fontsize=6.2)
ax_b.set_title("(b) Adversarial perturbation rejection (rejected / tested)",
               fontsize=8.5, pad=4)
ax_b.spines[:].set_visible(False)
ax_b.tick_params(length=0)

# (c) 高频引用
for k, (key, dsname) in enumerate(zip(KEYS, SHORT)):
    axx = ax_c[k]
    items = D5[key]["top"][:5][::-1]
    names = [n if len(n) <= 11 else n[:9] + "..." for n, _ in items]
    counts = [c for _, c in items]
    axx.barh(range(len(counts)), counts, 0.6, color=GREY1, edgecolor="none")
    axx.set_yticks(range(len(counts)))
    axx.set_yticklabels(names, fontsize=5.4)
    axx.set_xlim(0, 145)
    axx.set_title(dsname, fontsize=7, pad=2)
    axx.tick_params(labelsize=5.4, length=2)
    S.despine(axx)
    for j, c in enumerate(counts):
        if c >= 120:
            axx.text(6, j, str(c), va="center", ha="left", fontsize=5.2,
                     color="white")
        else:
            axx.text(c + 2.5, j, str(c), va="center", ha="left", fontsize=5.2)
fig.text(0.05, 0.012, "(c) Top-5 cited evidence fields (counts)", fontsize=8.5)

plt.tight_layout(pad=0.4)
S.save(fig, "fig_evidence")
