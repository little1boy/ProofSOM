# -*- coding: utf-8 -*-
"""
fig5_evidence.py — Fig 5 证据锚定与核验（GridSpec 布局版, 消除 inset 溢出）。
Brief:
- 单图回答(RQ2): 被引证据项可重算、可核验、信息量如何, 引用分布与拒绝路径。
- 布局: 上行左=证据指标柱, 上行右=扰动拒绝矩阵; 下行=四数据集 Top-5 高频引用子图。
- 强调色=informative 柱; MedSec 37.5% 标注; 拒绝矩阵无边框避免文字被线穿过。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec

INK = "#111111"
GREY1 = "#8A929B"
GREY2 = "#C4CAD1"
ACCENT = "#1F5FA8"
CELL = "#E7EEF7"

_CJK = None
for _name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]:
    for _f in font_manager.fontManager.ttflist:
        if _f.name == _name:
            _CJK = _f.name
            break
    if _CJK:
        break
_FONT = [_CJK, "DejaVu Sans"] if _CJK else ["DejaVu Sans"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": _FONT,
                     "text.color": INK, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

SHORT = ["Edge", "MedSec", "CIC", "TON"]
INFORM = [0.990, 0.375, 1.000, 0.925]
EV_NONE = [0.065, 0.029, 0.017, 0.072]
TOP3 = [0.74, 0.46, 0.42, 0.94]
D5 = json.load(open("fig5_data.json", encoding="utf-8"))
KEYS = ["edge", "medsec", "cic", "ton"]

fig = plt.figure(figsize=(7.4, 4.6))
gs = GridSpec(2, 4, height_ratios=[1.05, 0.95], hspace=0.55, wspace=0.62)
ax_a = fig.add_subplot(gs[0, 0:2])
ax_c = fig.add_subplot(gs[0, 2:4])
ax_b = [fig.add_subplot(gs[1, i]) for i in range(4)]

# (a) 证据指标
x = np.arange(4)
w = 0.26
ax_a.bar(x - w, INFORM, w, color=ACCENT, label="informative 率")
ax_a.bar(x, EV_NONE, w, color=GREY2, label="ev_none")
ax_a.bar(x + w, TOP3, w, color=GREY1, label="top3 mass")
ax_a.text(1, 0.40, "37.5%", ha="center", fontsize=6.5)
ax_a.set_xticks(x)
ax_a.set_xticklabels(SHORT, fontsize=6.5)
ax_a.set_ylim(0, 1.08)
ax_a.set_ylabel("比例", fontsize=7.5)
ax_a.set_title("a　证据指标", fontsize=8.5, pad=4)
ax_a.tick_params(labelsize=6.5)
ax_a.legend(fontsize=6, frameon=False, loc="upper left", handlelength=1.3)
for s in ["top", "right"]:
    ax_a.spines[s].set_visible(False)

# (c) 扰动拒绝矩阵（无边框色块）
checks = ["取值改写", "位置复制", "未知标识"]
codes = ["VALUE_MISMATCH", "POSITION_AMBIGUOUS", "UNKNOWN_IDENTIFIER"]
for i in range(3):
    for j in range(4):
        ax_c.add_patch(plt.Rectangle((j - 0.5, 2 - i - 0.5), 1.0, 1.0,
                                     facecolor=CELL, edgecolor="none"))
        ax_c.text(j, 2 - i, "200/200", ha="center", va="center", fontsize=5.6)
    ax_c.text(4.55, 2 - i, codes[i], va="center", fontsize=5.2)
ax_c.set_xlim(-0.7, 7.8)
ax_c.set_ylim(-0.7, 2.7)
ax_c.set_xticks(range(4))
ax_c.set_xticklabels(SHORT, fontsize=6)
ax_c.set_yticks([2, 1, 0])
ax_c.set_yticklabels(checks, fontsize=6.5)
ax_c.set_title("c　构造性扰动拒绝（拒绝数/测试数）", fontsize=8.5, pad=4)
for s in ["top", "right", "left", "bottom"]:
    ax_c.spines[s].set_visible(False)
ax_c.tick_params(length=0)

# (b) 高频引用（真实子图）
for k, (key, dsname) in enumerate(zip(KEYS, SHORT)):
    axx = ax_b[k]
    items = D5[key]["top"][:5][::-1]
    names = [n if len(n) <= 11 else n[:9] + "…" for n, _ in items]
    counts = [c for _, c in items]
    axx.barh(range(len(counts)), counts, 0.6, color=GREY1, edgecolor="none")
    axx.set_yticks(range(len(counts)))
    axx.set_yticklabels(names, fontsize=5.2)
    axx.set_xlim(0, 145)
    axx.set_title(dsname, fontsize=7, pad=2)
    axx.tick_params(labelsize=5.2, length=2)
    for s in ["top", "right"]:
        axx.spines[s].set_visible(False)
    for j, c in enumerate(counts):
        if c >= 120:
            axx.text(6, j, str(c), va="center", ha="left", fontsize=5.0,
                     color="white")
        else:
            axx.text(c + 2.5, j, str(c), va="center", ha="left", fontsize=5.0)
fig.text(0.05, 0.01, "b　Top-5 高频被引证据项（次数）", fontsize=8.5)

plt.tight_layout(pad=0.4)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig5_evidence.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig5_evidence.pdf/.svg/.png")
