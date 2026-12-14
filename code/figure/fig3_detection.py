# -*- coding: utf-8 -*-
"""
fig3_detection.py — Fig 3 四数据集检测表现（hero 图）。
Brief:
- 单图回答(RQ1): 塑形参考下四数据集的检测水平与精确率/召回率权衡, 以及未知攻击召回。
- 面板: (a) P/R/F1 分组柱 (b) FPR (c) novel recall + Wilson 95% CI (n=20, MedSec 不适用)。
- hero=面板(a); 强调色只用于 F1 与 novel recall; P/R 中性灰; FPR 深灰并标注 TON 0.243。
- 统计入图: novel recall 画 95% Wilson 区间; 图注声明单种子冻结评估集。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

INK = "#111111"
GREY1 = "#8A929B"
GREY2 = "#C4CAD1"
ACCENT = "#1F5FA8"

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

DS = ["Edge-IIoTset", "MedSec-25", "CIC-IoT-2023", "TON_IoT"]
SHORT = ["Edge", "MedSec", "CIC", "TON"]
TH = [0.35, 0.72, 0.50, 0.50]
P = [0.947, 0.980, 0.960, 0.867]
R = [0.849, 0.786, 0.571, 0.929]
F1 = [0.895, 0.872, 0.716, 0.897]
FPR = [0.081, 0.027, 0.041, 0.243]
NOV = {0: (17, 20), 2: (6, 20), 3: (18, 20)}  # MedSec 不适用


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
x = np.arange(4)
w = 0.26

# (a) P/R/F1
ax = axes[0]
ax.bar(x - w, P, w, color=GREY2, label="精确率 P")
ax.bar(x, R, w, color=GREY1, label="召回率 R")
ax.bar(x + w, F1, w, color=ACCENT, label="F1")
for i in range(4):
    ax.text(x[i] + w, F1[i] + 0.01, f"{F1[i]:.3f}", ha="center",
            fontsize=6, color=ACCENT)
ax.set_xticks(x)
ax.set_xticklabels([f"{s}\n(θ={t})" for s, t in zip(SHORT, TH)], fontsize=6.2)
ax.set_ylim(0, 1.08)
ax.set_ylabel("分数", fontsize=7.5)
ax.set_title("a　攻击检测", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# (b) FPR
ax = axes[1]
bars = ax.bar(x, FPR, 0.5, color=GREY1)
bars[3].set_color(INK)
for i in range(4):
    ax.text(x[i], FPR[i] + 0.008, f"{FPR[i]:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{s}\n(θ={t})" for s, t in zip(SHORT, TH)], fontsize=6.2)
ax.set_ylim(0, 0.30)
ax.set_ylabel("误报率 FPR", fontsize=7.5)
ax.set_title("b　误报率", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# (c) novel recall + Wilson CI
ax = axes[2]
labels, ks, ns = [], [], []
for i in (0, 2, 3):
    k, n = NOV[i]
    labels.append(SHORT[i]); ks.append(k); ns.append(n)
xx = np.arange(3)
p_hat = [k / n for k, n in zip(ks, ns)]
lo, hi = zip(*[wilson(k, n) for k, n in zip(ks, ns)])
yerr = [[p - l for p, l in zip(p_hat, lo)], [h - p for h, p in zip(hi, p_hat)]]
ax.bar(xx, p_hat, 0.5, color=ACCENT, yerr=yerr, capsize=3,
       error_kw=dict(lw=0.9, color=INK))
for i in range(3):
    ax.text(xx[i], hi[i] + 0.02, f"{ks[i]}/{ns[i]}", ha="center", fontsize=6.5)
ax.set_xticks(xx)
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("未知攻击召回率", fontsize=7.5)
ax.set_title("c　未知攻击召回（95% Wilson CI）", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

plt.tight_layout(pad=0.4)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig3_detection.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig3_detection.pdf/.svg/.png")
for i in (0, 2, 3):
    k, n = NOV[i]
    print(DS[i], "wilson:", tuple(round(v, 3) for v in wilson(k, n)))
