# -*- coding: utf-8 -*-
"""
fig4_ablation.py — Fig 4 消融与参考预算敏感性。
Brief:
- 单图回答(RQ1 机制侧): 参考条件塑形各组件的必要性是否成立, 完整流水线是否稳健。
- 面板: (a) 5 配置 × 4 数据集 F1 热图(单元格标注 F1 与 novel recall) (b) 完整流水线 K=1 vs K=2。
- 全部为固定 θ 与冻结测试集下的实测; 单种子单抽取, 图注声明。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

INK = "#111111"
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

CFG = ["完整 K=1", "随机参考", "仅共识清洗", "仅 medoid", "完整 K=2"]
SHORT = ["Edge", "MedSec", "CIC", "TON"]
# 行=数据集 (Edge, MedSec, CIC, TON), 列=配置
F1 = np.array([
    [0.895, 0.413, 0.798, 0.940, 0.804],
    [0.872, 0.855, 0.870, 0.584, 0.924],
    [0.716, 0.732, 0.737, 0.739, 0.670],
    [0.897, 0.772, 0.856, 0.892, 0.905],
])
NOV = [
    ["0.85", "0.00", "0.50", "0.90", "0.50"],
    ["—", "—", "—", "—", "—"],
    ["0.30", "0.30", "0.30", "0.35", "0.20"],
    ["0.90", "0.85", "0.90", "0.90", "0.95"],
]

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0),
                         gridspec_kw={"width_ratios": [1.5, 1.0]})

# (a) 热图
ax = axes[0]
im = ax.imshow(F1, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(CFG)))
ax.set_xticklabels(CFG, fontsize=6.5, rotation=20, ha="right")
ax.set_yticks(range(4))
ax.set_yticklabels([f"{d}\n(θ)" for d in SHORT], fontsize=6.5)
for i in range(4):
    for j in range(5):
        txt = f"{F1[i, j]:.3f}\nnov {NOV[i][j]}"
        color = "white" if F1[i, j] < 0.6 else INK
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.0,
                color=color)
ax.set_title("a　参考条件塑形消融（F1，含 novel recall）", fontsize=8.5, pad=4)
for s in ["top", "right", "left", "bottom"]:
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)

# (b) K=1 vs K=2（完整流水线）
ax = axes[1]
k1 = F1[:, 0]
k2 = F1[:, 4]
x = np.arange(4)
w = 0.32
ax.bar(x - w / 2, k1, w, color="#9DBBD8", label="K=1")
ax.bar(x + w / 2, k2, w, color=ACCENT, label="K=2")
for i in range(4):
    ax.text(x[i] - w / 2, k1[i] + 0.012, f"{k1[i]:.3f}", ha="center", fontsize=5.8)
    ax.text(x[i] + w / 2, k2[i] + 0.012, f"{k2[i]:.3f}", ha="center", fontsize=5.8)
ax.set_xticks(x)
ax.set_xticklabels(SHORT, fontsize=6.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1", fontsize=7.5)
ax.set_title("b　参考预算 K 的影响（完整流水线）", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6.5, frameon=False, loc="lower right", handlelength=1.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

plt.tight_layout(pad=0.4)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig4_ablation.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig4_ablation.pdf/.svg/.png")
