# -*- coding: utf-8 -*-
"""
fig7_deployment.py — Fig 7 本地部署开销。
Brief:
- 单图回答(RQ3 开销侧 + RQ4): 本地可部署性与其证据成本, 证据增量随特征规模近似线性。
- 面板: (a) 三问/两问/增量分组柱(按特征数升序) (b) 证据增量 vs 流量特征数 + 线性拟合。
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

DS = ["CIC-IoT-2023\n(19)", "TON_IoT\n(42)", "Edge-IIoTset\n(61)", "MedSec-25\n(79)"]
NFEAT = [19, 42, 61, 79]
Q3 = [3.1, 12.5, 13.0, 21.4]
Q2 = [1.5, 4.5, 4.4, 6.1]
INC = [1.6, 8.0, 8.6, 15.3]

fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
x = np.arange(4)
w = 0.26

ax = axes[0]
ax.bar(x - w, Q3, w, color=ACCENT, label="三问")
ax.bar(x, Q2, w, color=GREY1, label="两问")
ax.bar(x + w, INC, w, color=GREY2, label="证据增量")
for i in range(4):
    ax.text(x[i] - w, Q3[i] + 0.3, f"{Q3[i]:.1f}", ha="center", fontsize=5.8)
    ax.text(x[i] + w, INC[i] + 0.3, f"{INC[i]:.1f}", ha="center", fontsize=5.8)
ax.set_xticks(x)
ax.set_xticklabels(DS, fontsize=6.5)
ax.set_ylabel("单流延迟（s/流）", fontsize=7.5)
ax.set_title("a　本地单流延迟", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.3)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

ax = axes[1]
ax.scatter(NFEAT, INC, s=42, color=ACCENT, zorder=5)
z = np.polyfit(NFEAT, INC, 1)
xx = np.linspace(10, 85, 50)
ax.plot(xx, np.polyval(z, xx), color=INK, lw=1.0, ls=(0, (4, 3)))
slope, inter = z
ax.text(0.03, 0.94, "4 点趋势线（斜率 {:.2f}）".format(slope),
        transform=ax.transAxes, fontsize=6.5, va="top")
OFF = [(6, -12), (8, -14), (6, -14), (6, 6)]  # 标注置于趋势线之外一侧
for (nx, inc, name), (ox, oy) in zip(zip(NFEAT, INC, DS), OFF):
    ax.annotate(name.split("\n")[0], (nx, inc), textcoords="offset points",
                xytext=(ox, oy), fontsize=5.8)
ax.set_xlabel("流量特征数", fontsize=7.5)
ax.set_ylabel("证据增量（s/流）", fontsize=7.5)
ax.set_title("b　证据增量随特征规模", fontsize=8.5, pad=4)
ax.tick_params(labelsize=6.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

plt.tight_layout(pad=0.4)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig7_deployment.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig7_deployment.pdf/.svg/.png")
print(f"fit: inc = {slope:.3f}*nfeat + {inter:.3f}")
