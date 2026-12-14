# -*- coding: utf-8 -*-
"""
fig2_reference_shaping.py — Fig 2 参考条件塑形示意（真实数据 PCA 投影）。
Brief:
- 单图回答: 参考条件塑形在真实特征空间中把参考放到哪里, 随机参考可能落到哪里。
- 面板: (a) DDoS 类 PCA 投影 (b) malware 类 PCA 投影 (c) DDoS 类 q(x) 直方图(保留/滤除 + τ)。
- 颜色: 保留样本深灰, 滤除样本浅灰空心(图例说明=低一致率), medoid=强调蓝星,
  随机参考=强调蓝菱形(同一种强调色, 两种形状区分), 无红(无错误路径)。
- 全部为实测数据(seed 13 候选池, kNN=10, τ=0.8); 坐标轴隐藏刻度数值, 只表相对位置。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

INK = "#111111"
GREY_KEPT = "#3C4043"
GREY_FILT = "#B7BDC4"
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
                     "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK})

D = json.load(open("fig2_data.json", encoding="utf-8"))
TAU = D["tau"]

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))

for ax, key, title in [
    (axes[0], "DDoS", "a　DDoS 类"),
    (axes[1], "malware", "b　malware 类"),
]:
    c = D[key]
    xs = [p[0] for p in c["coords"]]
    ys = [p[1] for p in c["coords"]]
    kept = c["kept"]
    ax.scatter([x for x, k in zip(xs, kept) if k],
               [y for y, k in zip(ys, kept) if k],
               s=7, color=GREY_KEPT, alpha=0.55, lw=0, label="保留候选")
    ax.scatter([x for x, k in zip(xs, kept) if not k],
               [y for y, k in zip(ys, kept) if not k],
               s=9, facecolors="none", edgecolors=GREY_FILT, alpha=0.6, lw=0.7,
               label="共识滤除（q<τ）")
    ax.scatter(*c["medoid"], s=90, marker="*", color=ACCENT, edgecolors=INK,
               lw=0.6, zorder=5, label="medoid 参考")
    ax.scatter(*c["random"], s=70, marker="D", color=ACCENT, edgecolors=INK,
               lw=0.6, zorder=5, label="随机参考")
    # 质心
    cx = sum(xs) / len(xs); cy = sum(ys) / len(ys)
    ax.plot([cx, c["random"][0]], [cy, c["random"][1]], ls=(0, (2, 2)),
            color=GREY_FILT, lw=0.8, zorder=1)
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

ax = axes[2]
c = D["DDoS"]
qv = c["qvals"]
ax.hist([q for q, k in zip(qv, c["kept"]) if k], bins=12, range=(0, 1.05),
        color=GREY_KEPT, alpha=0.75, label="保留候选")
ax.hist([q for q, k in zip(qv, c["kept"]) if not k], bins=12, range=(0, 1.05),
        color=GREY_FILT, alpha=0.85, label="共识滤除")
ax.axvline(TAU, color=ACCENT, lw=1.2, ls=(0, (4, 2)))
ax.text(TAU + 0.02, ax.get_ylim()[1] * 0.92, "τ=0.8", color=ACCENT,
        fontsize=7.5, va="top")
ax.set_xlabel("局部标签一致率 q(x)", fontsize=7.5)
ax.set_ylabel("候选数", fontsize=7.5)
ax.tick_params(labelsize=6.5)
ax.set_title("c　DDoS 类 q(x) 分布", fontsize=8.5, pad=4)
ax.set_xlim(0, 1.05)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", handlelength=1.4)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

# 图例（a 面板底部共用）
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5,
           frameon=False, bbox_to_anchor=(0.36, -0.10))

plt.tight_layout(pad=0.4)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig2_reference_shaping.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig2_reference_shaping.pdf/.svg/.png")
print("medoid_d:", D["DDoS"]["medoid_dist"], "random_d:", D["DDoS"]["random_dist"])
print("malware medoid_d:", D["malware"]["medoid_dist"],
      "malware random_d:", D["malware"]["random_dist"])
