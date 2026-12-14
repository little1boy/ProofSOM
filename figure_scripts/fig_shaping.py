# -*- coding: utf-8 -*-
"""
fig_shaping.py — Fig. 3 参考条件塑形效果（真实数据 PCA 投影 + q(x) 直方图）。
数据来自 code2/figure/fig2_data.json（Edge-IIoTset，seed 13 候选池）。
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import style_common as S

S.setup()
INK, BLUE, ORANGE = S.INK, S.BLUE, S.ORANGE
GREY1, GREY3 = S.GREY1, S.GREY3

DATA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig2_data.json"),
                      encoding="utf-8"))
TAU = DATA["tau"]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7),
                         gridspec_kw={"width_ratios": [1, 1, 1.12]})

for ax, key, title in [
        (axes[0], "DDoS", "(a) DDoS class"),
        (axes[1], "malware", "(b) Malware class")]:
    c = DATA[key]
    xs = [p[0] for p in c["coords"]]
    ys = [p[1] for p in c["coords"]]
    kept = c["kept"]
    ax.scatter([x for x, k in zip(xs, kept) if k],
               [y for y, k in zip(ys, kept) if k],
               s=8, color=GREY1, alpha=0.55, lw=0, label="Kept candidates")
    ax.scatter([x for x, k in zip(xs, kept) if not k],
               [y for y, k in zip(ys, kept) if not k],
               s=11, facecolors="none", edgecolors=GREY3, alpha=0.7, lw=0.8,
               label="Filtered (q < tau)")
    ax.scatter(*c["medoid"], s=110, marker="*", color=BLUE, edgecolors=INK,
               lw=0.6, zorder=5, label="Medoid reference")
    ax.scatter(*c["random"], s=80, marker="D", color=ORANGE, edgecolors=INK,
               lw=0.6, zorder=5, label="Random reference")
    cx = sum(xs) / len(xs); cy = sum(ys) / len(ys)
    ax.plot([cx, c["random"][0]], [cy, c["random"][1]], ls=(0, (2, 2)),
            color=GREY3, lw=0.9, zorder=1)
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.axis("off")

ax = axes[2]
c = DATA["DDoS"]
qv = c["qvals"]
ax.hist([q for q, k in zip(qv, c["kept"]) if k], bins=12, range=(0, 1.05),
        color=GREY1, alpha=0.7, label="Kept")
ax.hist([q for q, k in zip(qv, c["kept"]) if not k], bins=12, range=(0, 1.05),
        color=GREY3, alpha=0.9, label="Filtered")
ax.axvline(TAU, color=BLUE, lw=1.2, ls=(0, (4, 2)))
ax.text(TAU + 0.02, ax.get_ylim()[1] * 0.92, "tau = 0.8", color=BLUE,
        fontsize=7.5, va="top")
ax.set_xlabel("Local label agreement q(x)", fontsize=7.5)
ax.set_ylabel("Candidate count", fontsize=7.5)
ax.set_title("(c) q(x) distribution (DDoS class)", fontsize=8.5, pad=4)
ax.set_xlim(0, 1.05)
ax.legend(fontsize=6.5, frameon=False, loc="upper center", handlelength=1.4)
S.despine(ax)
ax.tick_params(labelsize=6.5)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.8,
           frameon=False, bbox_to_anchor=(0.44, -0.04))

S.save(fig, "fig_shaping")
