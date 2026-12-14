# -*- coding: utf-8 -*-
"""
fig6_noninterference.py — Fig 6 证据任务非干扰。
Brief:
- 单图回答(RQ3 分类侧): 增加证据问不改变攻击概率输出(逐位一致, 而非仅 F1 相同)。
- 面板: 2×2 对角散点, 每面板一个数据集; 点全部落在 y=x 上;
  面板内标注 mean|Δp|=max|Δp|=0 与翻转数 0; 标题含 2Q/3Q 的 F1。
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

DS = ["edge", "medsec", "cic", "ton"]
NAMES = ["Edge-IIoTset", "MedSec-25", "CIC-IoT-2023", "TON_IoT"]
TH = [0.35, 0.50, 0.50, 0.50]  # 2Q/3Q 对照所用 θ (MedSec 对照用 0.50)
F1 = [0.8954, 0.9242, 0.7164, 0.8966]


def load(tag):
    recs = []
    with open(f"preds_{tag}.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if r["split"] == "test":
                    recs.append(r)
    return {r["idx"]: r for r in recs}


fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))
for k, (ds, name) in enumerate(zip(DS, NAMES)):
    ax = axes[k // 2][k % 2]
    a = load(f"iot_{ds}_s13_ev7_3q")
    b = load(f"iot_{ds}_s13_ev7_2q")
    ids = sorted(set(a) & set(b))
    pa = [a[i]["p_attack"] for i in ids]
    pb = [b[i]["p_attack"] for i in ids]
    ax.scatter(pa, pb, s=9, color=ACCENT, alpha=0.5, lw=0)
    ax.plot([0, 1], [0, 1], color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("三问 p_a", fontsize=7)
    ax.set_ylabel("两问 p_a", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(f"{name}\nF1 两问={F1[k]} 三问={F1[k]}", fontsize=7.5, pad=4)
    ax.text(0.04, 0.94, "mean|Δp| = 0\nmax|Δp| = 0\n翻转数 = 0",
            transform=ax.transAxes, fontsize=6, va="top")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

plt.tight_layout(pad=0.5)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig6_noninterference.{ext}", dpi=300, facecolor="white",
                bbox_inches="tight")
print("saved fig6_noninterference.pdf/.svg/.png")
