# -*- coding: utf-8 -*-
"""
fig1_system_overview.py — ProofSOM 系统总览示意图（矢量，matplotlib 手绘）。
Brief:
- 单图回答: ProofSOM 如何在同一类型化接口内组织参考条件塑形、三问判决与证据核验。
- 主路径自左向右、自上而下; 训练侧在上, 推理在中, 核验在下。
- 颜色: 白底; 现有部件(候选池/SOM/判决记录)淡灰蓝描边; 本文新增机制
  (共识清洗、medoid 凝练、确定性锚定器)统一为一个强调色; 红色仅用于 FAIL 路径。
- 虚线仅一种含义: 核验失败路径。
- 文本: 单一深色墨; 术语与正文一致(参考集合/问题与答案契约/证据项引用/原因码)。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = "#111111"
PALE = "#EDF1F7"
ACCENT = "#1F5FA8"
RED = "#B3261E"

# CJK 字体选择（Windows 常见中文字体，按可用性选取）
_CJK = None
for _name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]:
    for _f in font_manager.fontManager.ttflist:
        if _f.name == _name:
            _CJK = _f.name
            break
    if _CJK:
        break
_FONT = [_CJK, "DejaVu Sans"] if _CJK else ["DejaVu Sans"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": _FONT,
    "text.color": INK,
    "axes.edgecolor": INK,
})

fig, ax = plt.subplots(figsize=(7.4, 5.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 68)
ax.axis("off")


def box(x, y, w, h, title, sub=None, fc=PALE, ec=INK, tc=INK, lw=1.1,
        title_size=8.5, sub_size=6.5, accent_title=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, color=tc,
                fontweight="bold" if accent_title else "normal", zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                fontsize=sub_size, color=tc, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, color=tc,
                fontweight="bold" if accent_title else "normal", zorder=3)


def container(x, y, w, h, title, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.6,rounding_size=1.6",
                                fc="none", ec=INK, lw=0.9, ls=(0, (4, 3)),
                                zorder=1))
    ax.text(x + 1.5, y + h - 3.0, title, ha="left", va="center",
            fontsize=fs, color=INK, zorder=3)


def arrow(x1, y1, x2, y2, ls="-", lw=1.6, color=INK, zorder=4):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=11, ls=ls, lw=lw, color=color,
                        zorder=zorder)
    ax.add_patch(a)


# ---- Tier 1: 参考条件塑形（训练侧） ----
container(0.5, 46, 99, 21, "参考条件塑形（训练侧，算法 1）")
box(2.5, 51.5, 14, 9, "候选池", "P_c（每类上限 1000）")
box(21, 51.5, 17, 9, "邻域共识清洗", "q(x)≥τ_c，稀有类保底", fc=ACCENT, ec=ACCENT,
    tc="white", accent_title=True)
box(42.5, 51.5, 16, 9, "medoid 凝练", "式（4），每类 K 条", fc=ACCENT, ec=ACCENT,
    tc="white", accent_title=True)
box(63, 51.5, 16, 9, "参考集合 R", "∪_c R_c，|R_c|=K")
arrow(16.8, 56, 20.6, 56)
arrow(38.4, 56, 42.1, 56)
arrow(58.9, 56, 62.6, 56)

# ---- Tier 2: 类型化判决（推理时） ----
box(2.5, 26, 16, 10, "原始记录 r", "确定性序列化 z=σ(r)")
box(24, 24.5, 34, 13, "SOM 骨干（4B Instant）",
    "问题与答案契约 Q：\n攻击 noul / 类别 choice / 证据 choice", sub_size=6.0)
box(62.5, 26.5, 20, 9, "判决记录 J", "(p_a, ŷ, c*, p_c, e*, p_e)")
arrow(71, 50.9, 71, 36.2)          # R -> SOM（自上而下）
ax.text(72.6, 44.2, "R", ha="left", va="center", fontsize=7, color=INK, zorder=3)
arrow(18.9, 31, 23.6, 31)          # z -> SOM
ax.text(20.6, 32.8, "z", ha="center", va="center", fontsize=7, color=INK, zorder=3)
arrow(58.4, 30.5, 62.1, 30.5)      # SOM -> J
ax.text(60.0, 32.3, "J", ha="center", va="center", fontsize=7, color=INK, zorder=3)

# ---- Tier 3: 证据生成与核验分离（部署方边界内） ----
container(0.5, 2, 99, 18, "证据生成与核验分离（本地，部署方边界内）")
box(26, 7.5, 34, 8, "确定性锚定器",
    "标识存在？取值一致？位置唯一？（式 6）", fc=ACCENT, ec=ACCENT,
    tc="white", accent_title=True)
box(66, 9.5, 17, 6, "PASS", "引用进入复核流程")
box(66, 3.5, 17, 5, "FAIL(code)", "拒答并返回原因码", ec=RED, tc=RED, fc="white")
arrow(72.5, 26.0, 50.0, 16.0)      # J -> 锚定器（e*）
ax.text(67.8, 19.6, "e*", ha="left", va="center", fontsize=7, color=INK, zorder=3)
arrow(60.4, 12.2, 65.6, 12.6)      # PASS
arrow(60.4, 10.0, 65.6, 6.4, ls=(0, (3, 2)), color=RED)  # FAIL

plt.tight_layout(pad=0.3)
for ext in ["pdf", "svg", "png"]:
    fig.savefig(f"fig1_system_overview.{ext}", dpi=300,
                facecolor="white", bbox_inches="tight")
print("saved fig1_system_overview.pdf/.svg/.png")
