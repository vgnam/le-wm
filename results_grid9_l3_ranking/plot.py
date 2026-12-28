"""Plot the three endpoint controls on the same set of candidate plans."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
data = json.loads((root/"summary.json").read_text())["pooled"]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.4, "svg.fonttype": "none", "text.color": "#202933"})
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
fig.subplots_adjust(left=.16, right=.977, top=.72, bottom=.13, wspace=.18)
fig.text(.023, .905, "Grid9 L3 Push    /    Xếp hạng 400 phương án cho mỗi bài", fontsize=22, weight="bold")
methods = ["nano", "euclidean", "geodesic", "probe"]
for j, (key, label, upper) in enumerate([("spearman", "Spearman ↑", .85),
                                        ("recall20", "Recall@20 (%) ↑", 55),
                                        ("regret", "Regret (ô) ↓", 2)]):
    ax = axes[j]
    for i, (mode, name, color, mark) in enumerate([
            ("planner", "Rollout hành động liên tục", "#0F4D92", "o"),
            ("discrete", "Rollout bước đi rời rạc", "#9A4D8E", "s"),
            ("real", "Mã hóa ảnh cuối thật", "#218075", "^")]):
        x = np.array([data[mode][key]["mean"][m] for m in methods]) * (100 if j == 1 else 1)
        y = np.arange(4)+(i-1)*.205
        ax.scatter(x, y, label=name, marker=mark, color=color, s=80, zorder=4)
    for h in (.5, 1.5, 2.5):
        ax.axhline(h, color="#E6E9ED", lw=1)
    if j == 1:
        ax.axvline(5, color="#909497", ls="--", lw=1.3)
    ax.set_xlim(-.025*upper, upper)
    ax.set_ylim(3.48, -.48)
    ax.set_yticks(range(4), ["NanoJEPA", "E · Euclidean", "E · Geodesic", "E · Linear probe"] if not j else [])
    ax.grid(axis="x", color="#E6E9ED", lw=.9)
    ax.set_title(label, pad=12, weight="bold", fontsize=16)
    ax.tick_params(length=0, pad=7)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper left", frameon=False,
           bbox_to_anchor=(.012, .883), columnspacing=2, handletextpad=.3)
fig.text(.023, .015, "50 bài × 3 seed. Đường đứt nét là Recall@20 khi chọn ngẫu nhiên (5%). "
         "Ảnh cuối thật chỉ dùng để kiểm tra cách chấm điểm.", fontsize=13, color="#4D4D4D")
for ext in ("png", "svg"):
    fig.savefig(root/f"ranking.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
