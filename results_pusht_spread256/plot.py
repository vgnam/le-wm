"""Render the matched Push-T evaluation and curvature histories from the local logs."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


root = Path(__file__).resolve().parent
scores = json.loads((root / "paired.json").read_text())["mlp"]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.5, "axes.titleweight": "bold", "axes.titlepad": 12,
                     "axes.titlesize": 16, "text.color": "#202933", "svg.fonttype": "none"})
styles = {"A": ("#444D55", "o"), "C": ("#218075", "D"), "E": ("#0F4D92", "s")}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.subplots_adjust(left=.09, right=.98, top=.80, bottom=.09, hspace=.59, wspace=.23)
fig.text(.055, .94, "Push-T   /   30 epoch   /   batch 256", weight="bold", fontsize=22)
legend = [Line2D([], [], ls="", marker=m, c=c, markersize=8, label=a)
          for a, (c, m) in styles.items()]
legend.append(Line2D([], [], ls="--", c="#9A4D8E", lw=2, label="NanoJEPA"))
fig.legend(handles=legend, frameon=False, ncol=4, bbox_to_anchor=(.99, .987), loc="upper right")
fig.text(.055, .885, "Hình a–c   Chênh lệch so với NanoJEPA và khoảng tin cậy 95% theo episode. "
         "Probe MLP, BF16.", color="#4D4D4D")


def contrast(ax, keys, labels, metric):
    xs = np.arange(len(keys))
    ax.axhline(0, color="#9A4D8E", ls="--", lw=1.8)
    for offset, (arm, (color, marker)) in zip((-.18, 0, .18), styles.items()):
        rows = [scores[k]["nano_" + arm][metric] for k in keys]
        mean = np.array([v["delta"] for v in rows])
        low, high = np.array([v["ci95_delta"] for v in rows]).T
        ax.errorbar(xs + offset, mean, yerr=[mean-low, high-mean], fmt=marker, color=color,
                    markersize=7, capsize=4, capthick=1.6, lw=1.7)
    ax.set_xticks(xs, labels)
    ax.set_xlim(-.5, len(keys)-.5)
    ax.margins(y=.12)


contrast(axes[0, 0], [f"rollout_{h}" for h in (1, 2, 5, 10, 20)], [5, 10, 25, 50, 100], "block_px")
contrast(axes[0, 1], ["random_amp", "cem10_amp", "cem30_amp"],
         ["Ngẫu nhiên", "CEM 10", "CEM 30"], "effect_mse")
sigmas = ["0.01", "0.03", "0.1", "0.3", "1"]
contrast(axes[1, 0], [f"perturb_{s}_amp" for s in sigmas], [s.replace(".", ",") for s in sigmas], "cosine")
for path, label, color, ls in [(root, "Batch 256", "#0F4D92", "-"),
                               (root.parent/"results_pusht_spread30", "Batch 1.024", "#767676", "--")]:
    initial = json.loads((path/"E/config.json").read_text())["geometry"]["initial"]
    rows = [json.loads(line) for line in (path/"E/metrics.jsonl").read_text().splitlines()]
    values = [max(map(abs, k)) for k in [initial] + [r["curvature"] for r in rows]]
    axes[1, 1].semilogy(range(31), values, label=label, color=color, ls=ls, lw=2.4)
axes[1, 1].legend(frameon=False, loc="lower left", fontsize=13)
axes[1, 1].set_xlim(0, 30)
for ax, title, label in zip(axes.flat,
        ["a   Sai số vị trí khối T (px) ↓", "b   MSE tác động hành động ↓",
         "c   Cosine đáp ứng toàn trạng thái ↑", "d   Độ cong lớn nhất theo trị tuyệt đối của E"],
        ["Số bước môi trường", "Nhóm hành động", "Độ lệch chuẩn nhiễu σ", "Epoch"]):
    ax.set_title(title, loc="left")
    ax.set_xlabel(label, labelpad=7)
    ax.tick_params(labelsize=13)
    ax.grid(axis="y", color="#E6E9ED", lw=.9)
    ax.set_axisbelow(True)
for suffix in ("png", "svg"):
    fig.savefig(root / f"comparison.{suffix}", dpi=300, facecolor="white", bbox_inches="tight")
