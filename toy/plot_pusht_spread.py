"""Plot the archived Push-T paired contrasts and the learned block curvatures."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


STYLES = {
    "A": ("#4D4D4D", "o", "SIGReg phẳng"),
    "C": ("#218075", "D", "LogDet phẳng"),
    "E": ("#0F4D92", "s", "Spread tự do"),
    "F": ("#9A4D8E", "^", "Spread cân bằng"),
}


def contrasts(ax, scores, keys, labels, metric):
    xs = np.arange(len(keys))
    ax.axhline(0, color=STYLES["C"][0], lw=1.8, ls="--")
    for shift, arm in zip((-0.2, 0, 0.2), "AEF"):
        color, marker, _ = STYLES[arm]
        rows = [scores[k]["C_" + arm][metric] for k in keys]
        delta = np.array([r["delta"] for r in rows])
        lo, hi = np.array([r["ci95_delta"] for r in rows]).T
        ax.errorbar(xs + shift, delta, yerr=[delta - lo, hi - delta], fmt=marker,
                    color=color, markersize=7, capsize=3, capthick=1.5, lw=1.6)
    ax.set_xticks(xs, labels)
    ax.set_xlim(-0.5, len(xs) - 0.5)
    ax.margins(y=0.12)


def plot(folder, dest):
    scores = json.loads((folder / "physical.json").read_text())["mlp"]
    history = {a: [json.loads(r) for r in (folder / a / "metrics.jsonl").read_text().splitlines()]
               for a in STYLES}
    epochs = [r["epoch"] for r in history["A"]]
    init = {a: json.loads((folder / a / "config.json").read_text())["geometry"]["initial"]
            for a in "EF"}
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1.6, "font.size": 15, "axes.titleweight": "bold",
                         "axes.titlepad": 13, "axes.titlesize": 17, "text.color": "#202933",
                         "axes.labelcolor": "#202933", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.795, bottom=0.085, wspace=0.28, hspace=0.58)
    fig.text(0.065, 0.945, f"Push-T    /    {len(epochs)} epoch    /    batch 1.024",
             weight="bold", fontsize=23)
    handles = [Line2D([], [], color=c, marker=m, lw=2, ls="--" if a == "C" else "-",
                      label=f"{a}   {name}") for a, (c, m, name) in STYLES.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.99),
               ncol=4, frameon=False, fontsize=14, columnspacing=1.3, handlelength=1.8)
    fig.text(0.065, 0.894, "Hàng trên     Chênh lệch so với C (đường đứt nét) và khoảng tin cậy 95% "
             "từ bootstrap ghép cặp theo episode. Probe MLP, BF16.", color="#4D4D4D")
    horizons = [1, 2, 5, 10, 20]
    contrasts(axes[0, 0], scores, [f"rollout_{h}" for h in horizons],
              [h * 5 for h in horizons], "block_px")
    contrasts(axes[0, 1], scores, ["random_amp", "cem10_amp", "cem30_amp"],
              ["Ngẫu nhiên", "CEM 10", "CEM 30"], "block_cosine")
    scales = ["0.01", "0.03", "0.1", "0.3", "1"]
    contrasts(axes[0, 2], scores, [f"perturb_{s}_amp" for s in scales],
              [s.replace(".", ",") for s in scales], "cosine")
    for a, (color, marker, _) in STYLES.items():
        vals = [r["val_mse_over_copy"] for r in history[a]]
        axes[1, 0].plot(epochs, vals, c=color, marker=marker, markevery=max(1, len(epochs)//6),
                        markersize=5, lw=2, ls="--" if a == "C" else "-")
    scale = 0
    for ax, a in zip(axes[1, 1:], "EF"):
        curv = np.array([init[a]] + [r["curvature"] for r in history[a]])
        scale = max(scale, abs(curv).max())
        ax.axhline(0, color="#999999", lw=1, ls="--")
        for block, values in enumerate(curv.T):
            ax.plot([0, *epochs], values, color=STYLES[a][0], alpha=1-0.16*(block % 4),
                    lw=2, ls="-" if block < 4 else "--")
    for ax in axes[1, 1:]:
        ax.set_ylim(-1.08*scale, 1.08*scale)
    for ax in axes[1]:
        ax.set_xlim(0, len(epochs))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    titles = ["a   Sai số vị trí khối T (px) ↓", "b   Cosine tác động lên khối T ↑",
              "c   Cosine đáp ứng toàn trạng thái ↑", "d   MSE dự đoán / MSE sao chép ↓",
              "e   Độ cong 8 block của E", "f   Độ cong 8 block của F"]
    labels = ["Số bước môi trường", "Nhóm hành động", "Độ lệch chuẩn nhiễu σ",
              "Epoch", "Epoch", "Epoch"]
    for ax, title, label in zip(axes.flat, titles, labels):
        ax.set_title(title, loc="left")
        ax.set_xlabel(label, labelpad=7)
        ax.tick_params(labelsize=13)
        ax.grid(axis="y", color="#E6E9ED", lw=0.9)
        ax.set_axisbelow(True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".svg", ".png"):
        fig.savefig(dest.with_suffix(suffix), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.dest)
