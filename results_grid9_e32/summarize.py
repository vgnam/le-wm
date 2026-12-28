"""Summarize the three matched training seeds and plot the six Grid9 levels."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
LABELS = ["L0 Empty", "L1 Maze", "L2 Distractor", "L3 Push", "L4 Stochastic", "L5 Wind"]
MODELS = ("E", "mixed", "nano")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def summarize():
    refs = read("references.json")
    levels = {}
    for i, label in enumerate(LABELS):
        outcomes, curvature, logs = [], [], []
        for seed in range(1, 4):
            name = f"l{i}_s{seed}"
            cfg = read(f"{name}/config.json")
            args = cfg["args"]
            assert (args["level"], args["seed"], args["epochs"], args["batch_size"]) == (f"l{i}", seed, 30, 256)
            assert cfg["parameters"] == 1302792 and cfg["steps_per_epoch"] == 207
            assert cfg["objective"] == dict(name="spread", spectral_weight=.025, ridge=.001, spread_weight=1.)
            assert not (cfg["geometry"]["flat"] or cfg["geometry"]["balanced"])
            hist = [json.loads(s) for s in (ROOT / name / "metrics.jsonl").read_text().splitlines()]
            assert [r["epoch"] for r in hist] == list(range(1, 31))
            final = hist[-1]
            curvature.append(final["curvature"])
            plan = read(f"{name}/planning.json")
            records = [plan, refs["mixed"][name], refs["nano"][name]]
            for record, latent in zip(records, [32, 32, 64]):
                c = record["config"]
                m = c["model"]
                assert m["latent"] == latent and m["seed"] == seed and m["level"] == f"l{i}"
                assert c["train"]["data_source"] == cfg["data_source"]
                assert all(c[k] == v for k, v in plan["config"].items() if k not in ("model", "train"))
                assert len(record["episode_successes"]) == 50
                assert abs(np.mean(record["episode_successes"]) - record["metrics"]["success_rate"]) < 1e-6
            outcomes.append([record["episode_successes"] for record in records])
            logs.append({key: final[key] for key in ("val_effective_rank", "val_mse_over_copy",
                                                     "val_total_deformation", "val_spread")})
        success = np.asarray(outcomes, dtype=int)
        k = np.asarray(curvature)
        assert success.shape == (3, 3, 50) and k.shape == (3, 8) and np.isfinite(k).all()
        levels[label] = {
            "rates_pct": {model: (success[:, j].sum(1)*2).tolist() for j, model in enumerate(MODELS)},
            "mean_pct": {model: success[:, j].mean()*100 for j, model in enumerate(MODELS)},
            "paired_E_only_vs_other_only": {
                model: [int(((success[:, 0]-success[:, j]) == d).sum()) for d in (1, -1)]
                for j, model in enumerate(MODELS) if j},
            "curvature": curvature, "max_abs_k": abs(k).max(1).tolist(),
            "positive_blocks": (k > 0).sum(1).tolist(), "diagnostics": logs,
        }
    overall = {model: float(np.mean([x["mean_pct"][model] for x in levels.values()])) for model in MODELS}
    (ROOT/"summary.json").write_text(json.dumps(dict(levels=levels, overall_pct=overall), indent=2,
                                               allow_nan=False), encoding="utf-8")
    return levels


def plot(levels):
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
                         "font.size": 14, "svg.fonttype": "none", "text.color": "#202933"})
    fig, (ax, geo) = plt.subplots(1, 2, figsize=(15.4, 6), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.11, right=.94, top=.77, bottom=.16, wspace=.24)
    fig.text(.035, .92, "Grid9   /   E D32   /   1,30 triệu tham số", fontsize=21, weight="bold")
    fig.text(.035, .85, "30 epoch, batch 256, 3 seed huấn luyện. Mỗi level dùng cùng 50 bài planning cho cả ba mô hình.",
             color="#4D4D4D")
    y = np.arange(6)
    for j, (model, name, col, mark) in enumerate(zip(MODELS, ["E D32", "Mixed D32 cũ", "NanoJEPA D64"],
                                                    ["#0F4D92", "#B64342", "#218075"], ["o", "s", "^"])):
        x = np.array([v["rates_pct"][model] for v in levels.values()])
        pos = y + (j-1)*.23
        ax.hlines(pos, x.min(1), x.max(1), lw=2.5, color=col)
        ax.scatter(x.mean(1), pos, s=66, c=col, marker=mark, label=name, zorder=4)
    ax.set_yticks(y, LABELS)
    ax.set_ylim(5.5, -.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ thành công (%)")
    ax.grid(axis="x", color="#E6E9ED")
    ax.set_title("a   Trung bình và khoảng min–max qua 3 seed", loc="left", weight="bold", fontsize=15, pad=12)
    fig.legend(loc="upper right", bbox_to_anchor=(.96, .993), ncol=3, frameon=False, handletextpad=.2,
               columnspacing=1.2)
    values = np.asarray([v["curvature"] for v in levels.values()]).mean(1)
    limit = abs(values).max()
    im = geo.imshow(values, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
    geo.set_yticks(y, [s.split()[0] for s in LABELS])
    geo.set_xticks(range(8), range(1, 9))
    geo.set_xlabel("Block")
    geo.set_title("b   Độ cong trung bình của E ở epoch 30", loc="left", weight="bold", fontsize=15, pad=12)
    fig.colorbar(im, ax=geo, fraction=.045, pad=.035)
    for ext in ("png", "svg"):
        fig.savefig(ROOT / f"grid9.{ext}", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize())
