#!/usr/bin/env python3
"""Size 1.1x five-ablation bar figure: completion + return (figure-style.md)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parents[1]
SUMMARY = EXP / "results" / "ablation_summary.csv"
OUT = EXP / "figures" / "go1_size1p1_ablation_completion_return_mean_std.png"

ABL_ORDER = ["true", "zero", "mismatch", "mass_only", "size_only"]
COLORS = {
    "true": "#c44e52",
    "zero": "#4c72b0",
    "mismatch": "#55a868",
    "mass_only": "#8172b3",
    "size_only": "#ccb974",
}


def main() -> None:
    rows = list(csv.DictReader(SUMMARY.open(encoding="utf-8")))
    sub = {
        r["ablation"]: r
        for r in rows
        if r["axis"] == "size" and abs(float(r["scale"]) - 1.1) < 1e-9
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.4), sharex=True)
    x = np.arange(len(ABL_ORDER))
    for ax, metric, ylab, ylim in [
        (axes[0], "completion", "Success rate [%]\n(no fall in 1000 steps)", (-5, 105)),
        (axes[1], "return", "Mean episode return", None),
    ]:
        means, stds, cols = [], [], []
        for a in ABL_ORDER:
            r = sub[a]
            if metric == "completion":
                means.append(float(r["completion_mean"]))
                stds.append(float(r["completion_std"]))
            else:
                means.append(float(r["return_mean"]))
                stds.append(float(r["return_std"]))
            cols.append(COLORS[a])
        means_a = np.array(means)
        stds_a = np.array(stds)
        ax.bar(
            x,
            means_a,
            yerr=stds_a,
            color=cols,
            width=0.72,
            capsize=4,
            error_kw=dict(lw=1.4),
        )
        ax.tick_params(labelsize=14)
        ax.set_ylabel(ylab, fontsize=16)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, float((means_a + stds_a).max()) * 1.15)
        ax.grid(True, axis="y", alpha=0.35)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ABL_ORDER, fontsize=13)
    axes[1].set_xlabel("Morphology vector ablation at size 1.1x", fontsize=16)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.12, hspace=0.14)
    fig.savefig(OUT, dpi=160)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
