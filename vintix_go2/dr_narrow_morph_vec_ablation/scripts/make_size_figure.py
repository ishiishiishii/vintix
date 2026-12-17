#!/usr/bin/env python3
"""Size-axis ablation figure: completion + return (figure-style.md)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parents[1]
SUMMARY = EXP / "results" / "ablation_summary.csv"
OUT = EXP / "figures" / "go1_size_ablation_completion_return_mean_std.png"

COLORS = {"true": "#c44e52", "zero": "#4c72b0", "mismatch": "#55a868"}
LABELS = {
    "true": "true (physical)",
    "zero": "zero (train mean)",
    "mismatch": "mismatch (tell 1.0x)",
}


def main() -> None:
    rows = list(csv.DictReader(SUMMARY.open(encoding="utf-8")))
    size = [
        r
        for r in rows
        if r["axis"] == "size" and r["ablation"] in COLORS
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    for ax, metric, ylab in [
        (axes[0], "completion", "Success rate [%]\n(no fall in 1000 steps)"),
        (axes[1], "return", "Mean episode return"),
    ]:
        for abl in ("true", "zero", "mismatch"):
            sub = sorted(
                [r for r in size if r["ablation"] == abl],
                key=lambda r: float(r["scale"]),
            )
            x = np.array([float(r["scale"]) for r in sub])
            if metric == "completion":
                y = np.array([float(r["completion_mean"]) for r in sub])
                s = np.array([float(r["completion_std"]) for r in sub])
            else:
                y = np.array([float(r["return_mean"]) for r in sub])
                s = np.array([float(r["return_std"]) for r in sub])
            ax.plot(x, y, "-o", color=COLORS[abl], label=LABELS[abl], lw=2.2, ms=7)
            ax.fill_between(x, y - s, y + s, color=COLORS[abl], alpha=0.22, lw=0)
        ax.tick_params(labelsize=14)
        ax.set_ylabel(ylab, fontsize=16)
        ax.set_xlim(0.97, 1.13)
        ax.set_xticks([1.0, 1.1])
        ax.grid(True, alpha=0.35)
    axes[0].set_ylim(-5, 105)
    axes[1].set_xlabel("Size scale (x)", fontsize=16)
    axes[1].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        fontsize=12,
        frameon=False,
    )
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.16, hspace=0.12)
    fig.savefig(OUT, dpi=160)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
