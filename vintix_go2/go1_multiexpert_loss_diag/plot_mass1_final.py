#!/usr/bin/env python3
"""Mass=1.0 completion / return vs epoch — #37 final (through plateau at ep35)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/workspace/vintix_go2/go1_multiexpert_loss_diag")
SUMMARY = EXP / "results" / "extra_epochs_mass1_summary.json"
BASE = EXP / "results" / "mass1_epochs_summary.json"
OUT = EXP / "figures" / "go1_multiexpert_mass1_completion_return_vs_epoch_final_mean_std.png"


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    rows = sorted(data["rows"], key=lambda r: r["n_epochs"])
    xs = np.array([r["n_epochs"] for r in rows], dtype=float)
    comp = np.array([r["completion_mean"] * 100 for r in rows])
    comp_s = np.array([r["completion_std"] * 100 for r in rows])
    ret = np.array([r["return_mean"] for r in rows])
    ret_s = np.array([r["return_std"] for r in rows])

    base = json.loads(BASE.read_text())["baselines"]
    b31 = base["original_#31_5epoch_mass1"]
    b18 = base["#18_go1_only_mass1"]

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 11,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.4), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.97, hspace=0.18)
    c = "#f58518"
    axes[0].plot(xs, comp, "-o", color=c, lw=2.2, ms=7, label="10-expert Vintix (10 Seeds)")
    axes[0].fill_between(xs, comp - comp_s, comp + comp_s, color=c, alpha=0.22)
    axes[0].axhline(b31["completion"] * 100, color="0.45", ls="--", lw=1.3, label="#31 orig 5 ep")
    axes[0].axhline(b18["completion"] * 100, color="#4c78a8", ls=":", lw=1.5, label="#18 Go1-only")
    axes[0].axvline(15, color="0.3", ls="-.", lw=1.0, alpha=0.7)
    axes[0].set_ylabel("Success rate [%]\n(no fall in 1000 steps)")
    axes[0].set_ylim(-5, 105)

    axes[1].plot(xs, ret, "-o", color=c, lw=2.2, ms=7, label="10-expert Vintix (10 Seeds)")
    axes[1].fill_between(xs, ret - ret_s, ret + ret_s, color=c, alpha=0.22)
    axes[1].axhline(b31["return"], color="0.45", ls="--", lw=1.3, label="#31 orig 5 ep")
    axes[1].axhline(b18["return"], color="#4c78a8", ls=":", lw=1.5, label="#18 Go1-only")
    axes[1].axvline(15, color="0.3", ls="-.", lw=1.0, alpha=0.7)
    axes[1].set_ylabel("Mean episode return")
    axes[1].set_xlabel("Training epochs")
    xmax = float(xs.max())
    xticks = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    axes[1].set_xticks([t for t in xticks if t <= xmax + 0.1])
    axes[1].set_xlim(3.5, xmax + 1.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
