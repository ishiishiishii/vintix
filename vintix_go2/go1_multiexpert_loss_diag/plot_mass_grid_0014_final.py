#!/usr/bin/env python3
"""Plot #36 mass-grid final (0014_epoch): completion + return vs mass scale."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parent
SUMMARY = EXP / "results" / "mass_grid_0014_summary.json"
OUT = EXP / "figures" / "go1_multiexpert_mass_grid_0014_completion_return_mean_std.png"


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    rows = sorted(data["rows"], key=lambda r: r["scale"])
    xs = np.array([r["scale"] for r in rows], dtype=float)
    comp = np.array([r["completion_mean"] * 100 for r in rows])
    comp_s = np.array([r["completion_std"] * 100 for r in rows])
    ret = np.array([r["return_mean"] for r in rows])
    ret_s = np.array([r["return_std"] for r in rows])

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 12,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.97, hspace=0.18)

    c = "#f58518"
    cliffs = data.get("cliffs") or {}
    for ax, y, ys, ylabel, ylim in (
        (axes[0], comp, comp_s, "Success rate [%]\n(no fall in 1000 steps)", (0, 105)),
        (axes[1], ret, ret_s, "Mean episode return", None),
    ):
        ax.plot(xs, y, "-o", color=c, lw=2.2, ms=6, label="15-epoch (#36, 10 Seeds)")
        ax.fill_between(xs, y - ys, y + ys, color=c, alpha=0.22)
        ax.axvline(1.0, color="0.55", ls=":", lw=1.2)
        if cliffs.get("hi") is not None:
            ax.axvline(
                cliffs["hi"],
                color="#e45756",
                ls="--",
                lw=1.3,
                label=f"high cliff {cliffs['hi']:g}×",
            )
        if cliffs.get("lo") is not None:
            ax.axvline(
                cliffs["lo"],
                color="#4c78a8",
                ls="--",
                lw=1.3,
                label=f"low cliff {cliffs['lo']:g}×",
            )
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)

    axes[1].set_xlabel("Mass scale (×)")
    label_set = {0.25, 0.4, 0.5, 0.7, 0.9, 1.0, 1.1, 1.15, 1.2}
    ticks = sorted(set(list(xs) + [1.0]))
    label_ticks = [t for t in ticks if any(abs(t - L) < 1e-9 for L in label_set)]
    axes[1].set_xticks(label_ticks)
    axes[1].set_xticklabels([f"{t:g}" for t in label_ticks])

    handles, labels = axes[0].get_legend_handles_labels()
    seen = set()
    h2, l2 = [], []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen.add(l)
        h2.append(h)
        l2.append(l)
    fig.legend(h2, l2, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
