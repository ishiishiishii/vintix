#!/usr/bin/env python3
"""Extract train/action_loss from offline W&B and plot epoch-aligned curve (#36)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parent
WANDB = EXP / "wandb" / "offline-run-20261212_152702-z56e1fd6" / "run-z56e1fd6.wandb"
OUT_JSON = EXP / "results" / "wandb_action_loss.json"
OUT_FIG = EXP / "figures" / "go1_multiexpert_15epochs_action_loss.png"
EPOCHS = 15
# Checkpoints of interest (0-indexed save index = epoch-1 for save_every=1).
MARK_EPOCHS = (5, 10, 15)


def extract() -> dict:
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    ds = datastore.DataStore()
    ds.open_for_scan(str(WANDB))
    steps: list[int] = []
    losses: list[float] = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        row: dict = {}
        for item in rec.history.item:
            key = item.key or "/".join(item.nested_key)
            if key not in ("_step", "train/action_loss"):
                continue
            try:
                row[key] = json.loads(item.value_json)
            except Exception:
                continue
        if "_step" in row and "train/action_loss" in row:
            steps.append(int(row["_step"]))
            losses.append(float(row["train/action_loss"]))
    steps_a = np.asarray(steps, dtype=np.int64)
    loss_a = np.asarray(losses, dtype=np.float64)
    order = np.argsort(steps_a)
    steps_a, loss_a = steps_a[order], loss_a[order]
    n = len(steps_a)
    # Map step → approximate epoch (uniform over 15 epochs).
    epoch_f = (steps_a.astype(np.float64) / max(int(steps_a[-1]), 1)) * EPOCHS
    # Per-epoch mean (bins [0,1), …, [14,15]).
    epoch_means = []
    for e in range(EPOCHS):
        mask = (epoch_f >= e) & (epoch_f < e + 1)
        if not np.any(mask):
            epoch_means.append(None)
        else:
            epoch_means.append(float(loss_a[mask].mean()))
    payload = {
        "n_points": int(n),
        "step_min": int(steps_a[0]),
        "step_max": int(steps_a[-1]),
        "loss_first": float(loss_a[0]),
        "loss_last": float(loss_a[-1]),
        "loss_min": float(loss_a.min()),
        "loss_at_approx_epoch": {
            str(e): epoch_means[e - 1] for e in MARK_EPOCHS if epoch_means[e - 1] is not None
        },
        "epoch_mean_loss": epoch_means,
        # Downsample for plotting / storage (≤2000 pts).
        "series_step": steps_a[:: max(1, n // 2000)].tolist(),
        "series_loss": loss_a[:: max(1, n // 2000)].tolist(),
        "series_epoch": epoch_f[:: max(1, n // 2000)].tolist(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def plot(payload: dict) -> None:
    epoch = np.asarray(payload["series_epoch"], dtype=np.float64)
    loss = np.asarray(payload["series_loss"], dtype=np.float64)
    # Smooth with rolling mean over ~0.5% of points for readability.
    w = max(5, len(loss) // 200)
    kernel = np.ones(w) / w
    smooth = np.convolve(loss, kernel, mode="same")

    ymax = float(np.nanpercentile(loss, 99.5))
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    ax.plot(epoch, loss, color="#9ECAE1", lw=0.6, alpha=0.55, label="step loss")
    ax.plot(epoch, smooth, color="#08519C", lw=2.2, label=f"rolling mean (w={w})")
    ax.set_ylim(0.0, max(ymax * 1.05, 1e-3))
    for e in MARK_EPOCHS:
        ax.axvline(e, color="#636363", ls="--", lw=1.0, alpha=0.7)
        # Keep labels inside axes (ep15 sits on the right edge).
        tx = e - 0.35 if e >= EPOCHS - 1 else e + 0.12
        ax.text(tx, ymax * 0.92, f"ep{e}", fontsize=12, color="#636363")

    ax.set_xlabel("Epoch (approx.)", fontsize=17)
    ax.set_ylabel("train/action_loss", fontsize=17)
    ax.tick_params(labelsize=14)
    ax.set_xlim(0, EPOCHS)
    ax.set_xticks([0, 5, 10, 15])
    ax.legend(fontsize=12, loc="upper right", frameon=False)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.15, top=0.96)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)
    print(f"wrote {OUT_FIG}")
    print(
        "epoch_mean_loss@5/10/15:",
        {k: payload["loss_at_approx_epoch"].get(k) for k in ("5", "10", "15")},
    )


def main() -> None:
    payload = extract()
    print(
        f"n={payload['n_points']} step {payload['step_min']}..{payload['step_max']} "
        f"loss {payload['loss_first']:.4f} → {payload['loss_last']:.6f} "
        f"min={payload['loss_min']:.6f}"
    )
    plot(payload)


if __name__ == "__main__":
    main()
