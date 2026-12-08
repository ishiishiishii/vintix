#!/usr/bin/env python3
"""Quantify multi-expert action conflict on similar observations (#31).

Late (near noise-free) AD segments:
  - multi-expert Go1 (#31): 10 seed experts
  - single-expert Go1 (#18 source): same expert, 10 parallel envs

Two views:
  1) Pairwise L2 of each traj's late mean action (style fingerprint)
  2) Within observation clusters: action disagreement across experts vs within
"""
from __future__ import annotations

import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import MiniBatchKMeans

EXP = Path(__file__).resolve().parent
ME_DIR = EXP / "data" / "go1_multiexpert_300"
SE_DIR = Path("/workspace/vintix_go2/data/go1_trajectories")
OUT_CSV = EXP / "results" / "analysis"
OUT_FIG = EXP / "figures"

N_LATE = 60_000
N_PER_ENV_CLUSTER = 4_000
N_CLUSTERS = 40
MIN_PER_EXPERT = 30
RNG = np.random.default_rng(0)


def load_late(h5_path: Path, n: int = N_LATE):
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f.keys(), key=lambda x: int(x.split("-")[0]))
        sel, tot = [], 0
        for k in reversed(keys):
            sel.append(k)
            tot += f[k]["action"].shape[0]
            if tot >= n:
                break
        sel = list(reversed(sel))
        act = np.concatenate([np.asarray(f[k]["action"], dtype=np.float32) for k in sel])[-n:]
        obs = np.concatenate(
            [np.asarray(f[k]["proprio_observation"], dtype=np.float32) for k in sel]
        )
        if len(obs) == len(act) + 1:
            obs = obs[-(n + 1) : -1]
        else:
            obs = obs[-n:]
        rew = np.concatenate([np.asarray(f[k]["reward"], dtype=np.float64) for k in sel])[-n:]
    return obs, act, rew


def load_all(data_dir: Path, n_envs: int = 10):
    obs, act, rew, means = [], [], [], []
    for i in range(n_envs):
        o, a, r = load_late(data_dir / f"trajectories_env_{i:04d}.h5")
        obs.append(o)
        act.append(a)
        rew.append(r)
        means.append(a.mean(0))
    return obs, act, rew, np.stack(means)


def pairwise_mean_l2(means: np.ndarray) -> np.ndarray:
    return np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)


def mse_stats(act_list, means: np.ndarray) -> dict:
    grand = means.mean(0)
    own, to_g = [], []
    for a, m in zip(act_list, means):
        idx = RNG.choice(len(a), size=min(5000, len(a)), replace=False)
        aa = a[idx].astype(np.float64)
        own.append(np.mean(np.sum((aa - m) ** 2, axis=1)))
        to_g.append(np.mean(np.sum((aa - grand) ** 2, axis=1)))
    return {
        "mse_to_own_mean": float(np.mean(own)),
        "mse_to_grand_mean": float(np.mean(to_g)),
        "ratio": float(np.mean(to_g) / max(np.mean(own), 1e-12)),
        "grand_rms": float(np.sqrt((grand**2).mean())),
        "expert_rms_mean": float(np.mean([np.sqrt((a.astype(np.float64) ** 2).mean()) for a in act_list])),
    }


def cluster_disagreement(obs_list, act_list) -> dict:
    """K-means on pooled obs; in each cluster compare cross-expert vs within-expert action spread."""
    n = len(obs_list)
    samples_o, samples_a, samples_e = [], [], []
    for e, (o, a) in enumerate(zip(obs_list, act_list)):
        idx = RNG.choice(len(o), size=min(N_PER_ENV_CLUSTER, len(o)), replace=False)
        samples_o.append(o[idx])
        samples_a.append(a[idx])
        samples_e.append(np.full(len(idx), e, dtype=np.int32))
    O = np.concatenate(samples_o)
    A = np.concatenate(samples_a)
    E = np.concatenate(samples_e)

    # standardize obs for clustering
    mu = O.mean(0)
    sd = O.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Oz = (O - mu) / sd

    km = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=0, batch_size=4096, n_init=3)
    lab = km.fit_predict(Oz)

    cross_l2 = []
    within_l2 = []
    usable = 0
    for c in range(N_CLUSTERS):
        mask = lab == c
        if mask.sum() < MIN_PER_EXPERT * 2:
            continue
        experts_present = []
        means_c = []
        for e in range(n):
            m = mask & (E == e)
            if m.sum() < MIN_PER_EXPERT:
                continue
            experts_present.append(e)
            means_c.append(A[m].mean(0))
            # within: mean L2 of samples to expert mean in cluster
            within_l2.append(np.linalg.norm(A[m] - A[m].mean(0), axis=1).mean())
        if len(means_c) < 2:
            continue
        usable += 1
        M = np.stack(means_c)
        # pairwise among expert means in this cluster
        d = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
        iu = np.triu_indices(len(M), 1)
        cross_l2.extend(d[iu].tolist())

    return {
        "n_clusters_used": usable,
        "cross_expert_mean_l2": float(np.mean(cross_l2)) if cross_l2 else float("nan"),
        "cross_expert_median_l2": float(np.median(cross_l2)) if cross_l2 else float("nan"),
        "within_expert_mean_l2": float(np.mean(within_l2)) if within_l2 else float("nan"),
        "cross_over_within": (
            float(np.mean(cross_l2) / max(np.mean(within_l2), 1e-12)) if cross_l2 and within_l2 else float("nan")
        ),
        "cross_samples": cross_l2,
        "within_samples": within_l2,
    }


def save_matrix_csv(path: Path, mat: np.ndarray, label: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([label] + [f"e{i}" for i in range(mat.shape[0])])
        for i in range(mat.shape[0]):
            w.writerow([f"e{i}"] + [f"{v:.6f}" for v in mat[i]])


def style_axes(ax):
    ax.tick_params(labelsize=14)


def plot_heatmap(mat: np.ndarray, path: Path, cbar_label: str, vmax: float):
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=160)
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=vmax, origin="upper")
    n = mat.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(i + 1) for i in range(n)], fontsize=14)
    ax.set_yticklabels([str(i + 1) for i in range(n)], fontsize=14)
    ax.set_xlabel("Expert / env index", fontsize=16)
    ax.set_ylabel("Expert / env index", fontsize=16)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    style_axes(ax)
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.12, top=0.96)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_main_comparison(stats: dict, path: Path):
    """Three panels: pairwise mean L2, distance to grand mean, cluster cross/within."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=160)
    labels = ["Multi-expert\n(#31)", "Single-expert\n(#18 source)"]
    colors = ["#D55E00", "#0072B2"]
    xs = [0, 1]

    def _bars(ax, vals, ylabel):
        ax.bar(xs, vals, color=colors, width=0.55)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=14)
        top = max(vals) if max(vals) > 0 else 1.0
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.03, f"{v:.3f}", ha="center", fontsize=12)
        style_axes(ax)

    _bars(
        axes[0],
        [stats["me"]["pair_mean"], stats["se"]["pair_mean"]],
        "Mean pairwise L2\n(late action means)",
    )
    _bars(
        axes[1],
        [stats["me"]["dist_to_grand"], stats["se"]["dist_to_grand"]],
        "Mean ||expert mean − grand mean||",
    )
    ax = axes[2]
    vals = [stats["me"]["cluster_ratio"], stats["se"]["cluster_ratio"]]
    ax.bar(xs, vals, color=colors, width=0.55)
    ax.axhline(1.0, color="0.4", ls="--", lw=1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("In-cluster cross-expert L2 /\nwithin-expert L2", fontsize=14)
    top = max(vals)
    for i, v in enumerate(vals):
        ax.text(i, v + top * 0.03, f"{v:.2f}", ha="center", fontsize=12)
    style_axes(ax)

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.18, top=0.92, wspace=0.45)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_cluster_box(cl_me: dict, cl_se: dict, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
    data = [cl_me["cross_samples"], cl_se["cross_samples"]]
    bp = ax.boxplot(
        data,
        positions=[0, 1],
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", lw=1.5),
    )
    for patch, c in zip(bp["boxes"], ["#D55E00", "#0072B2"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.scatter(
        [0, 1],
        [cl_me["within_expert_mean_l2"], cl_se["within_expert_mean_l2"]],
        marker="D",
        s=55,
        color="black",
        zorder=5,
        label="Within-expert mean L2",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Multi-expert\n(#31)", "Single-expert\n(#18 source)"], fontsize=13)
    ax.set_ylabel("Cross-expert L2 of action means\n(same obs cluster)", fontsize=14)
    ax.legend(fontsize=12, loc="upper right", frameon=False)
    style_axes(ax)
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.94)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    print("Loading #31...")
    obs_me, act_me, rew_me, means_me = load_all(ME_DIR)
    print("Loading #18 source...")
    obs_se, act_se, rew_se, means_se = load_all(SE_DIR)

    d_me = pairwise_mean_l2(means_me)
    d_se = pairwise_mean_l2(means_se)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    save_matrix_csv(OUT_CSV / "pairwise_mean_action_l2_multiexpert.csv", d_me, "expert")
    save_matrix_csv(OUT_CSV / "pairwise_mean_action_l2_singleexpert.csv", d_se, "env")

    mse_me = mse_stats(act_me, means_me)
    mse_se = mse_stats(act_se, means_se)
    print("Clustering #31...")
    cl_me = cluster_disagreement(obs_me, act_me)
    print("Clustering #18...")
    cl_se = cluster_disagreement(obs_se, act_se)

    iu = np.triu_indices(10, 1)
    dist_grand_me = float(np.linalg.norm(means_me - means_me.mean(0), axis=1).mean())
    dist_grand_se = float(np.linalg.norm(means_se - means_se.mean(0), axis=1).mean())
    summary = [
        {
            "dataset": "multiexpert_#31",
            "pairwise_mean_action_l2_mean": float(d_me[iu].mean()),
            "pairwise_mean_action_l2_max": float(d_me[iu].max()),
            "mean_l2_expert_mean_to_grand_mean": dist_grand_me,
            "mse_to_own_mean": mse_me["mse_to_own_mean"],
            "mse_to_grand_mean": mse_me["mse_to_grand_mean"],
            "mse_ratio_grand_over_own": mse_me["ratio"],
            "grand_mean_action_rms": mse_me["grand_rms"],
            "per_expert_action_rms_mean": mse_me["expert_rms_mean"],
            "cluster_n_used": cl_me["n_clusters_used"],
            "cluster_cross_expert_mean_l2": cl_me["cross_expert_mean_l2"],
            "cluster_within_expert_mean_l2": cl_me["within_expert_mean_l2"],
            "cluster_cross_over_within": cl_me["cross_over_within"],
            "late_step_reward_mean": float(np.mean([r.mean() for r in rew_me])),
        },
        {
            "dataset": "singleexpert_#18_source",
            "pairwise_mean_action_l2_mean": float(d_se[iu].mean()),
            "pairwise_mean_action_l2_max": float(d_se[iu].max()),
            "mean_l2_expert_mean_to_grand_mean": dist_grand_se,
            "mse_to_own_mean": mse_se["mse_to_own_mean"],
            "mse_to_grand_mean": mse_se["mse_to_grand_mean"],
            "mse_ratio_grand_over_own": mse_se["ratio"],
            "grand_mean_action_rms": mse_se["grand_rms"],
            "per_expert_action_rms_mean": mse_se["expert_rms_mean"],
            "cluster_n_used": cl_se["n_clusters_used"],
            "cluster_cross_expert_mean_l2": cl_se["cross_expert_mean_l2"],
            "cluster_within_expert_mean_l2": cl_se["within_expert_mean_l2"],
            "cluster_cross_over_within": cl_se["cross_over_within"],
            "late_step_reward_mean": float(np.mean([r.mean() for r in rew_se])),
        },
    ]
    with (OUT_CSV / "expert_action_conflict_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    vmax = max(float(d_me.max()), float(d_se.max()), 0.05)
    plot_heatmap(
        d_me,
        OUT_FIG / "go1_multiexpert_pairwise_mean_action_l2_heatmap.png",
        "L2 of late action means",
        vmax,
    )
    plot_heatmap(
        d_se,
        OUT_FIG / "go1_singleexpert_pairwise_mean_action_l2_heatmap.png",
        "L2 of late action means",
        vmax,
    )
    plot_main_comparison(
        {
            "me": {
                "pair_mean": float(d_me[iu].mean()),
                "dist_to_grand": dist_grand_me,
                "cluster_ratio": cl_me["cross_over_within"],
            },
            "se": {
                "pair_mean": float(d_se[iu].mean()),
                "dist_to_grand": dist_grand_se,
                "cluster_ratio": cl_se["cross_over_within"],
            },
        },
        OUT_FIG / "go1_expert_action_conflict_summary_bars.png",
    )
    plot_cluster_box(cl_me, cl_se, OUT_FIG / "go1_expert_action_conflict_cluster_cross_l2.png")

    print("=== summary ===")
    for row in summary:
        print(row)
    print("wrote", OUT_CSV, OUT_FIG)


if __name__ == "__main__":
    main()
