#!/usr/bin/env python3
"""B2: PCA + t-SNE embeddings of expert trajectories, colored by robot.

Views: action-only / observation-only / observation+action.
Does not modify training code. CPU only. UMAP not required (sklearn t-SNE).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "vintix_go2" / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"

ROBOT_H5 = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
}
ROBOT_ORDER = ["go1", "go2", "a1", "minicheetah"]
ROBOT_COLORS = {
    "go1": "#1f77b4",
    "go2": "#ff7f0e",
    "a1": "#2ca02c",
    "minicheetah": "#d62728",
}
ROBOT_LABELS = {
    "go1": "Go1",
    "go2": "Go2",
    "a1": "A1",
    "minicheetah": "MiniCheetah",
}

N_LAST_CHUNKS = 2
MAX_STEPS = 80_000
N_PER_ROBOT = 2500
RNG = np.random.default_rng(0)
ACTION_SCALE = 0.25
# Matches train.py obs_scales.
OBS_SCALE_DOF_VEL = 0.05


def _chunk_sort_key(name: str) -> int:
    return int(name.split("-")[0])


def _load_late(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_sort_key)
        use = keys[-N_LAST_CHUNKS:]
        obs_parts: List[np.ndarray] = []
        act_parts: List[np.ndarray] = []
        for k in use:
            obs = np.asarray(f[k]["proprio_observation"], dtype=np.float64)
            act = np.asarray(f[k]["action"], dtype=np.float64)
            if obs.shape[0] == act.shape[0] + 1:
                obs = obs[1:]
            n = min(obs.shape[0], act.shape[0])
            obs_parts.append(obs[:n])
            act_parts.append(act[:n])
        obs = np.concatenate(obs_parts, axis=0)
        act = np.concatenate(act_parts, axis=0)
        if obs.shape[0] > MAX_STEPS:
            obs = obs[-MAX_STEPS:]
            act = act[-MAX_STEPS:]
        meta = {
            "path": str(path),
            "chunks": use,
            "n_steps": int(act.shape[0]),
            "obs_dim": int(obs.shape[-1]),
            "action_dim": int(act.shape[-1]),
        }
    return obs, act, meta


def _features(obs: np.ndarray, act: np.ndarray) -> Dict[str, np.ndarray]:
    """Build feature matrices in comparable units.

    observation: proprio as stored (33-d; last-action absent in H5).
    action_offset_rad: action * 0.25 [rad].
    obs_action: concat of observation + action_offset_rad.
    """
    action_offset = act * ACTION_SCALE
    return {
        "action": action_offset,
        "observation": obs,
        "obs_action": np.concatenate([obs, action_offset], axis=1),
    }


def _subsample(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.shape[0] <= n:
        return arr
    idx = RNG.choice(arr.shape[0], size=n, replace=False)
    return arr[idx]


def _centroid_pairwise_l2(xy: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    cents = {}
    for i, r in enumerate(ROBOT_ORDER):
        mask = labels == i
        cents[r] = xy[mask].mean(axis=0)
    out: Dict[str, float] = {}
    for i, a in enumerate(ROBOT_ORDER):
        for b in ROBOT_ORDER[i + 1 :]:
            out[f"{a}-{b}"] = float(np.linalg.norm(cents[a] - cents[b]))
    return out


def _plot_scatter(
    xy: np.ndarray,
    labels: np.ndarray,
    *,
    out_path: Path,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for i, robot in enumerate(ROBOT_ORDER):
        mask = labels == i
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=8,
            alpha=0.45,
            c=ROBOT_COLORS[robot],
            label=ROBOT_LABELS[robot],
            linewidths=0,
            rasterized=True,
        )
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.tick_params(labelsize=14)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        fontsize=12,
        frameon=False,
        markerscale=2.5,
        columnspacing=1.2,
        handletextpad=0.3,
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    feats_by_robot: Dict[str, Dict[str, np.ndarray]] = {}
    metas: Dict[str, Any] = {}
    for robot, path in ROBOT_H5.items():
        obs, act, meta = _load_late(path)
        feats = _features(obs, act)
        feats_by_robot[robot] = {k: _subsample(v, N_PER_ROBOT) for k, v in feats.items()}
        metas[robot] = meta
        metas[robot]["n_used"] = int(feats_by_robot[robot]["action"].shape[0])

    views = ["action", "observation", "obs_action"]
    view_dims = {
        "action": 12,
        "observation": int(feats_by_robot["go1"]["observation"].shape[1]),
        "obs_action": int(feats_by_robot["go1"]["obs_action"].shape[1]),
    }

    results: Dict[str, Any] = {
        "n_per_robot": N_PER_ROBOT,
        "robots": ROBOT_ORDER,
        "metas": metas,
        "action_unit": "offset_rad = action * 0.25",
        "observation_note": "H5 proprio_observation (typically 33-d; no last action)",
        "methods": {
            "pca": "StandardScaler + PCA(n_components=2)",
            "tsne": "StandardScaler + PCA(50) + TSNE(perplexity=40, max_iter=1000, random_state=0)",
        },
        "views": {},
    }

    for view in views:
        Xs = [feats_by_robot[r][view] for r in ROBOT_ORDER]
        X = np.concatenate(Xs, axis=0)
        labels = np.concatenate(
            [np.full(feats_by_robot[r][view].shape[0], i, dtype=np.int32) for i, r in enumerate(ROBOT_ORDER)]
        )
        assert X.shape[1] == view_dims[view], (view, X.shape, view_dims[view])

        scaler = StandardScaler()
        Xscld = scaler.fit_transform(X)

        pca = PCA(n_components=2, random_state=0)
        xy_pca = pca.fit_transform(Xscld)
        var = pca.explained_variance_ratio_

        # t-SNE on PCA-50 for speed/stability (or full if dim < 50).
        n_pca_pre = min(50, Xscld.shape[1])
        if Xscld.shape[1] > 2:
            X_pre = PCA(n_components=n_pca_pre, random_state=0).fit_transform(Xscld)
        else:
            X_pre = Xscld
        tsne = TSNE(
            n_components=2,
            perplexity=40,
            max_iter=1000,
            learning_rate="auto",
            init="pca",
            random_state=0,
        )
        xy_tsne = tsne.fit_transform(X_pre)

        sil_pca = float(silhouette_score(xy_pca, labels))
        sil_tsne = float(silhouette_score(xy_tsne, labels))
        cent_pca = _centroid_pairwise_l2(xy_pca, labels)
        cent_tsne = _centroid_pairwise_l2(xy_tsne, labels)

        pca_path = FIG / f"embedding_pca_{view}.png"
        tsne_path = FIG / f"embedding_tsne_{view}.png"
        _plot_scatter(
            xy_pca,
            labels,
            out_path=pca_path,
            xlabel=f"PC1 ({100 * var[0]:.1f}% var)",
            ylabel=f"PC2 ({100 * var[1]:.1f}% var)",
        )
        _plot_scatter(
            xy_tsne,
            labels,
            out_path=tsne_path,
            xlabel="t-SNE 1",
            ylabel="t-SNE 2",
        )

        results["views"][view] = {
            "dim": int(X.shape[1]),
            "n_total": int(X.shape[0]),
            "pca_explained_variance_ratio": [float(var[0]), float(var[1])],
            "pca_silhouette": sil_pca,
            "tsne_silhouette": sil_tsne,
            "pca_centroid_l2": cent_pca,
            "tsne_centroid_l2": cent_tsne,
            "figures": [str(pca_path.relative_to(ROOT)), str(tsne_path.relative_to(ROOT))],
        }
        print(
            f"[{view}] dim={X.shape[1]} n={X.shape[0]} "
            f"PCA sil={sil_pca:.3f} t-SNE sil={sil_tsne:.3f} "
            f"PC var={var[0]:.3f}/{var[1]:.3f}"
        )

    out_json = RES / "b2_embeddings.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
