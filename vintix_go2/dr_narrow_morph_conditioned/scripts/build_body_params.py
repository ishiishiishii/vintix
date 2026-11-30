#!/usr/bin/env python3
"""Build configs/body_params.json for #29 morph-conditioned AD (CPU only).

Uses the same 65 narrow-success task IDs as #21, reading each robot's history
``body.json`` (URDF SI 8-D). Adds Go1 (``go1_walking_ad``) as eval holdout.
Normalization: z-score over the 65 train robots.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "scripts"))

from embodiment_schema import (  # noqa: E402
    BODY_PARAM_NAMES,
    SCHEMA_VERSION,
    compute_body_stats,
    extract_raw_body_params,
    normalize_vector,
    raw_to_vector,
)

GEN = ROOT / "dr_robots_ppo_history" / "dr_narrow_genloco" / "generated"
DATASET_YAML = ROOT / "dr_narrow_vintix_bodyscale" / "configs" / "dr_narrow_success_dataset.yaml"
OUT = EXP / "configs" / "body_params.json"


def _load_body_json(task: str) -> dict:
    for sub in ("ppo_history", "ppo_history_seed1", "ppo_history_seed4", "ppo_history_seed5"):
        path = GEN / task / sub / "body.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"body.json not found for {task}")


def main() -> None:
    tasks_cfg = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8"))
    task_names = list(tasks_cfg.keys())
    if len(task_names) != 65:
        raise RuntimeError(f"expected 65 success tasks, got {len(task_names)}")

    train_entries = {}
    train_vecs = []
    for tn in task_names:
        bj = _load_body_json(tn)
        vec = list(bj["body_param_vector"])
        if bj.get("body_param_names") != BODY_PARAM_NAMES:
            raise ValueError(f"{tn}: body_param_names mismatch")
        train_vecs.append(vec)
        train_entries[tn] = {
            "robot": tn,
            "task_name": tn,
            "urdf_path": bj.get("urdf_path"),
            "schema_version": SCHEMA_VERSION,
            "body_param_names": BODY_PARAM_NAMES,
            "body_param_raw": bj.get("body_param_raw")
            or dict(zip(BODY_PARAM_NAMES, vec)),
            "body_param_vector": vec,
            "source_body_json": str(GEN / tn / "ppo_history" / "body.json"),
        }

    stats = compute_body_stats(train_vecs)

    go1_raw = extract_raw_body_params("go1")
    go1_vec = raw_to_vector(go1_raw)
    go1_task = "go1_walking_ad"

    out = {
        "schema_version": SCHEMA_VERSION,
        "body_param_names": BODY_PARAM_NAMES,
        "body_dim": len(BODY_PARAM_NAMES),
        "normalization": "global",
        "body_stats": stats,
        "stats_source": "dr_narrow_success_65",
        "n_train_tasks": len(task_names),
        "notes": (
            "Wave-1 morph vector for #29: URDF SI 8-D from history body.json. "
            "z-score over the same 65 success robots as #21. Go1 holdout for eval."
        ),
        "tasks": {},
    }
    for tn, entry in train_entries.items():
        out["tasks"][tn] = {
            **entry,
            "body_param_normalized": normalize_vector(entry["body_param_vector"], stats),
            "role": "train",
        }
    out["tasks"][go1_task] = {
        "robot": "go1",
        "task_name": go1_task,
        "urdf_path": str(ROOT.parent / "Genesis/genesis/assets/urdf/go1/urdf/go1.urdf"),
        "schema_version": SCHEMA_VERSION,
        "body_param_names": BODY_PARAM_NAMES,
        "body_param_raw": go1_raw,
        "body_param_vector": go1_vec,
        "body_param_normalized": normalize_vector(go1_vec, stats),
        "role": "eval_holdout",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT} (dim={out['body_dim']}, train={len(task_names)}, "
        f"holdout=1, norm={out['normalization']})"
    )


if __name__ == "__main__":
    main()
