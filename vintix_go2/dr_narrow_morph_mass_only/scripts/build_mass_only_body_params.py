#!/usr/bin/env python3
"""Build train/eval body_params.json with size dims fixed to train-set mean (#40).

Copies #30 obs-concat body_params, then for every task replaces the 6 length
channels with ``body_stats.mean`` raw values. Mass channels stay task-true.
Recomputes vector + z-score. Common code is not modified.

Usage (from repo root or this dir):
  python scripts/build_mass_only_body_params.py
  python scripts/build_mass_only_body_params.py --src ... --dst ...
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "scripts"))

from embodiment_schema import BODY_PARAM_NAMES, normalize_vector, raw_to_vector  # noqa: E402

DEFAULT_SRC = ROOT / "dr_narrow_morph_obs_concat" / "configs" / "body_params.json"
DEFAULT_DST = EXP / "configs" / "body_params_mass_only.json"

MASS_KEYS = ("total_mass_kg", "base_mass_kg")
LENGTH_KEYS = (
    "base_length_m",
    "base_width_m",
    "base_height_m",
    "thigh_length_m",
    "calf_length_m",
    "leg_length_m",
)


def _mean_raw(payload: dict) -> Dict[str, float]:
    stats = payload["body_stats"]
    names: List[str] = list(stats.get("names") or payload["body_param_names"])
    mean: List[float] = list(stats["mean"])
    if len(names) != len(mean):
        raise ValueError(f"body_stats mean/names length mismatch: {len(mean)} vs {len(names)}")
    return {n: float(v) for n, v in zip(names, mean)}


def mask_raw_mass_only(raw: Dict[str, float], mean_raw: Dict[str, float]) -> Dict[str, float]:
    out = dict(raw)
    for k in LENGTH_KEYS:
        if k not in mean_raw:
            raise KeyError(f"mean missing length key {k}")
        out[k] = float(mean_raw[k])
    for k in MASS_KEYS:
        if k not in out:
            raise KeyError(f"task raw missing mass key {k}")
    return out


def build(src: Path, dst: Path) -> dict:
    payload = json.loads(src.read_text(encoding="utf-8"))
    mean_raw = _mean_raw(payload)
    out = copy.deepcopy(payload)
    n_tasks = 0
    for task_name, entry in out["tasks"].items():
        raw0 = entry["body_param_raw"]
        raw = mask_raw_mass_only(raw0, mean_raw)
        vec = raw_to_vector(raw)
        entry["body_param_raw"] = raw
        entry["body_param_vector"] = vec
        entry["body_param_normalized"] = normalize_vector(vec, out["body_stats"])
        entry["mass_only_mask"] = {
            "length_keys_fixed_to": "body_stats.mean",
            "mass_keys_kept": list(MASS_KEYS),
            "source_task_raw_snapshot": {k: float(raw0[k]) for k in BODY_PARAM_NAMES},
        }
        n_tasks += 1

    out["notes"] = (
        (out.get("notes") or "")
        + " | #40 mass_only: length 6 dims replaced by train body_stats.mean; mass 2 kept true."
    ).strip(" |")
    out["mass_only"] = {
        "issue": 40,
        "source": str(src),
        "n_tasks_masked": n_tasks,
        "mean_raw_length": {k: mean_raw[k] for k in LENGTH_KEYS},
        "mean_raw_mass": {k: mean_raw[k] for k in MASS_KEYS},
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = ap.parse_args()
    out = build(args.src, args.dst)
    mo = out["mass_only"]
    print(f"wrote {args.dst} tasks={mo['n_tasks_masked']}")
    print("length mean:", mo["mean_raw_length"])


if __name__ == "__main__":
    main()
