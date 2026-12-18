#!/usr/bin/env python3
"""Build per-eval body_params for scaled Go1 with mass_only length mask (#40).

1. Scale Go1 raw dims for the eval axis (same as #30).
2. Replace the 6 length channels with train-set ``body_stats.mean``
   (mass channels keep the scaled true values).
3. Recompute vector + z-score with frozen train stats.

Uses ``configs/body_params_mass_only.json`` so train and eval share the same
mask rule. Common code is not modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(EXP / "scripts"))

from embodiment_schema import normalize_vector, raw_to_vector  # noqa: E402
from build_mass_only_body_params import LENGTH_KEYS, MASS_KEYS, mask_raw_mass_only  # noqa: E402

BASE = EXP / "configs" / "body_params_mass_only.json"
TASK = "go1_walking_ad"


def body_scales(axis: str, scale: float) -> Tuple[float, float]:
    if axis == "mass":
        return 1.0, float(scale)
    if axis == "size":
        return float(scale), 1.0
    if axis == "size_density":
        s = float(scale)
        return s, s**3
    raise ValueError(f"unknown axis: {axis}")


def scale_raw(raw: Dict[str, float], axis: str, scale: float) -> Dict[str, float]:
    """Scale from unmasked Go1 baseline (mass/length both true before mask)."""
    size_s, mass_s = body_scales(axis, scale)
    out = dict(raw)
    for k in MASS_KEYS:
        out[k] = float(raw[k]) * mass_s
    for k in LENGTH_KEYS:
        out[k] = float(raw[k]) * size_s
    return out


def _go1_unmasked_raw(payload: dict) -> Dict[str, float]:
    """Recover true Go1 raw: mass from entry, length from snapshot if present."""
    entry = payload["tasks"][TASK]
    raw = dict(entry["body_param_raw"])
    snap = (entry.get("mass_only_mask") or {}).get("source_task_raw_snapshot") or {}
    for k in LENGTH_KEYS:
        if k in snap:
            raw[k] = float(snap[k])
    return raw


def build_payload(axis: str, scale: float, base_path: Path = BASE) -> dict:
    payload = json.loads(base_path.read_text(encoding="utf-8"))
    if TASK not in payload["tasks"]:
        raise KeyError(f"{TASK} missing in {base_path}")
    mean_names = list(payload["body_stats"].get("names") or payload["body_param_names"])
    mean_raw = {n: float(v) for n, v in zip(mean_names, payload["body_stats"]["mean"])}

    raw0 = _go1_unmasked_raw(payload)
    raw_scaled = scale_raw(raw0, axis, scale)
    raw = mask_raw_mass_only(raw_scaled, mean_raw)
    vec = raw_to_vector(raw)

    entry = copy.deepcopy(payload["tasks"][TASK])
    entry["body_param_raw"] = raw
    entry["body_param_vector"] = vec
    entry["body_param_normalized"] = normalize_vector(vec, payload["body_stats"])
    entry["eval_scale"] = {
        "axis": axis,
        "scale": float(scale),
        **dict(zip(("size_scale", "mass_scale"), body_scales(axis, scale))),
        "length_mask": "body_stats.mean",
    }
    out = copy.deepcopy(payload)
    out["tasks"] = {TASK: entry}
    out["notes"] = (
        f"eval-only mass_only masked Go1 axis={axis} scale={scale}; "
        f"stats frozen from {base_path.name}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=["mass", "size", "size_density"])
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    payload = build_payload(args.axis, args.scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} axis={args.axis} scale={args.scale} (mass_only mask)")


if __name__ == "__main__":
    main()
