#!/usr/bin/env python3
"""Build a per-eval body_params.json for scaled Go1 (#29).

Copies train stats from configs/body_params.json and rewrites ``go1_walking_ad``
raw/vector so mass/length dims match the eval axis scale (same convention as
``robot_body_scale_zeroshot.robots.body_scales``).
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

from embodiment_schema import BODY_PARAM_NAMES, normalize_vector, raw_to_vector  # noqa: E402

BASE = EXP / "configs" / "body_params.json"
TASK = "go1_walking_ad"
MASS_KEYS = ("total_mass_kg", "base_mass_kg")
LENGTH_KEYS = (
    "base_length_m",
    "base_width_m",
    "base_height_m",
    "thigh_length_m",
    "calf_length_m",
    "leg_length_m",
)


def body_scales(axis: str, scale: float) -> Tuple[float, float]:
    """(size_scale, mass_scale) matching robot_body_scale_zeroshot."""
    if axis == "mass":
        return 1.0, float(scale)
    if axis == "size":
        return float(scale), 1.0
    if axis == "size_density":
        s = float(scale)
        return s, s**3
    raise ValueError(f"unknown axis: {axis}")


def scale_raw(raw: Dict[str, float], axis: str, scale: float) -> Dict[str, float]:
    size_s, mass_s = body_scales(axis, scale)
    out = dict(raw)
    for k in MASS_KEYS:
        out[k] = float(raw[k]) * mass_s
    for k in LENGTH_KEYS:
        out[k] = float(raw[k]) * size_s
    return out


def build_payload(axis: str, scale: float, base_path: Path = BASE) -> dict:
    payload = json.loads(base_path.read_text(encoding="utf-8"))
    if TASK not in payload["tasks"]:
        raise KeyError(f"{TASK} missing in {base_path}")
    entry = copy.deepcopy(payload["tasks"][TASK])
    raw0 = entry["body_param_raw"]
    raw = scale_raw(raw0, axis, scale)
    vec = raw_to_vector(raw)
    entry["body_param_raw"] = raw
    entry["body_param_vector"] = vec
    entry["body_param_normalized"] = normalize_vector(vec, payload["body_stats"])
    entry["eval_scale"] = {"axis": axis, "scale": float(scale), **dict(zip(("size_scale", "mass_scale"), body_scales(axis, scale)))}
    payload = copy.deepcopy(payload)
    payload["tasks"] = {TASK: entry}  # eval only needs Go1 holdout
    payload["notes"] = (
        f"eval-only scaled Go1 for axis={axis} scale={scale}; "
        f"stats frozen from {base_path.name}"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=["mass", "size", "size_density"])
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    payload = build_payload(args.axis, args.scale)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} axis={args.axis} scale={args.scale}")


if __name__ == "__main__":
    main()
