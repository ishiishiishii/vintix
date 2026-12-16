#!/usr/bin/env python3
"""Build eval body_params.json with content ablations for #30 obs-concat model.

Physics scale is applied by the scaled env; this file only changes the vector
fed to the policy (normalized 8-d). Common code is not modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "dr_narrow_morph_obs_concat" / "scripts"))

from embodiment_schema import BODY_PARAM_NAMES, normalize_vector, raw_to_vector  # noqa: E402
from scaled_go1_body_params import MASS_KEYS, LENGTH_KEYS, body_scales, scale_raw  # noqa: E402

BASE = ROOT / "dr_narrow_morph_obs_concat" / "configs" / "body_params.json"
TASK = "go1_walking_ad"

ABLATIONS = ("true", "zero", "mismatch", "mass_only", "size_only")


def _entry_from_raw(payload: dict, raw: Dict[str, float], meta: dict) -> dict:
    entry = copy.deepcopy(payload["tasks"][TASK])
    vec = raw_to_vector(raw)
    entry["body_param_raw"] = raw
    entry["body_param_vector"] = vec
    entry["body_param_normalized"] = normalize_vector(vec, payload["body_stats"])
    entry["eval_scale"] = meta
    return entry


def build_payload(axis: str, scale: float, ablation: str, base_path: Path = BASE) -> dict:
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation: {ablation}")
    payload = json.loads(base_path.read_text(encoding="utf-8"))
    if TASK not in payload["tasks"]:
        raise KeyError(f"{TASK} missing in {base_path}")
    raw0 = payload["tasks"][TASK]["body_param_raw"]
    raw_true = scale_raw(raw0, axis, scale)
    raw_1 = scale_raw(raw0, axis, 1.0)

    if ablation == "true":
        raw = raw_true
    elif ablation == "mismatch":
        # Always tell the policy "nominal Go1" while physics may be scaled.
        raw = raw_1
    elif ablation == "mass_only":
        raw = dict(raw_1)
        for k in MASS_KEYS:
            raw[k] = raw_true[k]
    elif ablation == "size_only":
        raw = dict(raw_1)
        for k in LENGTH_KEYS:
            raw[k] = raw_true[k]
    elif ablation == "zero":
        # z-score zeros = training-set mean embodiment.
        raw = raw_1  # placeholder; overwrite normalized below
    else:
        raise AssertionError(ablation)

    size_s, mass_s = body_scales(axis, scale)
    meta = {
        "axis": axis,
        "scale": float(scale),
        "ablation": ablation,
        "size_scale": size_s,
        "mass_scale": mass_s,
    }
    entry = _entry_from_raw(payload, raw, meta)
    if ablation == "zero":
        entry["body_param_normalized"] = [0.0] * len(BODY_PARAM_NAMES)
        entry["notes_ablation"] = "normalized forced to zeros (train mean)"

    out = copy.deepcopy(payload)
    out["tasks"] = {TASK: entry}
    out["notes"] = (
        f"eval-only ablation={ablation} axis={axis} scale={scale}; "
        f"stats frozen from {base_path.name}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=["mass", "size", "size_density"])
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--ablation", required=True, choices=list(ABLATIONS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    payload = build_payload(args.axis, args.scale, args.ablation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    norm = payload["tasks"][TASK]["body_param_normalized"]
    print(
        f"wrote {args.out} ablation={args.ablation} axis={args.axis} "
        f"scale={args.scale} norm_l2={sum(x*x for x in norm)**0.5:.3f}"
    )


if __name__ == "__main__":
    main()
