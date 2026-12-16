#!/usr/bin/env python3
"""Demo clips for #36/#37: 15-ep multi-expert Vintix at key mass scales.

One Genesis init per process — each clip is a fresh subprocess.
Clips: 1.0 / 1.1 (slightly fail) / 1.2 (cliff) / 0.5 (light).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
WORKSPACE = EXP.parents[1]
BODY = WORKSPACE / "vintix_go2" / "go1_body_scale_zeroshot"
MODEL = (
    EXP
    / "models"
    / "go1_multiexpert_300_15epochs"
    / "go1_multiexpert_300_15epochs"
    / "0014_epoch"
)
OUT = EXP / "figures" / "demo_videos"
PY = sys.executable

CLIPS = [
    (1.0, "nominal", "質量 1.0×（基準・歩ける）"),
    (1.1, "upper_edge", "質量 1.1×（少し歩けない）"),
    (1.2, "upper_fail", "質量 1.2×（崖・歩けない）"),
    (0.5, "lower_ok", "質量 0.5×（軽い側）"),
]


def record_one(scale: float, role: str, label: str) -> Path:
    """Run body-scale recorder for one clip with our model/outdir patched via env."""
    # Inline one-shot driver in a child so Genesis init is fresh.
    code = f"""
import sys
from pathlib import Path
BODY = Path({str(BODY)!r})
sys.path.insert(0, str(BODY))
sys.path.insert(0, {str(WORKSPACE / 'vintix_go2' / 'scripts')!r})
sys.path.insert(0, {str(WORKSPACE / 'vintix_go2')!r})
sys.path.insert(0, {str(WORKSPACE / 'Genesis' / 'examples' / 'locomotion')!r})
import record_demo_videos as rdv
rdv.GO1_WITHOUT_CKPT = Path({str(MODEL)!r})
rdv.OUT_DIR = Path({str(OUT)!r})
rdv.OUT_DIR.mkdir(parents=True, exist_ok=True)
path = rdv.record_vintix(
    axis='mass', scale={scale!r}, role={role!r}, label={label!r},
    steps=240, seed=0, force=True, perturb=True, warmup_resets=0,
)
print('RESULT', path)
"""
    print(f"=== record mass x{scale:g} ({role}) ===", flush=True)
    subprocess.run([PY, "-u", "-c", code], check=True, cwd=str(WORKSPACE / "vintix_go2"))
    # Expected gif path
    from importlib.util import spec_from_file_location

    sys.path.insert(0, str(BODY))
    from body_scale import scale_tag

    return OUT / f"go1_vintix_mass_{scale_tag(scale)}_{role}.gif"


def main() -> None:
    if not (MODEL / "model.pth").exists():
        raise SystemExit(f"missing model {MODEL}")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for scale, role, label in CLIPS:
        path = record_one(scale, role, label)
        summary.append({"scale": scale, "role": role, "label": label, "path": str(path)})
    out_json = OUT / "mass_demo_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
