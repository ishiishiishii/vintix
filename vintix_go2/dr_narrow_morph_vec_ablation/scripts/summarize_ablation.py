#!/usr/bin/env python3
"""Aggregate #39 ablation metrics: completion_rate + mean_reward_per_episode."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

EXP = Path(__file__).resolve().parents[1]
RESULTS = EXP / "results" / "go1" / "vintix"
METRICS = "go1_10envs_10episodes_metrics.json"


def load_rows() -> List[dict]:
    rows: List[dict] = []
    for mp in sorted(RESULTS.rglob(METRICS)):
        parts = mp.relative_to(RESULTS).parts  # abl/axis/tag_seedN/...
        if len(parts) < 3:
            continue
        abl, axis, tag = parts[0], parts[1], parts[2]
        if "_seed" not in tag:
            continue
        scale_s, seed_s = tag.rsplit("_seed", 1)
        mj = json.loads(mp.read_text(encoding="utf-8"))
        rows.append(
            {
                "ablation": abl,
                "axis": axis,
                "scale_tag": scale_s,
                "seed": int(seed_s),
                "completion_pct": float(mj["completion_rate"]) * 100.0,
                "return": float(mj["mean_reward_per_episode"]),
                "path": str(mp),
            }
        )
    return rows


def scale_from_tag(tag: str) -> float:
    # s1p000 -> 1.0, s1p150 -> 1.15, s0p900 -> 0.9
    body = tag[1:]
    if "p" not in body:
        return float(body)
    whole, frac = body.split("p", 1)
    return float(f"{whole}.{frac}")


def summarize(rows: List[dict]) -> List[dict]:
    groups: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["ablation"], r["axis"], r["scale_tag"])].append(r)
    out: List[dict] = []
    for (abl, axis, stag), items in sorted(
        groups.items(), key=lambda kv: (kv[0][1], scale_from_tag(kv[0][2]), kv[0][0])
    ):
        comps = [x["completion_pct"] for x in items]
        rets = [x["return"] for x in items]
        out.append(
            {
                "ablation": abl,
                "axis": axis,
                "scale": scale_from_tag(stag),
                "n": len(items),
                "completion_mean": statistics.mean(comps),
                "completion_std": statistics.stdev(comps) if len(comps) > 1 else 0.0,
                "return_mean": statistics.mean(rets),
                "return_std": statistics.stdev(rets) if len(rets) > 1 else 0.0,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=EXP / "results")
    args = ap.parse_args()
    rows = load_rows()
    summary = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "ablation_points.csv"
    sum_path = args.out_dir / "ablation_summary.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "ablation",
                "axis",
                "scale_tag",
                "seed",
                "completion_pct",
                "return",
                "path",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "ablation",
                "axis",
                "scale",
                "n",
                "completion_mean",
                "completion_std",
                "return_mean",
                "return_std",
            ],
        )
        w.writeheader()
        w.writerows(summary)
    print(f"points={len(rows)} groups={len(summary)}")
    print(f"wrote {raw_path}")
    print(f"wrote {sum_path}")
    for s in summary:
        print(
            f"{s['ablation']:10s} {s['axis']:4s} {s['scale']:.2f} "
            f"n={s['n']} comp={s['completion_mean']:.1f}±{s['completion_std']:.1f} "
            f"ret={s['return_mean']:.2f}±{s['return_std']:.2f}"
        )


if __name__ == "__main__":
    main()
