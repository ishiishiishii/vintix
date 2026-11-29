#!/usr/bin/env python3
"""A1: Extract robot specs (URDF physics + env control) into tables/.

Does not modify training code. Reuses vintix_go2/scripts/embodiment_schema.parse_urdf_physics.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]  # understanding_analysis/
REPO = ROOT.parents[1]  # workspace/
SCRIPTS = REPO / "vintix_go2" / "scripts"
GENESIS = REPO / "Genesis"
TRAIN_PY = GENESIS / "examples" / "locomotion" / "train.py"
OUT_CSV = ROOT / "tables" / "robot_specs.csv"
OUT_JSON = ROOT / "results" / "a1_robot_specs.json"
OUT_MD = ROOT / "tables" / "robot_specs.md"
DR_NARROW = (
    REPO
    / "vintix_go2"
    / "dr_robots_ppo_history"
    / "dr_narrow_genloco"
    / "generated"
)

sys.path.insert(0, str(SCRIPTS))
from embodiment_schema import URDF_PATHS, parse_urdf_physics  # noqa: E402

ROBOTS = ("go1", "go2", "a1", "minicheetah")
CFG_FN = {
    "go1": "get_go1_cfgs",
    "go2": "get_go2_cfgs",
    "a1": "get_unitreea1_cfgs",
    "minicheetah": "get_minicheetah_cfgs",
}


def _load_train_module():
    spec = importlib.util.spec_from_file_location("locomotion_train", TRAIN_PY)
    mod = importlib.util.module_from_spec(spec)
    # Avoid executing side effects: only exec after stubbing heavy deps if needed.
    # train.py imports torch/genesis at top — use AST-free exec in-place; container has them.
    assert spec.loader is not None
    # train.py may pull genesis; if import fails, fall back to regex parse of env_cfg only.
    try:
        sys.path.insert(0, str(GENESIS / "examples" / "locomotion"))
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Failed to import train.py for cfgs: {exc}") from exc


def _joint_limit_stats(urdf_path: Path) -> Dict[str, Any]:
    root = ET.parse(urdf_path).getroot()
    lowers: List[float] = []
    uppers: List[float] = []
    efforts: List[float] = []
    velocities: List[float] = []
    named: List[Dict[str, Any]] = []
    for joint in root.findall("joint"):
        jtype = joint.get("type", "")
        if jtype not in ("revolute", "continuous", "prismatic"):
            continue
        name = joint.get("name", "")
        # skip rotor / auxiliary
        low_name = name.lower()
        if "rotor" in low_name or "imu" in low_name:
            continue
        limit = joint.find("limit")
        if limit is None:
            named.append(
                {
                    "name": name,
                    "type": jtype,
                    "lower_rad": None,
                    "upper_rad": None,
                    "effort_nm": None,
                    "velocity_rad_s": None,
                }
            )
            continue
        lo = limit.get("lower")
        up = limit.get("upper")
        ef = limit.get("effort")
        vel = limit.get("velocity")
        row = {
            "name": name,
            "type": jtype,
            "lower_rad": float(lo) if lo is not None else None,
            "upper_rad": float(up) if up is not None else None,
            "effort_nm": float(ef) if ef is not None else None,
            "velocity_rad_s": float(vel) if vel is not None else None,
        }
        named.append(row)
        if row["lower_rad"] is not None:
            lowers.append(row["lower_rad"])
        if row["upper_rad"] is not None:
            uppers.append(row["upper_rad"])
        if row["effort_nm"] is not None:
            efforts.append(row["effort_nm"])
        if row["velocity_rad_s"] is not None:
            velocities.append(row["velocity_rad_s"])

    def _summ(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"min": None, "max": None, "mean": None, "std": None, "n": 0}
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": statistics.fmean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }

    return {
        "joints": named,
        "lower_rad": _summ(lowers),
        "upper_rad": _summ(uppers),
        "effort_nm": _summ(efforts),
        "velocity_rad_s": _summ(velocities),
    }


def _fmt_default_pose(env_cfg: Dict[str, Any]) -> str:
    names = env_cfg["joint_names"]
    angles = env_cfg["default_joint_angles"]
    vals = [float(angles[n]) for n in names]
    # compact: hip/thigh/calf pattern if 12 DoF
    return "[" + ", ".join(f"{v:.3f}" for v in vals) + "]"


def _robot_row(robot: str, mod) -> Dict[str, Any]:
    urdf = URDF_PATHS[robot]
    physics = parse_urdf_physics(urdf)
    limits = _joint_limit_stats(urdf)
    fn = getattr(mod, CFG_FN[robot])
    env_cfg, obs_cfg, reward_cfg, command_cfg = fn()
    default_vals = [
        float(env_cfg["default_joint_angles"][n]) for n in env_cfg["joint_names"]
    ]
    row = {
        "robot": robot,
        "urdf_path": str(urdf.relative_to(REPO)),
        "cfg_source": f"Genesis/examples/locomotion/train.py::{CFG_FN[robot]}",
        "total_mass_kg": physics["total_mass_kg"],
        "base_mass_kg": physics["base_mass_kg"],
        "base_length_m": physics["base_length_m"],
        "base_width_m": physics["base_width_m"],
        "base_height_m": physics["base_height_m"],
        "thigh_length_m": physics["thigh_length_m"],
        "calf_length_m": physics["calf_length_m"],
        "leg_length_m": physics["leg_length_m"],
        "joint_lower_min_rad": limits["lower_rad"]["min"],
        "joint_lower_max_rad": limits["lower_rad"]["max"],
        "joint_upper_min_rad": limits["upper_rad"]["min"],
        "joint_upper_max_rad": limits["upper_rad"]["max"],
        "torque_effort_min_nm": limits["effort_nm"]["min"],
        "torque_effort_max_nm": limits["effort_nm"]["max"],
        "torque_effort_mean_nm": limits["effort_nm"]["mean"],
        "joint_vel_limit_min_rad_s": limits["velocity_rad_s"]["min"],
        "joint_vel_limit_max_rad_s": limits["velocity_rad_s"]["max"],
        "kp": float(env_cfg["kp"]),
        "kd": float(env_cfg["kd"]),
        "action_scale_rad": float(env_cfg["action_scale"]),
        "clip_actions": float(env_cfg["clip_actions"]),
        "num_actions": int(env_cfg["num_actions"]),
        "num_obs": int(obs_cfg["num_obs"]),
        "base_init_z_m": float(env_cfg["base_init_pos"][2]),
        "base_height_target_m": float(reward_cfg.get("base_height_target", float("nan"))),
        "default_joint_angles_rad": _fmt_default_pose(env_cfg),
        "default_joint_mean_rad": statistics.fmean(default_vals),
        "default_joint_std_rad": statistics.pstdev(default_vals) if len(default_vals) > 1 else 0.0,
        "cmd_lin_vel_x": str(command_cfg.get("lin_vel_x_range")),
        "notes": "",
    }
    return row, {"physics": physics, "limits": limits, "env_cfg_keys": sorted(env_cfg.keys())}


def _dr_narrow_summary(n: int = 100) -> Dict[str, Any]:
    masses: List[float] = []
    thighs: List[float] = []
    calves: List[float] = []
    legs: List[float] = []
    alphas: List[float] = []
    for i in range(1, n + 1):
        man = DR_NARROW / f"dr_narrow_seed{i:03d}" / "manifest.json"
        if not man.is_file():
            continue
        data = json.loads(man.read_text())
        body = data.get("body_summary") or data.get("body") or data.get("embodiment") or {}
        morph = data.get("generation_params", {}).get("morphology", {})
        seed_dir = DR_NARROW / f"dr_narrow_seed{i:03d}"
        cands = list(seed_dir.glob("urdf/*.urdf")) + list(seed_dir.glob("*.urdf"))
        urdf = cands[0] if cands else None
        if urdf is not None and urdf.is_file():
            phys = parse_urdf_physics(urdf)
            masses.append(phys["total_mass_kg"])
            thighs.append(phys["thigh_length_m"])
            calves.append(phys["calf_length_m"])
            legs.append(phys["leg_length_m"])
        elif body:
            masses.append(float(body.get("total_mass_kg", 0.0)))
            thighs.append(float(body.get("thigh_length_m", 0.0)))
            calves.append(float(body.get("calf_length_m", 0.0)))
            legs.append(float(body.get("leg_length_m", 0.0)))
        if "alpha" in morph:
            alphas.append(float(morph["alpha"]))

    def _s(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0}
        return {
            "n": len(vals),
            "min": min(vals),
            "max": max(vals),
            "mean": statistics.fmean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        }

    return {
        "profile": "dr_narrow_genloco",
        "template": "go2",
        "source_dir": str(DR_NARROW.relative_to(REPO)),
        "total_mass_kg": _s(masses),
        "thigh_length_m": _s(thighs),
        "calf_length_m": _s(calves),
        "leg_length_m": _s(legs),
        "alpha": _s(alphas),
        "control_note": (
            "DR narrow 個体は Go2 の env_cfg（kp=20, kd=0.5, action_scale=0.25）を流用。"
            "形態は URDF 生成で変動。go2_domain_randomized_env の質量スケール (0.9–1.1) とは別系統。"
        ),
    }


def _write_md(rows: List[Dict[str, Any]], dr: Dict[str, Any]) -> None:
    keys = [
        ("robot", "robot"),
        ("total_mass_kg", "mass [kg]"),
        ("thigh_length_m", "thigh [m]"),
        ("calf_length_m", "calf [m]"),
        ("leg_length_m", "leg [m]"),
        ("base_length_m", "base L [m]"),
        ("base_width_m", "base W [m]"),
        ("base_height_m", "base H [m]"),
        ("torque_effort_mean_nm", "τ mean [N·m]"),
        ("joint_vel_limit_max_rad_s", "ω max [rad/s]"),
        ("kp", "kp"),
        ("kd", "kd"),
        ("action_scale_rad", "action_scale [rad]"),
        ("base_init_z_m", "init z [m]"),
        ("num_obs", "num_obs"),
    ]
    lines = [
        "# Robot specs (A1)",
        "",
        "出典: URDF = `embodiment_schema.parse_urdf_physics` / 関節 limit。"
        "制御 = `train.py` の各 `get_*_cfgs`。",
        "",
        "| " + " | ".join(h for _, h in keys) + " |",
        "| " + " | ".join("---" for _ in keys) + " |",
    ]
    for r in rows:
        cells = []
        for k, _ in keys:
            v = r[k]
            if isinstance(v, float):
                cells.append(f"{v:.4g}" if abs(v) < 100 else f"{v:.3g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## DR narrow Go2（生成 100 体の分布）",
        "",
        f"- ディレクトリ: `{dr['source_dir']}`",
        f"- 質量 [kg]: min={dr['total_mass_kg'].get('min')} max={dr['total_mass_kg'].get('max')} "
        f"mean={dr['total_mass_kg'].get('mean')} std={dr['total_mass_kg'].get('std')} n={dr['total_mass_kg'].get('n')}",
        f"- 脚長 [m]: min={dr['leg_length_m'].get('min')} max={dr['leg_length_m'].get('max')} "
        f"mean={dr['leg_length_m'].get('mean')} std={dr['leg_length_m'].get('std')}",
        f"- alpha: min={dr['alpha'].get('min')} max={dr['alpha'].get('max')} mean={dr['alpha'].get('mean')}",
        f"- 制御: {dr['control_note']}",
        "",
        "## 単位メモ",
        "",
        "- 質量: kg / 長さ: m / 角度・関節速度: rad, rad/s / トルク上限: N·m（URDF `limit/@effort`）",
        "- kp, kd: Genesis `set_dofs_kp` / `set_dofs_kv` に渡すスカラー（全関節同一）",
        "- action_scale: ネットワーク出力 × scale + default_dof_pos → 目標関節角 [rad]",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    mod = _load_train_module()
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}
    for robot in ROBOTS:
        row, detail = _robot_row(robot, mod)
        rows.append(row)
        details[robot] = detail

    dr = _dr_narrow_summary(100)
    # synthetic row for DR narrow (range summary in notes / separate JSON)
    dr_row = {
        "robot": "go2_dr_narrow",
        "urdf_path": dr["source_dir"] + "/dr_narrow_seed*/",
        "cfg_source": "Go2 cfgs + generated URDFs (narrow genloco)",
        "total_mass_kg": dr["total_mass_kg"].get("mean"),
        "base_mass_kg": "",
        "base_length_m": "",
        "base_width_m": "",
        "base_height_m": "",
        "thigh_length_m": dr["thigh_length_m"].get("mean"),
        "calf_length_m": dr["calf_length_m"].get("mean"),
        "leg_length_m": dr["leg_length_m"].get("mean"),
        "joint_lower_min_rad": "",
        "joint_lower_max_rad": "",
        "joint_upper_min_rad": "",
        "joint_upper_max_rad": "",
        "torque_effort_min_nm": "",
        "torque_effort_max_nm": "",
        "torque_effort_mean_nm": "",
        "joint_vel_limit_min_rad_s": "",
        "joint_vel_limit_max_rad_s": "",
        "kp": 20.0,
        "kd": 0.5,
        "action_scale_rad": 0.25,
        "clip_actions": 100.0,
        "num_actions": 12,
        "num_obs": 45,
        "base_init_z_m": 0.42,
        "base_height_target_m": 0.3,
        "default_joint_angles_rad": "(same as Go2)",
        "default_joint_mean_rad": "",
        "default_joint_std_rad": "",
        "cmd_lin_vel_x": "[0.5, 0.5]",
        "notes": (
            f"mass[{dr['total_mass_kg'].get('min')},{dr['total_mass_kg'].get('max')}] "
            f"leg[{dr['leg_length_m'].get('min')},{dr['leg_length_m'].get('max')}] "
            f"n={dr['total_mass_kg'].get('n')}"
        ),
    }
    all_rows = rows + [dr_row]

    fieldnames = list(all_rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    payload = {
        "robots": {r["robot"]: r for r in rows},
        "go2_dr_narrow": dr,
        "go2_dr_narrow_row": dr_row,
        "details": details,
        "units": {
            "mass": "kg",
            "length": "m",
            "angle": "rad",
            "angular_velocity": "rad/s",
            "torque_effort": "N·m",
            "kp_kd": "Genesis DOF PD gains (scalar per joint group)",
            "action_scale": "rad (multiplies network action before adding default pose)",
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_md(rows, dr)
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_JSON}")
    for r in rows:
        print(
            f"  {r['robot']}: mass={r['total_mass_kg']:.2f} kg "
            f"leg={r['leg_length_m']:.3f} m kp={r['kp']} action_scale={r['action_scale_rad']}"
        )
    print(
        f"  go2_dr_narrow: mass mean={dr['total_mass_kg'].get('mean'):.2f} "
        f"[{dr['total_mass_kg'].get('min'):.2f},{dr['total_mass_kg'].get('max'):.2f}] "
        f"leg mean={dr['leg_length_m'].get('mean'):.3f}"
    )


if __name__ == "__main__":
    main()
