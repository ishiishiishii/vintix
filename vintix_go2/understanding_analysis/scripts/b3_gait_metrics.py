#!/usr/bin/env python3
"""B3: Gait comparison from expert AD H5 (offline; no GPU).

Estimates stride period, inter-leg phase, joint amplitude from proprio.
True foot-contact duty / base height / lin-vel tracking are NOT in H5 —
documented as unavailable without re-sim.

Does not modify training code.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "vintix_go2" / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
TAB = ROOT / "tables"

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

# train.py joint_names order: FR, FL, RR, RL × hip/thigh/calf
LEG_THIGH = {"FR": 1, "FL": 4, "RR": 7, "RL": 10}
LEG_CALF = {"FR": 2, "FL": 5, "RR": 8, "RL": 11}
# Pairs for gait family scores (phase lag in cycles; 0=in-phase, 0.5=anti)
PAIRS = {
    "diag_FR_RL": ("FR", "RL"),  # trot diagonals
    "diag_FL_RR": ("FL", "RR"),
    "lat_FR_FL": ("FR", "FL"),  # front pair (bound) / lateral
    "lat_RR_RL": ("RR", "RL"),
    "ipsilat_FR_RR": ("FR", "RR"),  # pace (same side)
    "ipsilat_FL_RL": ("FL", "RL"),
}

N_LAST_CHUNKS = 2
MAX_STEPS = 80_000
DT = 0.02  # env control dt [s]
OBS_SCALE_ANG_VEL = 0.25
OBS_SCALE_LIN_VEL = 2.0
OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05
# Autocorr search window: 0.2–2.0 s (typical quadruped stride)
MIN_LAG = int(0.20 / DT)
MAX_LAG = int(2.00 / DT)
WINDOW = 2500  # steps per window for period/phase (~50 s)
N_WINDOWS = 24
RNG = np.random.default_rng(0)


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


def _decode_obs(obs: np.ndarray) -> Dict[str, np.ndarray]:
    ang = obs[:, 0:3] / OBS_SCALE_ANG_VEL  # rad/s
    grav = obs[:, 3:6]
    cmd = obs[:, 6:9].copy()
    cmd[:, 0] /= OBS_SCALE_LIN_VEL
    cmd[:, 1] /= OBS_SCALE_LIN_VEL
    cmd[:, 2] /= OBS_SCALE_ANG_VEL
    dof_pos = obs[:, 9:21] / OBS_SCALE_DOF_POS
    dof_vel = obs[:, 21:33] / OBS_SCALE_DOF_VEL
    return {
        "ang_vel_rad_s": ang,
        "projected_gravity": grav,
        "cmd_lin_x": cmd[:, 0],
        "cmd_lin_y": cmd[:, 1],
        "cmd_yaw": cmd[:, 2],
        "dof_pos_offset_rad": dof_pos,
        "dof_vel_rad_s": dof_vel,
    }


def _autocorr_period(x: np.ndarray) -> Tuple[float, float]:
    """Return (period_s, peak_corr). NaN if no clear peak."""
    x = x - x.mean()
    std = x.std()
    if std < 1e-8 or x.shape[0] < MAX_LAG + 10:
        return float("nan"), float("nan")
    x = x / std
    # FFT-based autocorr
    n = int(2 ** np.ceil(np.log2(2 * x.shape[0] - 1)))
    fx = np.fft.rfft(x, n=n)
    ac = np.fft.irfft(fx * np.conj(fx), n=n)[: x.shape[0]]
    ac /= ac[0]
    lo, hi = MIN_LAG, min(MAX_LAG, ac.shape[0] - 1)
    seg = ac[lo:hi]
    if seg.size == 0:
        return float("nan"), float("nan")
    k = int(np.argmax(seg)) + lo
    return float(k * DT), float(ac[k])


def _phase_lag_cycles(a: np.ndarray, b: np.ndarray, period_s: float) -> float:
    """Lag of b relative to a, in cycles [0, 1), via cross-corr peak near ±0.5 period."""
    if not np.isfinite(period_s) or period_s <= 0:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    a = a / a.std()
    b = b / b.std()
    max_lag = int(round(period_s / DT))
    max_lag = max(max_lag, 1)
    # restricted cross-corr
    best_lag = 0
    best_val = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[: len(a) - lag or None], b[lag:]
        else:
            aa, bb = a[-lag:], b[: len(b) + lag or None]
        n = min(aa.shape[0], bb.shape[0])
        if n < 50:
            continue
        val = float(np.dot(aa[:n], bb[:n]) / n)
        if val > best_val:
            best_val = val
            best_lag = lag
    cycles = (best_lag * DT) / period_s
    # wrap to [0, 1)
    cycles = cycles % 1.0
    if cycles < 0:
        cycles += 1.0
    return float(cycles)


def _circ_dist(p: float) -> float:
    """Distance of phase (cycles) to 0 (in-phase), in [0, 0.5]."""
    if not np.isfinite(p):
        return float("nan")
    d = abs(p) % 1.0
    return float(min(d, 1.0 - d))


def _gait_scores(phases: Dict[str, float]) -> Dict[str, float]:
    """Higher = more like that family (0–1-ish). Uses how close key pairs are to expected phase."""
    # trot: diagonals in-phase (~0), laterals anti (~0.5)
    d_fr_rl = _circ_dist(phases.get("diag_FR_RL", float("nan")))
    d_fl_rr = _circ_dist(phases.get("diag_FL_RR", float("nan")))
    a_fr_fl = abs(_circ_dist(phases.get("lat_FR_FL", float("nan"))) - 0.5)
    a_rr_rl = abs(_circ_dist(phases.get("lat_RR_RL", float("nan"))) - 0.5)
    # pace: ipsilateral in-phase, front/rear anti
    d_fr_rr = _circ_dist(phases.get("ipsilat_FR_RR", float("nan")))
    d_fl_rl = _circ_dist(phases.get("ipsilat_FL_RL", float("nan")))
    # bound: front pair in-phase, rear pair in-phase, front-rear anti
    d_front = _circ_dist(phases.get("lat_FR_FL", float("nan")))
    d_rear = _circ_dist(phases.get("lat_RR_RL", float("nan")))

    def pack(*vals: float) -> float:
        if any(not np.isfinite(v) for v in vals):
            return float("nan")
        # convert distances-to-ideal (0 best) into score
        return float(1.0 - float(np.mean(vals)) / 0.5)

    trot = pack(d_fr_rl, d_fl_rr, a_fr_fl, a_rr_rl)
    pace = pack(d_fr_rr, d_fl_rl, a_fr_fl, a_rr_rl)
    bound = pack(d_front, d_rear, abs(d_fr_rl - 0.5) if np.isfinite(d_fr_rl) else float("nan"),
                 abs(d_fl_rr - 0.5) if np.isfinite(d_fl_rr) else float("nan"))
    return {"trot_score": trot, "pace_score": pace, "bound_score": bound}


def _window_starts(n: int) -> np.ndarray:
    if n <= WINDOW:
        return np.array([0], dtype=int)
    max_start = n - WINDOW
    if max_start <= N_WINDOWS:
        return np.linspace(0, max_start, num=min(N_WINDOWS, max_start + 1), dtype=int)
    return RNG.choice(max_start + 1, size=N_WINDOWS, replace=False)


def _analyze_robot(obs: np.ndarray) -> Dict[str, Any]:
    d = _decode_obs(obs)
    dof = d["dof_pos_offset_rad"]
    thighs = {leg: dof[:, idx] for leg, idx in LEG_THIGH.items()}
    calves = {leg: dof[:, idx] for leg, idx in LEG_CALF.items()}

    periods: List[float] = []
    peaks: List[float] = []
    phase_lists: Dict[str, List[float]] = {k: [] for k in PAIRS}
    for s in _window_starts(dof.shape[0]):
        sl = slice(s, s + WINDOW if dof.shape[0] > WINDOW else None)
        # period from mean of FR+FL thigh (front) for stability
        sig = 0.5 * (thighs["FR"][sl] + thighs["FL"][sl])
        per, peak = _autocorr_period(sig)
        if np.isfinite(per):
            periods.append(per)
            peaks.append(peak)
        for name, (la, lb) in PAIRS.items():
            ph = _phase_lag_cycles(thighs[la][sl], thighs[lb][sl], per)
            if np.isfinite(ph):
                phase_lists[name].append(ph)

    period_mean = float(np.nanmean(periods)) if periods else float("nan")
    period_std = float(np.nanstd(periods)) if periods else float("nan")
    peak_mean = float(np.nanmean(peaks)) if peaks else float("nan")

    # circular mean of phases
    phase_mean: Dict[str, float] = {}
    for name, vals in phase_lists.items():
        if not vals:
            phase_mean[name] = float("nan")
            continue
        ang = np.asarray(vals) * 2 * np.pi
        mean = np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi)
        if mean < 0:
            mean += 1.0
        phase_mean[name] = float(mean)

    scores = _gait_scores(phase_mean)
    label = "unclear"
    if all(np.isfinite(scores[k]) for k in ("trot_score", "pace_score", "bound_score")):
        label = max(scores, key=lambda k: scores[k]).replace("_score", "")

    # amplitudes (p95-p05) per role
    role_amp = {}
    for role, idxs in (("hip", [0, 3, 6, 9]), ("thigh", [1, 4, 7, 10]), ("calf", [2, 5, 8, 11])):
        vals = dof[:, idxs]
        amp = float(np.mean(np.percentile(vals, 95, axis=0) - np.percentile(vals, 5, axis=0)))
        role_amp[f"{role}_amp_p05_p95_rad"] = amp
        role_amp[f"{role}_mean_rad"] = float(vals.mean())
        role_amp[f"{role}_std_rad"] = float(vals.std())

    # calf "flexed fraction" proxy (NOT contact duty): fraction below median per leg, then mean
    flexed = []
    for leg, idx in LEG_CALF.items():
        x = calves[leg]
        flexed.append(float(np.mean(x < np.median(x))))
    calf_flex_frac = float(np.mean(flexed))  # ~0.5 by construction per leg; keep as sanity

    # orientation / ang vel stability
    grav_z = d["projected_gravity"][:, 2]  # ≈ -1 when upright
    pitch_proxy = d["projected_gravity"][:, 0]  # body-x gravity component
    roll_proxy = d["projected_gravity"][:, 1]

    out = {
        "n_steps": int(dof.shape[0]),
        "n_windows": int(len(_window_starts(dof.shape[0]))),
        "stride_period_s_mean": period_mean,
        "stride_period_s_std": period_std,
        "stride_freq_hz_mean": (1.0 / period_mean) if period_mean and np.isfinite(period_mean) else float("nan"),
        "autocorr_peak_mean": peak_mean,
        "phase_cycles": phase_mean,
        **scores,
        "gait_family_guess": label,
        **role_amp,
        "calf_below_median_frac_mean": calf_flex_frac,
        "cmd_lin_x_mean": float(d["cmd_lin_x"].mean()),
        "cmd_lin_x_std": float(d["cmd_lin_x"].std()),
        "ang_vel_norm_mean": float(np.linalg.norm(d["ang_vel_rad_s"], axis=1).mean()),
        "ang_vel_norm_std": float(np.linalg.norm(d["ang_vel_rad_s"], axis=1).std()),
        "grav_z_mean": float(grav_z.mean()),
        "pitch_proxy_std": float(pitch_proxy.std()),
        "roll_proxy_std": float(roll_proxy.std()),
        "unavailable_from_h5": [
            "true_foot_contact_duty",
            "base_height_m",
            "lin_vel_tracking_error_m_s",
        ],
    }
    return out


def _plot_period_bars(rows: Dict[str, Dict[str, Any]], path: Path) -> None:
    labels = [ROBOT_LABELS[r] for r in ROBOT_ORDER]
    means = [rows[r]["stride_period_s_mean"] for r in ROBOT_ORDER]
    stds = [rows[r]["stride_period_s_std"] for r in ROBOT_ORDER]
    colors = [ROBOT_COLORS[r] for r in ROBOT_ORDER]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, color=colors, width=0.62, capsize=0, error_kw={"elinewidth": 1.6})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel("Stride period [s]", fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylim(0, max(0.1, max(m + s for m, s in zip(means, stds)) * 1.25))
    ax.axhline(0.0, color="#888", lw=0.8)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.14)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def _plot_phase_radar(rows: Dict[str, Dict[str, Any]], path: Path) -> None:
    """Bar of circular distances to in-phase for key pairs (trot vs pace cues)."""
    pair_keys = ["diag_FR_RL", "diag_FL_RR", "lat_FR_FL", "ipsilat_FR_RR"]
    pair_labels = ["FR–RL\n(diag)", "FL–RR\n(diag)", "FR–FL\n(front)", "FR–RR\n(ipsi)"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(pair_keys))
    width = 0.18
    for i, r in enumerate(ROBOT_ORDER):
        vals = [_circ_dist(rows[r]["phase_cycles"].get(k, float("nan"))) for k in pair_keys]
        ax.bar(
            x + (i - 1.5) * width,
            vals,
            width=width,
            color=ROBOT_COLORS[r],
            label=ROBOT_LABELS[r],
        )
    ax.axhline(0.5, color="#666", ls="--", lw=1.0, label="anti-phase 0.5")
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=12)
    ax.set_ylabel("Phase distance to in-phase [cycles]", fontsize=14)
    ax.set_ylim(0, 0.55)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=11, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.18))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.28)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def _plot_joint_amp(rows: Dict[str, Dict[str, Any]], path: Path) -> None:
    roles = ["hip", "thigh", "calf"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(roles))
    width = 0.18
    for i, r in enumerate(ROBOT_ORDER):
        vals = [rows[r][f"{role}_amp_p05_p95_rad"] for role in roles]
        ax.bar(x + (i - 1.5) * width, vals, width=width, color=ROBOT_COLORS[r], label=ROBOT_LABELS[r])
    ax.set_xticks(x)
    ax.set_xticklabels(["hip", "thigh", "calf"], fontsize=14)
    ax.set_ylabel("Joint amp (p95−p05) [rad]", fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=11, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.22)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def _write_table(rows: Dict[str, Dict[str, Any]]) -> None:
    fieldnames = [
        "robot",
        "stride_period_s_mean",
        "stride_period_s_std",
        "stride_freq_hz_mean",
        "autocorr_peak_mean",
        "gait_family_guess",
        "trot_score",
        "pace_score",
        "bound_score",
        "phase_diag_FR_RL",
        "phase_diag_FL_RR",
        "phase_lat_FR_FL",
        "phase_ipsilat_FR_RR",
        "hip_amp_p05_p95_rad",
        "thigh_amp_p05_p95_rad",
        "calf_amp_p05_p95_rad",
        "cmd_lin_x_mean",
        "ang_vel_norm_mean",
        "pitch_proxy_std",
        "roll_proxy_std",
        "n_steps",
        "n_windows",
    ]
    csv_path = TAB / "gait_metrics.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in ROBOT_ORDER:
            row = rows[r]
            w.writerow(
                {
                    "robot": r,
                    "stride_period_s_mean": f"{row['stride_period_s_mean']:.4f}",
                    "stride_period_s_std": f"{row['stride_period_s_std']:.4f}",
                    "stride_freq_hz_mean": f"{row['stride_freq_hz_mean']:.4f}",
                    "autocorr_peak_mean": f"{row['autocorr_peak_mean']:.4f}",
                    "gait_family_guess": row["gait_family_guess"],
                    "trot_score": f"{row['trot_score']:.3f}",
                    "pace_score": f"{row['pace_score']:.3f}",
                    "bound_score": f"{row['bound_score']:.3f}",
                    "phase_diag_FR_RL": f"{row['phase_cycles'].get('diag_FR_RL', float('nan')):.3f}",
                    "phase_diag_FL_RR": f"{row['phase_cycles'].get('diag_FL_RR', float('nan')):.3f}",
                    "phase_lat_FR_FL": f"{row['phase_cycles'].get('lat_FR_FL', float('nan')):.3f}",
                    "phase_ipsilat_FR_RR": f"{row['phase_cycles'].get('ipsilat_FR_RR', float('nan')):.3f}",
                    "hip_amp_p05_p95_rad": f"{row['hip_amp_p05_p95_rad']:.4f}",
                    "thigh_amp_p05_p95_rad": f"{row['thigh_amp_p05_p95_rad']:.4f}",
                    "calf_amp_p05_p95_rad": f"{row['calf_amp_p05_p95_rad']:.4f}",
                    "cmd_lin_x_mean": f"{row['cmd_lin_x_mean']:.4f}",
                    "ang_vel_norm_mean": f"{row['ang_vel_norm_mean']:.4f}",
                    "pitch_proxy_std": f"{row['pitch_proxy_std']:.4f}",
                    "roll_proxy_std": f"{row['roll_proxy_std']:.4f}",
                    "n_steps": row["n_steps"],
                    "n_windows": row["n_windows"],
                }
            )

    md = [
        "# B3: Gait metrics (offline from H5)",
        "",
        "学習コード未変更。AD H5 の学習後半から大腿関節角の自己相関・相互相関で歩容を推定。",
        "",
        "## 制限（H5 に無い量）",
        "",
        "- **真の足接地デューティ比**・**胴体高さ [m]**・**線形速度追従誤差 [m/s]** は H5 に未記録。",
        "  再シミュレーションが必要（本 tick は GPU 占有のため未実施）。",
        "",
        "## 方法",
        "",
        f"- 制御周期 dt = {DT} s。窓 = {WINDOW} steps（≈{WINDOW * DT:.0f} s）× 最大 {N_WINDOWS}。",
        "- ストライド周期: 前脚 thigh 平均の自己相関ピーク（探索 0.2–2.0 s）。",
        "- 脚間位相差 [cycles]: thigh 同士の相互相関（0=同位相, 0.5=逆位相）。",
        "- gait_family_guess: trot / pace / bound スコアの最大（ヒューリスティック）。",
        "",
        "## 結果要約",
        "",
        "| robot | period [s] | freq [Hz] | guess | trot | pace | bound | thigh amp [rad] |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in ROBOT_ORDER:
        row = rows[r]
        md.append(
            f"| {ROBOT_LABELS[r]} | {row['stride_period_s_mean']:.3f}±{row['stride_period_s_std']:.3f} "
            f"| {row['stride_freq_hz_mean']:.2f} | {row['gait_family_guess']} "
            f"| {row['trot_score']:.2f} | {row['pace_score']:.2f} | {row['bound_score']:.2f} "
            f"| {row['thigh_amp_p05_p95_rad']:.3f} |"
        )
    md.extend(
        [
            "",
            "## 位相差（in-phase からの距離 [cycles]; 0=同位相, 0.5=逆位相）",
            "",
            "| robot | FR–RL diag | FL–RR diag | FR–FL front | FR–RR ipsi |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in ROBOT_ORDER:
        ph = rows[r]["phase_cycles"]
        md.append(
            f"| {ROBOT_LABELS[r]} | {_circ_dist(ph.get('diag_FR_RL', float('nan'))):.3f} "
            f"| {_circ_dist(ph.get('diag_FL_RR', float('nan'))):.3f} "
            f"| {_circ_dist(ph.get('lat_FR_FL', float('nan'))):.3f} "
            f"| {_circ_dist(ph.get('ipsilat_FR_RR', float('nan'))):.3f} |"
        )
    (TAB / "gait_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    rows: Dict[str, Dict[str, Any]] = {}
    metas: Dict[str, Any] = {}
    for r in ROBOT_ORDER:
        obs, act, meta = _load_late(ROBOT_H5[r])
        del act  # unused; period from joints
        rows[r] = _analyze_robot(obs)
        metas[r] = meta
        print(
            f"{r}: period={rows[r]['stride_period_s_mean']:.3f}s "
            f"guess={rows[r]['gait_family_guess']} "
            f"trot={rows[r]['trot_score']:.2f} pace={rows[r]['pace_score']:.2f}"
        )

    _write_table(rows)
    _plot_period_bars(rows, FIG / "gait_stride_period_by_robot.png")
    _plot_phase_radar(rows, FIG / "gait_leg_phase_distance_by_robot.png")
    _plot_joint_amp(rows, FIG / "gait_joint_amp_p05_p95_by_role.png")

    payload = {
        "dt_s": DT,
        "window_steps": WINDOW,
        "n_windows_target": N_WINDOWS,
        "robots": {r: {"meta": metas[r], "metrics": rows[r]} for r in ROBOT_ORDER},
        "figures": [
            "figures/gait_stride_period_by_robot.png",
            "figures/gait_leg_phase_distance_by_robot.png",
            "figures/gait_joint_amp_p05_p95_by_role.png",
        ],
        "tables": ["tables/gait_metrics.csv", "tables/gait_metrics.md"],
    }
    (RES / "b3_gait_metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("wrote", RES / "b3_gait_metrics.json")


if __name__ == "__main__":
    main()
