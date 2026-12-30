#!/usr/bin/env python3
"""sweep_v5_metrics.py - per-flight metrics of the V5 (node code 19) on/off sweep: attitude, position, payload swing, virtual joint sensor.
Read-only on the logs.  Output: compare_out/sweep_v5_metrics.csv (one row per flight).  Env: torch_gpu.  Run from the project root.

Phases follow the SET-POINT clock: t0 = first sample where pos_sp_z leaves its start value; take-off = [t0, t0+TAKEOFF_S]; track = figure-8.
Joint angles: the TCN outputs are gravity-referenced (yaw-free) and are rotated into the airframe before they are compared with pay_alpha/beta."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# ============================== PARAMETERS ==============================
ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = ROOT / "matlab_simulink_log"
OUT_CSV = ROOT / "claude_tool" / "compare_out" / "sweep_v5_metrics.csv"
DAYS = ("20261220", "20261224", "20261226", "20261227")
SWEEP_DAYS = ("20261226", "20261227")   # the sweep itself; the other days hold repeats of two cells
NODE_CODE = 19                          # tcn_v5srg
LAMBDA, KI = 70.2, 8.0                  # attitude gains every accepted flight must have
SP_MOVE_M = 0.01                        # set-point displacement that marks the trajectory start
TAKEOFF_S = 11.0                        # climb 8 s + hover 3 s
TRACK_S = (13.0, 78.0)                  # figure-8 part used for tracking / static / swing metrics
MIN_TRACK_S = 40.0                      # shorter figure-8 data = failed flight
GROUND_ROWS, CLEAR_M = 20, 0.15
FLIP_DEG = 60.0
WORKERS = 6
# ========================================================================


def rot_t(d, x, y, z):
    """R^T applied to a heading-frame vector, R = Ry(pitch) Rx(roll)."""
    cp, sp, ct, st = np.cos(d.att_roll), np.sin(d.att_roll), np.cos(d.att_pitch), np.sin(d.att_pitch)
    return ct * x - st * z, st * sp * x + cp * y + ct * sp * z, st * cp * x - sp * y + ct * cp * z


def joint_from_tcn(d):
    """Cardan joint angles and rates (body frame) implied by the TCN outputs."""
    ca, sa, cb, sb = np.cos(d.tcn_alpha), np.sin(d.tcn_alpha), np.cos(d.tcn_beta), np.sin(d.tcn_beta)
    ex, ey, ez = ca * sb, -sa, ca * cb
    bx, by, bz = rot_t(d, ex, ey, ez)
    p, q, r = d.rate_p, d.rate_q, d.rate_r
    dpsi = (q * np.sin(d.att_roll) + r * np.cos(d.att_roll)) / np.cos(d.att_pitch).clip(lower=0.05)
    ux, uy, uz = rot_t(d, -sa * sb * d.tcn_dalpha + ca * cb * d.tcn_dbeta - dpsi * ey, -ca * d.tcn_dalpha + dpsi * ex, -sa * cb * d.tcn_dalpha - ca * sb * d.tcn_dbeta)
    dx, dy, dz = ux - (q * bz - r * by), uy - (r * bx - p * bz), uz - (p * by - q * bx)
    return (np.arctan2(-by, bz), np.arcsin(bx.clip(-1, 1)), (by * dz - bz * dy) / (by ** 2 + bz ** 2).clip(lower=1e-6), dx / np.sqrt((1 - bx ** 2).clip(lower=1e-6)))


def true_swing_deg(d):
    """Angle between the real rod and the vertical."""
    ca, sa, cb, sb = np.cos(d.pay_alpha), np.sin(d.pay_alpha), np.cos(d.pay_beta), np.sin(d.pay_beta)
    bx, by, bz = sb, -sa * cb, ca * cb
    cp, sp, ct, st = np.cos(d.att_roll), np.sin(d.att_roll), np.cos(d.att_pitch), np.sin(d.att_pitch)
    return np.degrees(np.arccos((-st * bx + ct * sp * by + ct * cp * bz).clip(-1, 1)))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else np.nan


def one(path):
    q = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["params"]
    att, cfg, sw = np.array(q["att_param"], float), q["tcn_comp_cfg"], q.get("sw_cfg") or [0]
    on = float(cfg[0]) > 0.5
    if abs(att[0, 1] - LAMBDA) > 1e-6 or abs(att[0, 7] - KI) > 1e-6 or float(sw[0]) > 0.5 or (on and int(q["tcn_model_select"]) != NODE_CODE):
        return None
    d = pd.read_csv(path)
    t, h = d.time.to_numpy(), (d.pos_z.iloc[:GROUND_ROWS].median() - d.pos_z).to_numpy()
    t = t - t[int(np.argmax(np.abs(d.pos_sp_z - d.pos_sp_z.iloc[0]).to_numpy() > SP_MOVE_M))]
    L = float(d.true_l.median())
    tilt = np.degrees(np.maximum(d.att_roll.abs(), d.att_pitch.abs())).to_numpy()
    er, ep = np.degrees(d.sp_roll - d.att_roll).to_numpy(), np.degrees(d.sp_pitch - d.att_pitch).to_numpy()
    ex, ey, ez = (d.pos_x - d.pos_sp_x).to_numpy(), (d.pos_y - d.pos_sp_y).to_numpy(), (d.pos_z - d.pos_sp_z).to_numpy()
    swing = true_swing_deg(d).to_numpy()
    to = (t >= 0) & (t < TAKEOFF_S)
    free = np.where((h > L + CLEAR_M) & (t >= 0))[0]
    tr = (t >= TRACK_S[0]) & (t < TRACK_S[1])
    air = np.zeros(len(t), bool)
    if len(free):
        air[free[0]:free[-1] + 1] = True
    m = dict(log=path.stem, sweep=path.parent.name in SWEEP_DAYS, on=int(on), mp=round(float(d.true_mp.median()), 3), L=L, lx=round(float(d.true_lx.median()), 3), ly=round(float(d.true_ly.median()), 3),
             track_s=float(tr.sum() * np.median(np.diff(t))), tilt_max_deg=float(tilt[t >= 0].max()), tilt_takeoff_deg=float(tilt[to].max()))
    m["fail"] = int(m["tilt_max_deg"] > FLIP_DEG or m["track_s"] < MIN_TRACK_S)
    m["t_fail_s"] = float(t[np.argmax((tilt > FLIP_DEG) & (t >= 0))]) if m["tilt_max_deg"] > FLIP_DEG else np.nan
    exy = np.hypot(ex, ey)
    tau_s, tau_t = np.hypot(d.tau_x, d.tau_y).to_numpy(), np.hypot(d.tau_total_x, d.tau_total_y).to_numpy()
    tau_c = np.hypot(d.tau_c_x, d.tau_c_y).to_numpy()
    rate = np.degrees(np.hypot(d.rate_p, d.rate_q)).to_numpy()
    m.update(att_static_deg=float(np.hypot(er[tr].mean(), ep[tr].mean())), att_rms_deg=rms(np.hypot(er, ep)[tr]), att_takeoff_rms_deg=rms(np.hypot(er, ep)[to]), att_takeoff_max_deg=float(np.hypot(er, ep)[to].max()),
             rate_rms_dps=rms(rate[tr]), xy_rms_m=rms(exy[tr]), xyz_rms_m=rms(np.sqrt(exy ** 2 + ez ** 2)[tr]), xy_max_m=float(exy[tr].max()) if tr.any() else np.nan, xy_static_m=float(np.hypot(ex[tr].mean(), ey[tr].mean())),
             xy_takeoff_max_m=float(exy[to].max()), xy_takeoff_rms_m=rms(exy[to]), z_rms_m=rms(ez[tr]), swing_rms_deg=rms(swing[tr]), swing_p95_deg=float(np.percentile(swing[tr], 95)) if tr.any() else np.nan,
             swing_max_deg=float(swing[tr].max()) if tr.any() else np.nan, tau_smc_nm=float(np.hypot(d.tau_x[tr].mean(), d.tau_y[tr].mean())), tau_total_nm=float(np.hypot(d.tau_total_x[tr].mean(), d.tau_total_y[tr].mean())),
             tau_comp_nm=float(np.hypot(d.tau_c_x[tr].mean(), d.tau_c_y[tr].mean())), tau_smc_rms=rms(tau_s[tr]), tau_total_rms=rms(tau_t[tr]), tau_comp_rms=rms(tau_c[tr]))
    m.update({f"{c}_mean": float(d[c][tr].mean()) for c in ("tau_c_x", "tau_c_y", "tau_total_x", "tau_total_y")})   # signed, for the moment map
    k = to & air                                                       # swing after the payload has left the ground, still inside the take-off phase
    m["swing_takeoff_rms_deg"] = rms(swing[k])
    a, b, da, db = joint_from_tcn(d)
    s = air & (d.tcn_valid.to_numpy() > 0.5)
    m["air_s"] = float(s.sum() * np.median(np.diff(t)))
    for n, est, ref in (("alpha", a, d.pay_alpha), ("beta", b, d.pay_beta), ("dalpha", da, d.pay_dalpha), ("dbeta", db, d.pay_dbeta)):
        for tag, w in (("", s), ("_trk", s & tr)):
            e, y = np.degrees((est - ref).to_numpy()[w]), np.degrees(ref.to_numpy()[w])
            if len(e):
                m[f"{n}_rmse{tag}"], m[f"{n}_bias{tag}"], m[f"{n}_std{tag}"], m[f"{n}_r2{tag}"], m[f"{n}_sig{tag}"] = rms(e), float(e.mean()), float(e.std()), float(1 - np.mean(e ** 2) / y.var()), float(y.std())
    return m


def main():
    files = [p for day in DAYS for p in sorted((LOG_ROOT / day).glob("*.csv")) if not p.stem.endswith("_time")]
    with Pool(WORKERS) as pool:
        rows = [r for r in pool.map(one, files, chunksize=2) if r]
    R = pd.DataFrame(rows).sort_values("log")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT_CSV, index=False)
    print(len(files), "logs read,", len(R), "accepted:", OUT_CSV)


if __name__ == "__main__":
    main()
