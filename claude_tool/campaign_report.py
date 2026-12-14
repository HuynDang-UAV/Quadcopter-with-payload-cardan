#!/usr/bin/env python3
"""
campaign_report.py - paired TCN OFF vs ON statistics for a fly_interleaved_tcn.py campaign (read-only).

Reads the campaign manifest (collector_logs/fly_campaign_<ts>.json), takes its valid logs, computes per-flight metrics
and prints mean +- std per condition, the ON/OFF change and a paired t-test (flights are paired in flight order).

Run from the project root (needs pandas + scipy + numpy, e.g. the torch_gpu env):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\campaign_report.py collector_logs\\fly_campaign_<ts>.json
        [--csv out.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
ARMED_U1_MIN_N = 1.0            # first row with total thrust above this marks the take-off start t0
HOVER_WINDOW_S = (9.5, 11.5)    # [s after t0] first hover (take-off ends at 8 s, cruise starts at ~11 s)
CRUISE_WINDOW_S = (13.0, 90.0)  # [s after t0] fallback cruise window (used only if the set-point never moves)
SP_SPEED_MIN_MPS = 0.05         # horizontal set-point speed above this marks the cruise phase (auto-detected per log)
CRUISE_START_SKIP_S = 2.0       # [s] skipped after the set-point starts moving (omega ramp-up)
CRUISE_END_MARGIN_S = 1.0       # [s] dropped before the set-point stops moving
LEGACY_WINDOW_S = (10.0, 65.0)  # [s after t0] window used by earlier campaigns (RMS XY secondary metric)
CROSS_TRACK_SUBSAMPLE = 5       # reference-curve decimation for the nearest-point search
LOG_PREFIX_STRIP = 9            # length of "<yyyyMMdd>_" in the log file name (used only for the printed label)
CONDITION_ORDER = ("off", "on")
# ----------------------------------------------------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_scale_report as tsr  # noqa: E402


def _win(t, window, t0):
    return (t >= t0 + window[0]) & (t <= t0 + window[1])


def cruise_window(d: pd.DataFrame, t0: float):
    """(start, end) of the cruise phase in seconds after t0, from the horizontal set-point speed."""
    t = d.time.values
    sp = np.c_[d.pos_sp_x.values, d.pos_sp_y.values]
    speed = np.linalg.norm(np.gradient(sp, t, axis=0), axis=1)
    moving = np.where((speed > SP_SPEED_MIN_MPS) & (t > t0))[0]
    if len(moving) < 10:
        return CRUISE_WINDOW_S
    return (t[moving[0]] - t0 + CRUISE_START_SKIP_S, t[moving[-1]] - t0 - CRUISE_END_MARGIN_S)


def flight_metrics(csv_path: Path) -> dict:
    d = pd.read_csv(csv_path)
    t = d.time.values
    t0 = t[int(np.argmax(d.u1N.values > ARMED_U1_MIN_N))]
    c = tsr._load(str(csv_path))
    k_vel = float(np.nanmean(tsr.k_from_velocity(c)))
    k_px4 = float("nan")
    time_csv = csv_path.with_name(csv_path.stem + "_time.csv")
    time_json = csv_path.with_name(csv_path.stem + "_time.json")
    if time_csv.exists() and time_json.exists():
        probe = tsr.k_from_time_probe(str(time_csv), str(time_json))
        if isinstance(probe, dict) and "k_px4" in probe:
            k_px4 = float(probe["k_px4"])
    ex, ey = d.pos_x - d.pos_sp_x, d.pos_y - d.pos_sp_y
    cw = cruise_window(d, t0)
    hov, cru, leg = (_win(t, w, t0) for w in (HOVER_WINDOW_S, cw, LEGACY_WINDOW_S))
    roll_err = np.degrees(d.sp_roll - d.att_roll)
    pitch_err = np.degrees(d.sp_pitch - d.att_pitch)
    ctm = cru
    P = np.c_[d.pos_x[ctm], d.pos_y[ctm]]
    S = np.c_[d.pos_sp_x[ctm], d.pos_sp_y[ctm]]
    xt = np.sqrt(((P[:, None, :] - S[None, ::CROSS_TRACK_SUBSAMPLE, :]) ** 2).sum(-1)).min(1)
    a, b = np.degrees(d.pay_alpha[cru]), np.degrees(d.pay_beta[cru])
    return {
        "k_vel": k_vel, "k_px4": k_px4, "cruise_s": float(cw[1] - cw[0]),
        "hover_offset_m": float(np.hypot(ex[hov].mean(), ey[hov].mean())),
        "static_att_err_deg": float(np.hypot(roll_err[hov].mean(), pitch_err[hov].mean())),
        "cross_track_rms_m": float(np.sqrt(np.mean(xt ** 2))),
        "cross_track_max_m": float(xt.max()),
        "rms_xy_cruise_m": float(np.sqrt(np.mean(ex[cru] ** 2 + ey[cru] ** 2))),
        "rms_xy_legacy_m": float(np.sqrt(np.mean(ex[leg] ** 2 + ey[leg] ** 2))),
        "swing_rms_deg": float(np.sqrt(np.mean(a ** 2 + b ** 2))),
        "swing_max_deg": float(np.max(np.hypot(a, b))),
        "alt_dev_max_m": float(np.abs(d.pos_z[cru] + 8.0).max()),
        "tau_att_rms_nm": float(np.sqrt(np.mean(d.tau_x[cru] ** 2 + d.tau_y[cru] ** 2))),
        "tau_comp_rms_nm": float(np.sqrt(np.mean(d.tau_c_x[cru] ** 2 + d.tau_c_y[cru] ** 2))),
        "tau_total_hover_x_nm": float(d.tau_total_x[hov].mean()),
        "tau_total_hover_y_nm": float(d.tau_total_y[hov].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = []
    for run in man["runs"]:
        if run.get("status") != "valid":
            continue
        m = flight_metrics(PROJECT_DIR / run["csv"].replace("\\", "/"))
        m.update(condition=run["condition"], log=Path(run["csv"].replace("\\", "/")).name[LOG_PREFIX_STRIP:-4])
        rows.append(m)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string(index=False))
    cols = [c for c in df.columns if c not in ("condition", "log")]
    off = df[df.condition == CONDITION_ORDER[0]].reset_index(drop=True)
    on = df[df.condition == CONDITION_ORDER[1]].reset_index(drop=True)
    n = min(len(off), len(on))
    print(f"\nOFF n={len(off)} | ON n={len(on)} | paired by flight order (n={n})")
    print(f"{'metric':24s}{'OFF mean+-std':>20s}{'ON mean+-std':>20s}{'ON/OFF':>9s}{'paired-t p':>12s}")
    for c in cols:
        a, b = off[c].values[:n], on[c].values[:n]
        ratio = b.mean() / a.mean() if abs(a.mean()) > 1e-12 else float("nan")
        p = stats.ttest_rel(b, a).pvalue if n > 2 else float("nan")
        print(f"{c:24s}{a.mean():11.3f}+-{a.std(ddof=1):6.3f}{b.mean():11.3f}+-{b.std(ddof=1):6.3f}{ratio:9.2f}{p:12.2g}")
    if args.csv is not None:
        df.to_csv(args.csv, index=False)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
