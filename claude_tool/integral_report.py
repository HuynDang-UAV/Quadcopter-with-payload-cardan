"""Arm-by-arm report of the attitude-integral (SMC with ki) flights.

Arm = (node code or B0, ki of att_param column 8, requested hook offset). Read-only: reads matlab_simulink_log/<day>/*.csv/.json.
Run from the project root:
    python claude_tool\\integral_report.py --day 20261214 --from_ts 1252 [--save_csv claude_tool\\compare_out\\integral_20261214.csv]

Metrics (per flight, 'late' = core segment from 40 s after the first airborne sample, as in model_comparison_report.py):
  static_deg      mean |sp - att| (roll/pitch resultant)
  hover_off_m     mean horizontal distance pos - pos_sp over the late part
  cross_m / rms_xy_m   RMS of pos - pos_sp over 30 s .. end of core (cross-track not separated, so only a tracking index)
  rms_rp_deg, peak_early_deg, swing_true_rms_deg, tau_att_rms (SMC attitude torque), tau_c_rms (TCN compensation)
  sat_frac        fraction of late samples with |tau_x| or |tau_y| above SAT_FRAC x tau_rol_max_n (attitude torque saturation)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as ssig
from scipy import stats as sst

# ----------------------------------------------------------------------------- PARAMETERS
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_ROOT = PROJECT_DIR / "matlab_simulink_log"
CORE_ALT_FRAC = 0.85
CORE_LATE_FROM_S = 40.0
EARLY_S = 30.0
TRACK_FROM_S = 30.0
SAT_FRAC = 0.95
LIFT_ALT_M = 0.3
PAYLOAD_FREE_MARGIN_M = 0.3
WINDOW_S = 10.0
FLIP_DEG = 60.0
SWING_BAND_HZ = (0.2, 1.0)     # band (Simulink time) of the payload resonance: primary metric of the swing-damper hypothesis H9
SWING_BAND_ORDER = 4           # Butterworth order of the band-pass used for swing_band_deg
PD_COL_ENABLE, PD_COL_ZETA, PD_COL_KP = 0, 1, 2  # 0-based positions in sw_cfg (InitParam_v2.m) of the swing-damper switch, zeta and Kp
DRIFT_EARLY_S = (20.0, 30.0)   # window (s after lift-off) for the raw TCN output at the start of the steady part
DRIFT_LATE_S = (70.0, 80.0)    # window (s after lift-off) at its end; drift = change of mean tcn_tau between the two
ECC_TOL_M = 0.005
LAMBDA_REF = 26.0              # attitude sliding gain lambda (att_param(1,2)) of every flight before 2026-12-17 23:00; other values are added to the arm label
ROPE_REF_M = 2.0               # rope length of every flight before 2026-12-19; other lengths are added to the arm label
A_MAX_XY_REF = 3.0             # a_max_xy [m/s^2] of every flight before 2026-12-17 22:30 (setpoint tilt about 17 deg); other values are added to the arm label
DEFAULT_DAY, DEFAULT_FROM, DEFAULT_TO = "20261214", "1252", "2359"
NODE_NAMES = {1: "tcn_v2", 2: "tcn_v2d", 3: "tcn_v3", 4: "gru_v1", 5: "tcn_v2_fast", 6: "tcn_v3a", 7: "tcn_v3a_fast", 8: "tcn_v2_rawsp", 9: "tcn_v4", 10: "tcn_v4_sched", 11: "gru_v2", 12: "gru_v2_sched", 13: "gru_v2b_sched", 14: "tcn_v5_sched", 15: "tcn_v5np_sched", 16: "tcn_v5_lp_sched", 17: "tcn_v5s_sched", 18: "tcn_v5sr", 19: "tcn_v5srg", 20: "tcn_v5srgf", 21: "tcn_v5srgb"}
TUNABLE_CODES = (21,)           # codes whose gains / boost filter come from InitParam_v2.m: added to the arm label
METRICS = ["static_deg", "peak_all_deg", "peak_win_deg", "static_win_deg", "tauc_free_pct", "hover_off_m", "rms_xy_m", "rms_rp_deg", "peak_early_deg", "swing_true_rms_deg", "swing_band_deg",
           "tau_att_rms", "tau_c_rms", "drift_nm", "tcn_tau_late_nm", "flip"]
TESTED = ["drift_nm", "static_deg", "peak_all_deg", "peak_win_deg", "static_win_deg", "hover_off_m", "rms_xy_m", "peak_early_deg", "swing_true_rms_deg", "swing_band_deg", "rms_rp_deg"]
# -----------------------------------------------------------------------------


def arm_of(params: dict, ecc: tuple) -> str:
    att = params.get("att_param") or [[]]
    ki = float(att[0][7]) if len(att[0]) > 7 else 0.0
    cfg = params.get("tcn_comp_cfg") or [1]
    node = "TCN off" if float(cfg[0]) < 0.5 else NODE_NAMES.get(int(params.get("tcn_model_select") or 1), "?")
    gain = f" g{float(cfg[1]):g}" if float(cfg[0]) >= 0.5 and len(cfg) > 1 else ""
    if float(cfg[0]) >= 0.5 and int(params.get("tcn_model_select") or 1) in TUNABLE_CODES:
        g0, g1 = params["tcn_gain_start_xy"], params["tcn_gain_end_xy"]
        gain += f" k[{g0[0]:g},{g0[1]:g}]->[{g1[0]:g},{g1[1]:g}] lp{float(params['tcn_boost_lp_hz']):g}"
    sw = params.get("sw_cfg") or []
    on = len(sw) > PD_COL_KP and float(sw[PD_COL_ENABLE]) > 0.5
    pd_txt = f" | PD z{float(sw[PD_COL_ZETA]):g} Kp{float(sw[PD_COL_KP]):g}" if on else ""
    amax = float((params.get("pos_param") or [[0] * 6])[0][4]) if len((params.get("pos_param") or [[0]])[0]) > 4 else A_MAX_XY_REF
    amax_txt = f" | a_max {amax:g}" if abs(amax - A_MAX_XY_REF) > 1e-9 else ""
    lam = float(att[0][1]) if len(att[0]) > 1 else LAMBDA_REF
    lam_txt = f" | lam {lam:g}" if abs(lam - LAMBDA_REF) > 1e-9 else ""
    rope = float(params.get("l") or ROPE_REF_M)
    rope_txt = f" | L {rope:g}" if abs(rope - ROPE_REF_M) > 1e-9 else ""
    return f"{node}{gain} | ki {ki:g}{pd_txt}{amax_txt}{lam_txt}{rope_txt} | ecc {ecc[0]:+.2f},{ecc[1]:+.2f}"


def band_rms(x: np.ndarray, fs: float, band: tuple, order: int) -> np.ndarray:
    """Band-passed copy of x (zero-phase)."""
    sos = ssig.butter(order, [band[0] / (fs / 2.0), band[1] / (fs / 2.0)], btype="band", output="sos")
    return ssig.sosfiltfilt(sos, x)


def flight_metrics(d: pd.DataFrame, tau_sat: float) -> dict:
    t = d["time"].to_numpy() - d["time"].iloc[0]
    z = -d["pos_z"].to_numpy()
    zm = np.median(z[z > 0.5 * z.max()])
    air = z >= CORE_ALT_FRAC * zm
    i0 = int(np.argmax(air))
    i1 = len(air) - int(np.argmax(air[::-1]))
    core = np.zeros(len(t), bool)
    core[i0:i1] = True
    late = core & (t >= t[i0] + CORE_LATE_FROM_S)
    early = core & (t < t[i0] + EARLY_S)
    track = core & (t >= t[i0] + TRACK_FROM_S)
    r, p = np.degrees(d["att_roll"].to_numpy()), np.degrees(d["att_pitch"].to_numpy())
    sr, sp = np.degrees(d["sp_roll"].to_numpy()), np.degrees(d["sp_pitch"].to_numpy())
    err = np.hypot(sr - r, sp - p)
    sw = np.degrees(np.hypot(d["pay_alpha"].to_numpy(), d["pay_beta"].to_numpy()))
    fs = 1.0 / float(np.median(np.diff(t)))
    sw_band = np.degrees(np.hypot(band_rms(d["pay_alpha"].to_numpy(), fs, SWING_BAND_HZ, SWING_BAND_ORDER),
                                  band_rms(d["pay_beta"].to_numpy(), fs, SWING_BAND_HZ, SWING_BAND_ORDER)))
    dxy = np.hypot(d["pos_x"] - d["pos_x_sp_alias"], d["pos_y"] - d["pos_y_sp_alias"]).to_numpy()
    def mean_or_nan(x: np.ndarray) -> float:
        return float(np.mean(x)) if x.size else float("nan")

    final = mean_or_nan(err[late])
    L = float(d["true_l"].median())
    i_lift = int(np.argmax(z > LIFT_ALT_M))
    free = z > L + PAYLOAD_FREE_MARGIN_M
    i_free = int(np.argmax(free)) if free.any() else i_lift
    win = (t >= t[i_free]) & (t < t[i_free] + WINDOW_S)
    tc_full = np.hypot(d["tau_c_x"], d["tau_c_y"]).to_numpy()
    steady = (t >= t[i_lift] + CORE_LATE_FROM_S) & (t < t[i_lift] + 80.0)
    tc_ss = float(np.median(tc_full[steady])) if steady.any() else float("nan")
    tauc_free = float(100.0 * tc_full[max(0, i_free - 1):i_free + 1].mean() / tc_ss) if np.isfinite(tc_ss) and tc_ss > 0.05 else float("nan")
    tau_att = np.hypot(d["tau_x"], d["tau_y"]).to_numpy()
    tau_c = np.hypot(d["tau_c_x"], d["tau_c_y"]).to_numpy()
    sat = ((d["tau_x"].abs() > SAT_FRAC * tau_sat) | (d["tau_y"].abs() > SAT_FRAC * tau_sat)).to_numpy()
    t_lift = t[i_lift]
    w_a = (t >= t_lift + DRIFT_EARLY_S[0]) & (t < t_lift + DRIFT_EARLY_S[1])
    w_b = (t >= t_lift + DRIFT_LATE_S[0]) & (t < t_lift + DRIFT_LATE_S[1])
    tt = d[["tcn_tau_x", "tcn_tau_y"]].to_numpy()
    if w_a.any() and w_b.any():
        drift = float(np.linalg.norm(tt[w_b].mean(0) - tt[w_a].mean(0)))
        tau_late = float(np.linalg.norm(tt[w_b].mean(0)))
    else:
        drift = tau_late = float("nan")
    return {"static_deg": float(final), "drift_nm": drift, "tcn_tau_late_nm": tau_late,
            "peak_all_deg": float(max(np.abs(r).max(), np.abs(p).max())),
            "peak_win_deg": float(max(np.abs(r[win]).max(), np.abs(p[win]).max())) if win.any() else float("nan"),
            "static_win_deg": float(err[win].mean()) if win.any() else float("nan"),
            "tauc_free_pct": tauc_free, "t_free_s": float(t[i_free] - t[i_lift]),
            "hover_off_m": mean_or_nan(dxy[late]), "rms_xy_m": float(np.sqrt(mean_or_nan(dxy[track] ** 2))),
            "rms_rp_deg": float(np.sqrt(mean_or_nan(((r ** 2 + p ** 2) / 2)[late]))),
            "peak_early_deg": float(max(np.abs(r[early]).max(), np.abs(p[early]).max())),
            "swing_true_rms_deg": float(np.sqrt(mean_or_nan(sw[late] ** 2))),
            "swing_band_deg": float(np.sqrt(mean_or_nan(sw_band[late] ** 2))),
            "tau_att_rms": float(np.sqrt(mean_or_nan(tau_att[late] ** 2))), "tau_c_rms": float(np.sqrt(mean_or_nan(tau_c[late] ** 2))),
            "sat_frac": mean_or_nan(sat[late].astype(float)), "dur_s": float(t[-1]),
            "t_airborne_s": float(t[i0]), "flip": float(np.abs(r).max() > FLIP_DEG or np.abs(p).max() > FLIP_DEG)}


def welch(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(sst.ttest_ind(a, b, equal_var=False).pvalue)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=DEFAULT_DAY)
    ap.add_argument("--from_ts", default=DEFAULT_FROM)
    ap.add_argument("--to_ts", default=DEFAULT_TO)
    ap.add_argument("--save_csv", type=Path, default=None)
    args = ap.parse_args()
    files = sorted(p for p in (LOG_ROOT / args.day).glob("*.csv") if not p.name.endswith("_time.csv")
                   and args.from_ts <= p.stem.split("_")[1] <= args.to_ts)
    rows = []
    for f in files:
        params = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["params"]
        d = pd.read_csv(f)
        d["pos_x_sp_alias"], d["pos_y_sp_alias"] = d["pos_sp_x"], d["pos_sp_y"]
        ecc = (round(float(d["true_lx"].median()), 2), round(float(d["true_ly"].median()), 2))
        m = flight_metrics(d, float(params.get("tau_rol_max_n", 0.8)))
        m.update({"log": f.stem, "arm": arm_of(params, ecc), "ts": f.stem.split("_")[1]})
        rows.append(m)
        print(f"  {f.stem} {m['arm']:42s} static={m['static_deg']:5.1f} "
              f"pk_all={m['peak_all_deg']:5.1f} pk_win={m['peak_win_deg']:5.1f} swing={m['swing_true_rms_deg']:5.1f} dur={m['dur_s']:.0f}{' FLIP' if m['flip'] else ''}", flush=True)
    R = pd.DataFrame(rows)
    if args.save_csv:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        R.to_csv(args.save_csv, index=False)
    arms = sorted(R.arm.unique())
    print("\n=== mean +- std per arm ===")
    print(f"{'arm':44s}{'n':>3s}" + "".join(f"{m[:14]:>17s}" for m in METRICS))
    for a in arms:
        g = R[R.arm == a]
        print(f"{a:44s}{len(g):3d}" + "".join(f"{g[m].mean():9.3f}+-{g[m].std(ddof=1) if len(g) > 1 else float('nan'):<6.3f}" for m in METRICS))
    print("\n=== Welch p-values between arms (same eccentricity only) ===")
    for m in TESTED:
        print(f"[{m}]")
        for a, b in itertools.combinations(arms, 2):
            if a.split("| ecc")[1] != b.split("| ecc")[1]:
                continue
            va, vb = R[R.arm == a][m].to_numpy(), R[R.arm == b][m].to_numpy()
            if np.isfinite(va).sum() > 1 and np.isfinite(vb).sum() > 1:
                print(f"   {a:40s} vs {b:40s} {np.nanmean(va):8.3f} vs {np.nanmean(vb):8.3f}  p = {welch(va, vb):.3g}")


if __name__ == "__main__":
    main()
