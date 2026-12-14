#!/usr/bin/env python3
"""
takeoff_report.py - how fast does the compensation arrive at take-off? (hypothesis H6, fast start-up experiment)

Per log (times in Simulink seconds, measured from lift-off = first row with altitude > LIFT_ALT_M):
  t_payload      first row with altitude > L + PAYLOAD_FREE_MARGIN_M  (rod upright, payload hangs free)
  tauc_at_free   |tau_c| (1 s moving average) at t_payload as % of the steady value (median over STEADY_FROM_S..STEADY_TO_S)
  t50, t80       time from lift-off until the smoothed |tau_c| reaches 50 / 80 % of the steady value (NaN when the steady value
                 is below MIN_STEADY_NM, e.g. B0 or a concentric load)
  peak_rp_win    max |roll|,|pitch| in the WINDOW_S seconds after t_payload [deg]
  static_win     mean |sp - att| (roll/pitch vector) in the same window [deg]
  flip           roll or pitch beyond FLIP_DEG at any time
Condition = B0 when tcn_comp_cfg(1) == 0 else params.tcn_model_select, plus the gate ramp tcn_comp_cfg(3) (the arms of H6 differ in it).
Mean +- std per (condition, ramp) and Welch p-values against --ref.

Run from the project root (training environment, needs pandas + scipy):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\takeoff_report.py --day 20261214 --from_ts 0000 [--lx -0.04 --ly 0.04]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst
from scipy.ndimage import uniform_filter1d

# ----------------------------------------------------------------------------- PARAMETERS
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_ROOT = PROJECT_DIR / "matlab_simulink_log"
LIFT_ALT_M = 0.3
PAYLOAD_FREE_MARGIN_M = 0.3
SMOOTH_S = 1.0
STEADY_FROM_S, STEADY_TO_S = 40.0, 80.0           # relative to lift-off
MIN_STEADY_NM = 0.05
WINDOW_S = 10.0
FLIP_DEG = 60.0
ECC_TOL_M = 0.005
CONDITION_NAMES = {0: "B0", 1: "1 tcn_v2", 2: "2 tcn_v2d", 3: "3 tcn_v3", 4: "4 gru_v1", 5: "5 tcn_v2_fast", 6: "6 tcn_v3a", 7: "7 tcn_v3a_fast"}
DEFAULT_DAY, DEFAULT_FROM, DEFAULT_TO, DEFAULT_REF = "20261213", "0000", "2359", 1
METRICS = ["t_payload", "tauc_at_free_pct", "t50", "t80", "peak_rp_win", "static_win", "flip"]
# -----------------------------------------------------------------------------


def log_metrics(d: pd.DataFrame) -> dict:
    t = d["time"].to_numpy() - d["time"].iloc[0]
    dt = float(np.median(np.diff(t)))
    z = -d["pos_z"].to_numpy()
    L = float(d["true_l"].median())
    i_lift = int(np.argmax(z > LIFT_ALT_M))
    free = z > L + PAYLOAD_FREE_MARGIN_M
    i_free = int(np.argmax(free)) if free.any() else i_lift
    tc = np.hypot(d["tau_c_x"].to_numpy(), d["tau_c_y"].to_numpy())
    sm = uniform_filter1d(tc, max(1, int(SMOOTH_S / dt)))
    steady_win = (t >= t[i_lift] + STEADY_FROM_S) & (t < t[i_lift] + STEADY_TO_S)
    ss = float(np.median(tc[steady_win])) if steady_win.any() else float("nan")
    ok = np.isfinite(ss) and ss > MIN_STEADY_NM

    def reach(frac: float) -> float:
        idx = np.where((sm >= frac * ss) & (np.arange(len(t)) >= i_lift))[0]
        return float(t[idx[0]] - t[i_lift]) if (ok and len(idx)) else float("nan")

    r, p = np.degrees(d["att_roll"].to_numpy()), np.degrees(d["att_pitch"].to_numpy())
    err = np.hypot(np.degrees(d["sp_roll"].to_numpy()) - r, np.degrees(d["sp_pitch"].to_numpy()) - p)
    w = (t >= t[i_free]) & (t < t[i_free] + WINDOW_S)
    return {"t_payload": float(t[i_free] - t[i_lift]),
            "tauc_at_free_pct": float(100.0 * sm[i_free] / ss) if ok else float("nan"),
            "t50": reach(0.5), "t80": reach(0.8),
            "peak_rp_win": float(max(np.abs(r[w]).max(), np.abs(p[w]).max())) if w.any() else float("nan"),
            "static_win": float(err[w].mean()) if w.any() else float("nan"),
            "flip": float(bool((np.abs(r) > FLIP_DEG).any() or (np.abs(p) > FLIP_DEG).any())),
            "steady_nm": ss}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=DEFAULT_DAY)
    ap.add_argument("--from_ts", default=DEFAULT_FROM)
    ap.add_argument("--to_ts", default=DEFAULT_TO)
    ap.add_argument("--lx", type=float, default=None)
    ap.add_argument("--ly", type=float, default=None)
    ap.add_argument("--ref", type=int, default=DEFAULT_REF, help="condition code used as reference for the p-values")
    ap.add_argument("--save_csv", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    for f in sorted(p for p in (LOG_ROOT / args.day).glob("*.csv") if not p.name.endswith("_time.csv")
                    and args.from_ts <= p.stem.split("_")[1] <= args.to_ts):
        params = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["params"]
        d = pd.read_csv(f)
        if args.lx is not None and args.ly is not None and (
                abs(float(d["true_lx"].median()) - args.lx) > ECC_TOL_M or abs(float(d["true_ly"].median()) - args.ly) > ECC_TOL_M):
            continue
        cfg = params["tcn_comp_cfg"]
        cond = 0 if float(cfg[0]) < 0.5 else int(params.get("tcn_model_select") or 1)
        m = log_metrics(d)
        m.update({"log": f.stem, "cond": cond, "ramp_s": float(cfg[2])})
        rows.append(m)
    R = pd.DataFrame(rows)
    if R.empty:
        raise SystemExit("no logs selected")
    if args.save_csv:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        R.to_csv(args.save_csv, index=False)
    R["arm"] = [f"{CONDITION_NAMES[c]} ramp {r:g}s" if c else "B0" for c, r in zip(R.cond, R.ramp_s)]
    print(f"{len(R)} logs | arms: {R.arm.value_counts().to_dict()}\n")
    print(f"{'arm':26s}{'n':>3s}" + "".join(f"{m:>18s}" for m in METRICS))
    for arm, g in R.groupby("arm"):
        print(f"{arm:26s}{len(g):3d}" + "".join(f"{g[m].mean():11.2f}+-{g[m].std(ddof=1) if len(g) > 1 else float('nan'):<5.2f}" for m in METRICS))
    ref = R[(R.cond == args.ref)]
    if not ref.empty:
        ref_arm = ref.arm.iloc[0]
        print(f"\nWelch p-values against the reference arm '{ref_arm}' (two-sided; NaN when an arm has < 2 finite values):")
        for arm, g in R.groupby("arm"):
            if arm == ref_arm:
                continue
            line = [f"{m}: {sst.ttest_ind(g[m].dropna(), R[R.arm == ref_arm][m].dropna(), equal_var=False).pvalue:.3g}"
                    if g[m].notna().sum() > 1 and R[R.arm == ref_arm][m].notna().sum() > 1 else f"{m}: nan" for m in METRICS[:-1]]
            print(f"  {arm:26s} " + " | ".join(line))


if __name__ == "__main__":
    main()
