#!/usr/bin/env python3
"""
model_comparison_report.py - per-condition statistics of hand-flown logs (B0 and tcn_model_select 1..4).

Condition of a log = B0 when tcn_comp_cfg(1) == 0, else its params.tcn_model_select (the JSON written by collect_log.m).
Per log (core flight = altitude >= CORE_ALT_FRAC x median altitude; "late" = CORE_LATE_FROM_S after take-off):
  static attitude error  mean |sp - att| (roll/pitch vector)      [deg]   primary, independent of the time scale k
  attitude RMS           roll/pitch RMS                             [deg]
  early peak             max |roll|,|pitch| in the first EARLY_S    [deg]
  swing RMS (true)       from pay_alpha / pay_beta of the log      [deg]
  swing error (online)   tcn_alpha/beta vs preprocess labels       [deg]   (needs QC-passing airborne segments)
  tau error (online)     tcn_tau vs label tau at the deploy horizon [N.m]
  k                      time-scale mismatch from the velocity (time_scale_report convention)
Then mean +- std per condition and Welch t-tests (two-sided) of every condition against B0 and pairwise.

Run from the project root (training environment, needs pandas, scipy, torch):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\model_comparison_report.py --day 20261213 --from_ts 0004
        [--to_ts 2359] [--lx -0.04 --ly 0.04] [--save_csv claude_tool\\compare_out\\models_20261213.csv] [--no_labels]
"""
import argparse
import collections
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

# ----------------------------------------------------------------------------- PARAMETERS
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_ROOT = PROJECT_DIR / "matlab_simulink_log"
STATS_JSON = PROJECT_DIR / "Training" / "norm_dataset_v3" / "norm_stats.json"
FEATURE_BUNDLE = PROJECT_DIR / "Deploy" / "tcn_deploy_v3"      # only used to rebuild the input features that locate the label rows
CORE_ALT_FRAC = 0.85
CORE_LATE_FROM_S = 40.0
EARLY_S = 30.0
LABEL_SKIP_S = 5.0                                  # ignore the first seconds of an airborne segment (cold start)
CONDITION_NAMES = {0: "B0", 1: "1 tcn_v2", 2: "2 tcn_v2d", 3: "3 tcn_v3", 4: "4 gru_v1", 5: "5 tcn_v2_fast", 6: "6 tcn_v3a", 7: "7 tcn_v3a_fast"}
DEFAULT_DAY, DEFAULT_FROM, DEFAULT_TO = "20261213", "0000", "2359"
ECC_TOL_M = 0.005                                   # |median true_lx/ly - requested| below this counts as the same eccentricity
RENAME = {"pay_alpha": "val_alpha", "pay_beta": "val_beta", "pay_dalpha": "val_d_alpha", "pay_dbeta": "val_d_beta"}
SHIFT_COLS = ["tcn_tau_x", "tcn_tau_y", "tcn_alpha", "tcn_beta", "tcn_valid"]
METRICS = ["static_deg", "rms_rp_deg", "peak_early_deg", "swing_true_rms_deg", "swing_err_deg", "tau_err_nm", "tau_rms_nm", "k"]
# -----------------------------------------------------------------------------

sys.path.insert(0, str(PROJECT_DIR / "WSL File"))
sys.path.insert(0, str(PROJECT_DIR / "Training"))
sys.path.insert(0, str(PROJECT_DIR / "claude_tool"))


def condition_of(params: dict) -> int:
    cfg = params.get("tcn_comp_cfg") or [1]
    return 0 if float(cfg[0]) < 0.5 else int(params.get("tcn_model_select") or 1)


def k_of(d: pd.DataFrame) -> float:
    """PX4 s / Simulink s: position changes by v per PX4 second, so |dpos/dt_sim| = k |vel| (median over moving rows)."""
    t = d["time"].to_numpy()
    dp = np.hypot(np.gradient(d["pos_x"].to_numpy(), t), np.gradient(d["pos_y"].to_numpy(), t))
    sp = np.hypot(d["vel_x"].to_numpy(), d["vel_y"].to_numpy())
    m = sp > 0.5
    return float(np.median(dp[m] / sp[m])) if m.any() else float("nan")


def flight_metrics(d: pd.DataFrame) -> dict:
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
    r, p = np.degrees(d["att_roll"].to_numpy()), np.degrees(d["att_pitch"].to_numpy())
    sr, sp = np.degrees(d["sp_roll"].to_numpy()), np.degrees(d["sp_pitch"].to_numpy())
    sw = np.degrees(np.hypot(d["pay_alpha"].to_numpy(), d["pay_beta"].to_numpy()))
    tau_rms = np.sqrt((d["tcn_tau_x"] ** 2 + d["tcn_tau_y"] ** 2).to_numpy()[late].mean())
    return {"static_deg": float(np.hypot(sr - r, sp - p)[late].mean()),
            "rms_rp_deg": float(np.sqrt(((r ** 2 + p ** 2) / 2)[late].mean())),
            "peak_early_deg": float(max(np.abs(r[early]).max(), np.abs(p[early]).max())),
            "swing_true_rms_deg": float(np.sqrt((sw[late] ** 2).mean())),
            "tau_rms_nm": float(tau_rms), "k": k_of(d.iloc[i0:i1])}


def label_metrics(d_raw: pd.DataFrame, ctx: dict) -> dict:
    """Online swing / tau error against the physics labels of the preprocess pipeline (late part of the flight)."""
    import torch
    pp, core, make_cfg = ctx["pp"], ctx["core"], ctx["make_cfg"]
    msg_cols, vel_cols = ctx["msg_cols"], ctx["vel_cols"]
    df = d_raw.rename(columns=RENAME)
    for c in SHIFT_COLS:
        df["on_" + c] = df[c].shift(-1)
    cnt = collections.defaultdict(int)
    segs = pp.extract_clean_airborne_segments(df, ctx["params"], ctx["win"], ctx["qc"], ctx["mvl"], cnt)
    h = ctx["h"]
    sw_se, tau_se, n_tot = 0.0, 0.0, 0
    for seg in segs:
        pairs = pp.process_single_segment(seg, ctx["params"], ctx["win"], ctx["qc"], ctx["mvl"], torch.device("cpu"), cnt)
        msgs, vel = seg[msg_cols].to_numpy(float), seg[vel_cols].to_numpy(float)
        core.reset()
        feats = np.array([core.step(msgs[k], vel[k])["x_raw"] for k in range(len(msgs))])
        for X, Y, *_ in pairs:
            k0 = int(np.argmin(np.abs(feats - X[0]).max(axis=1)))
            n = len(X)
            S = seg.iloc[k0:k0 + n]
            on = S[["on_tcn_tau_x", "on_tcn_tau_y", "on_tcn_alpha", "on_tcn_beta"]].to_numpy()
            t = S["time"].to_numpy() - S["time"].iloc[0]
            tg = np.full((n, 2), np.nan)
            tg[:n - h] = Y[h:, :2]
            ok = (S["tcn_valid"].to_numpy() > 0.5) & np.isfinite(on).all(1) & np.isfinite(tg).all(1) & (t > CORE_LATE_FROM_S)
            if ok.any():
                sw_se += float(((on[:, 2:4] - Y[:, 2:4])[ok] ** 2).sum())
                tau_se += float(((on[:, :2] - tg)[ok] ** 2).sum())
                n_tot += int(ok.sum())
    if n_tot == 0:
        return {"swing_err_deg": float("nan"), "tau_err_nm": float("nan")}
    return {"swing_err_deg": math.degrees(math.sqrt(sw_se / (2 * n_tot))), "tau_err_nm": math.sqrt(tau_se / (2 * n_tot))}


def build_label_context() -> dict:
    import preprocess_dataset_v3 as pp
    from tcn_node_v3 import TcnStreamCoreV3
    from tcn_replay_csv_v3 import make_cfg, MSG_COLUMNS, VEL_COLUMNS
    st = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    win = make_cfg(pp.WindowAndFilterConfig, st["window_config"])
    core = TcnStreamCoreV3(FEATURE_BUNDLE)
    return {"pp": pp, "core": core, "make_cfg": make_cfg, "msg_cols": MSG_COLUMNS, "vel_cols": VEL_COLUMNS,
            "params": make_cfg(pp.QuadPhysicalParams, st["physical_params"]), "win": win,
            "qc": make_cfg(pp.PhysicsQCConfig, st["physics_qc_config"]), "h": int(core.cfg["deploy_horizon_steps"]),
            "mvl": max(win.fast_len, (win.slow_len - 1) * win.slow_stride + 1) + win.horizon + 10}


def welch(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(sst.ttest_ind(a, b, equal_var=False).pvalue)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=DEFAULT_DAY)
    ap.add_argument("--from_ts", default=DEFAULT_FROM, help="HHMM, first log to include")
    ap.add_argument("--to_ts", default=DEFAULT_TO)
    ap.add_argument("--save_csv", type=Path, default=None)
    ap.add_argument("--lx", type=float, default=None, help="keep only logs with this hook offset lx [m] (needs --ly)")
    ap.add_argument("--ly", type=float, default=None)
    ap.add_argument("--no_labels", action="store_true", help="skip the label based columns (faster)")
    args = ap.parse_args()

    files = sorted(p for p in (LOG_ROOT / args.day).glob("*.csv") if not p.name.endswith("_time.csv")
                   and args.from_ts <= p.stem.split("_")[1] <= args.to_ts)
    ctx = None if args.no_labels else build_label_context()
    rows = []
    for f in files:
        params = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["params"]
        d = pd.read_csv(f)
        if args.lx is not None and args.ly is not None and (
                abs(float(d["true_lx"].median()) - args.lx) > ECC_TOL_M or abs(float(d["true_ly"].median()) - args.ly) > ECC_TOL_M):
            continue
        cond = condition_of(params)
        m = flight_metrics(d)
        m.update(label_metrics(d, ctx) if (ctx and cond > 0) else {"swing_err_deg": float("nan"), "tau_err_nm": float("nan")})
        m.update({"log": f.stem, "cond": cond, "lx": float(d["true_lx"].median()), "ly": float(d["true_ly"].median())})
        rows.append(m)
        print(f"  {f.stem} cond={CONDITION_NAMES[cond]:10s} lx={m['lx']:.3f} ly={m['ly']:.3f} k={m['k']:.2f} static={m['static_deg']:.1f} deg", flush=True)
    R = pd.DataFrame(rows)
    if R.empty:
        raise SystemExit("no logs selected")
    if args.save_csv:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        R.to_csv(args.save_csv, index=False)

    print(f"\n=== {len(R)} logs, lx/ly set {sorted(set(zip(R.lx.round(3), R.ly.round(3))))} ===")
    print("n per condition:", {CONDITION_NAMES[c]: int((R.cond == c).sum()) for c in sorted(R.cond.unique())})
    print("\n=== mean +- std per condition ===")
    hdr = f"{'condition':12s}{'n':>3s}" + "".join(f"{m[:16]:>20s}" for m in METRICS)
    print(hdr)
    for c in sorted(R.cond.unique()):
        g = R[R.cond == c]
        print(f"{CONDITION_NAMES[c]:12s}{len(g):3d}" + "".join(
            f"{g[m].mean():12.3f}+-{g[m].std(ddof=1) if len(g) > 1 else float('nan'):<6.3f}" for m in METRICS))
    print("\n=== Welch p-values (two-sided) ===")
    conds = sorted(R.cond.unique())
    for m in ("static_deg", "rms_rp_deg", "peak_early_deg", "swing_true_rms_deg", "tau_err_nm", "swing_err_deg"):
        print(f"[{m}]")
        for a, b in itertools.combinations(conds, 2):
            va, vb = R[R.cond == a][m].to_numpy(), R[R.cond == b][m].to_numpy()
            if np.isfinite(va).sum() > 1 and np.isfinite(vb).sum() > 1:
                print(f"   {CONDITION_NAMES[a]:10s} vs {CONDITION_NAMES[b]:10s} mean {np.nanmean(va):8.3f} vs {np.nanmean(vb):8.3f}  p = {welch(va, vb):.3g}")
    print("\n=== k per condition (time-scale mismatch; k_ts = 1.6) ===")
    for c in conds:
        print(f"  {CONDITION_NAMES[c]:10s} k = {R[R.cond == c].k.round(2).tolist()}")


if __name__ == "__main__":
    main()
