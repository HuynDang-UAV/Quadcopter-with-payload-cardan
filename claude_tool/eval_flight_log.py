#!/usr/bin/env python3
"""
eval_flight_log.py  -  grade the TCN on a flight recorded by collect_log.m (matlab_simulink_log/<stamp>.csv).

The log is converted to the Dataset_Simulink_Auto layout (val_* = pay_* , true_* = workspace parameters), then the
training pipeline (preprocess_dataset_v2: QC, filtering, dynamics_torch labels) produces the ground-truth labels
[tau_x, tau_y, alpha, beta, d_alpha, d_beta] (yaw-free). Three predictions are compared with those labels:

  replay : TcnStreamCore started at the first row of each airborne segment (offline quality of the model)
  online : what the node really published during the flight (tcn_* columns of the log, shifted by one row because the
           log row at t holds the output for the message sent at t - 8 ms)
  zero   : tau_comp = 0 (no compensation) - the baseline for "does tau_comp help"

Run (training environment, needs pandas + torch):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe eval_flight_log.py matlab_simulink_log\\<stamp>.csv
        [--deploy_dir tcn_deploy] [--save_csv out.csv] [--win_s 10]
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent   # this script lives in <project>/claude_tool/
sys.path.insert(0, str(PROJECT_DIR / "WSL File"))       # tcn_node.py lives in <project>/WSL File (copied to WSL)
TRAINING_DIR = PROJECT_DIR / "Training"                # preprocess_dataset_v2, dynamics_torch, norm_dataset*, checkpoints*
sys.path.insert(0, str(TRAINING_DIR))                  # import preprocess_dataset_v2 from Training/

import preprocess_dataset_v2 as pp  # noqa: E402
from tcn_node import TcnStreamCore, N_IN  # noqa: E402
from tcn_replay_csv import make_cfg  # noqa: E402
MSG_COLS = ["time", "att_roll", "att_pitch", "att_yaw", "rate_p", "rate_q", "rate_r", "acc_x", "acc_y", "acc_z",
            "sp_roll", "sp_pitch", "tau_x", "tau_y", "tau_z", "u1N", "mp_hat", "true_l"]
assert len(MSG_COLS) == N_IN
RENAME = {"pay_alpha": "val_alpha", "pay_beta": "val_beta", "pay_dalpha": "val_d_alpha", "pay_dbeta": "val_d_beta"}


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--deploy_dir", type=Path, default=PROJECT_DIR / "Deploy" / "tcn_deploy")
    ap.add_argument("--stats", type=Path, default=TRAINING_DIR / "norm_dataset_qc" / "norm_stats.json")
    ap.add_argument("--save_csv", type=Path, default=None)
    ap.add_argument("--win_s", type=float, default=10.0, help="window length of the per-window table [s]")
    args = ap.parse_args()

    raw = pd.read_csv(args.log)
    df = raw.rename(columns=RENAME)
    miss = [c for c in pp.REQUIRED_CSV_COLUMNS if c not in df.columns]
    if miss:
        raise SystemExit(f"log lacks columns required by preprocess_dataset_v2: {miss}")
    # online TCN output for message k sits in log row k+1 (tcn_t_in = time - 1 step); shift it back to align with row k
    online_cols = ["tcn_tau_x", "tcn_tau_y", "tcn_alpha", "tcn_beta", "tcn_dalpha", "tcn_dbeta", "tcn_a_N", "tcn_a_E", "tcn_valid"]
    for c in online_cols:
        df["on_" + c] = df[c].shift(-1)
    lag_rows = np.round((df["time"] - df["tcn_t_in"])[df["tcn_valid"] > 0.5].median() / 0.008)
    print(f"[LOG] {args.log.name} | rows={len(df)} | t=[{df.time.iloc[0]:.2f}, {df.time.iloc[-1]:.2f}] s | "
          f"online output lag = {int(lag_rows)} row(s) (shift applied)")
    print(f"[LOG] mp={df.true_mp.iloc[0]:.3f} kg  L={df.true_l.iloc[0]:.3f} m  lx={df.true_lx.iloc[0]:.3f}  ly={df.true_ly.iloc[0]:.3f}")

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    params = make_cfg(pp.QuadPhysicalParams, stats["physical_params"])
    win_cfg = make_cfg(pp.WindowAndFilterConfig, stats["window_config"])
    qc_cfg = make_cfg(pp.PhysicsQCConfig, stats["physics_qc_config"])
    min_valid_len = max(win_cfg.fast_len, (win_cfg.slow_len - 1) * win_cfg.slow_stride + 1) + win_cfg.horizon + 10

    core = TcnStreamCore(args.deploy_dir)
    h = int(core.cfg["deploy_horizon_steps"])
    counters = collections.defaultdict(int)
    segs = pp.extract_clean_airborne_segments(df, params, win_cfg, qc_cfg, min_valid_len, counters)
    print(f"[SEGMENTS] airborne segments after QC: {len(segs)}  | counters: {dict(counters)}")
    if not segs:
        raise SystemExit("no airborne segment survived QC (check true_l vs altitude: needs -pos_z > L + margin)")

    rows = []
    for si, seg in enumerate(segs):
        pairs = pp.process_single_segment(seg, params, win_cfg, qc_cfg, min_valid_len, torch.device("cpu"), counters)
        msgs = seg[MSG_COLS].to_numpy(dtype=np.float64)
        core.reset()
        feats, preds = [], []
        for k in range(len(msgs)):
            o = core.step(msgs[k])
            feats.append(o["x_raw"])
            preds.append(np.concatenate([o["tau"], o["swing"]]))
        feats, preds = np.asarray(feats), np.asarray(preds)
        for pi, (X_raw, Y_raw, *_r) in enumerate(pairs):
            k0 = int(np.argmin(np.abs(feats - X_raw[0]).max(axis=1)))
            n = len(X_raw)
            fe = float(np.abs(feats[k0:k0 + n] - X_raw).max())
            P = preds[k0:k0 + n]
            S = seg.iloc[k0:k0 + n]
            on = S[["on_tcn_tau_x", "on_tcn_tau_y", "on_tcn_alpha", "on_tcn_beta", "on_tcn_dalpha", "on_tcn_dbeta"]].to_numpy()
            ok = (S["tcn_valid"].to_numpy() > 0.5) & np.isfinite(on).all(axis=1)
            print(f"  seg {si} run {pi}: rows={n} t=[{S.time.iloc[0]:.2f}, {S.time.iloc[-1]:.2f}] feature max|diff|={fe:.1e} "
                  f"online-valid rows={int(ok.sum())}")
            idx = np.arange(n)
            rows.append(pd.DataFrame({
                "t": S.time.to_numpy(), "ok": ok,
                "lab_tau_x": Y_raw[:, 0], "lab_tau_y": Y_raw[:, 1],
                "lab_alpha": Y_raw[:, 2], "lab_beta": Y_raw[:, 3], "lab_dalpha": Y_raw[:, 4], "lab_dbeta": Y_raw[:, 5],
                # tau prediction at row i targets label row i+h  ->  store the label already shifted
                "tgt_tau_x": np.r_[Y_raw[h:, 0], np.full(h, np.nan)], "tgt_tau_y": np.r_[Y_raw[h:, 1], np.full(h, np.nan)],
                "rp_tau_x": P[:, 0], "rp_tau_y": P[:, 1], "rp_alpha": P[:, 2], "rp_beta": P[:, 3], "rp_dalpha": P[:, 4], "rp_dbeta": P[:, 5],
                "on_tau_x": on[:, 0], "on_tau_y": on[:, 1], "on_alpha": on[:, 2], "on_beta": on[:, 3], "on_dalpha": on[:, 4], "on_dbeta": on[:, 5],
                "yaw": S.att_yaw.to_numpy(), "seg": si, "i": idx}))
    R = pd.concat(rows, ignore_index=True)

    deg = 180.0 / math.pi
    print("\n=== SWING (yaw-free labels from preprocess, valid online rows only) ===")
    m = R.ok.to_numpy()
    print(f"{'':10s}{'rms_true':>10s}{'replay':>10s}{'online':>10s}{'corr_rp':>9s}{'corr_on':>9s}   (units: deg or deg/s)")
    for nm in ("alpha", "beta", "dalpha", "dbeta"):
        lab = R["lab_" + nm].to_numpy()[m]
        rp, on = R["rp_" + nm].to_numpy()[m], R["on_" + nm].to_numpy()[m]
        print(f"{nm:10s}{rmse(lab) * deg:10.2f}{rmse(rp - lab) * deg:10.2f}{rmse(on - lab) * deg:10.2f}"
              f"{corr(rp, lab):9.3f}{corr(on, lab):9.3f}")

    print(f"\n=== TAU_COMP at deployment horizon h={h} steps ({h * 8} ms) vs label tau[t+h] ===")
    mt = m & np.isfinite(R.tgt_tau_x.to_numpy())
    for ax in ("x", "y"):
        tg = R["tgt_tau_" + ax].to_numpy()[mt]
        rp, on = R["rp_tau_" + ax].to_numpy()[mt], R["on_tau_" + ax].to_numpy()[mt]
        z = rmse(tg)
        print(f"tau_{ax}: label rms={z:.4f} N.m | zero-baseline err={z:.4f} | replay err={rmse(rp - tg):.4f} "
              f"({100 * (1 - rmse(rp - tg) / z):+.1f}%) | online err={rmse(on - tg):.4f} ({100 * (1 - rmse(on - tg) / z):+.1f}%) "
              f"| corr replay={corr(rp, tg):.3f} online={corr(on, tg):.3f}")
    tg = np.r_[R.tgt_tau_x.to_numpy()[mt], R.tgt_tau_y.to_numpy()[mt]]
    on = np.r_[R.on_tau_x.to_numpy()[mt], R.on_tau_y.to_numpy()[mt]]
    rp = np.r_[R.rp_tau_x.to_numpy()[mt], R.rp_tau_y.to_numpy()[mt]]
    print(f"both axes: zero {rmse(tg):.4f} | replay {rmse(rp - tg):.4f} ({100 * (1 - rmse(rp - tg) / rmse(tg)):+.1f}%) | "
          f"online {rmse(on - tg):.4f} ({100 * (1 - rmse(on - tg) / rmse(tg)):+.1f}%)")
    print("(online includes the safety envelope: 2 s fade-in, slew limit 12 N.m/s, clip 1.25 N.m)")

    print(f"\n=== per {args.win_s:g} s window (online, valid rows) ===")
    print(f"{'window':>9s} {'|a| rms':>8s} {'a err':>7s} {'|b| rms':>8s} {'b err':>7s} {'tau rms':>8s} {'tau err':>8s} {'gain%':>7s} {'yaw':>6s}")
    t0 = float(R.t.min())
    while t0 < R.t.max():
        w = (R.t.to_numpy() >= t0) & (R.t.to_numpy() < t0 + args.win_s) & mt
        if w.sum() > 25:
            ta = np.r_[R.tgt_tau_x.to_numpy()[w], R.tgt_tau_y.to_numpy()[w]]
            oa = np.r_[R.on_tau_x.to_numpy()[w], R.on_tau_y.to_numpy()[w]]
            print(f"{t0:4.0f}-{t0 + args.win_s:<4.0f} {rmse(R.lab_alpha.to_numpy()[w]) * deg:7.2f}° "
                  f"{rmse(R.on_alpha.to_numpy()[w] - R.lab_alpha.to_numpy()[w]) * deg:6.2f}° "
                  f"{rmse(R.lab_beta.to_numpy()[w]) * deg:7.2f}° {rmse(R.on_beta.to_numpy()[w] - R.lab_beta.to_numpy()[w]) * deg:6.2f}° "
                  f"{rmse(ta):8.4f} {rmse(oa - ta):8.4f} {100 * (1 - rmse(oa - ta) / max(rmse(ta), 1e-12)):7.1f} "
                  f"{R.yaw.to_numpy()[w].mean():6.2f}")
        t0 += args.win_s

    if args.save_csv is not None:
        R.to_csv(args.save_csv, index=False)
        print(f"\nwrote {args.save_csv}")


if __name__ == "__main__":
    main()
