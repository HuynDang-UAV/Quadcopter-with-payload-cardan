#!/usr/bin/env python3
"""
tcn_replay_csv_v3.py  -  offline check of tcn_node_v3's model core against the V3 training pipeline, using a recorded CSV.

For one Dataset_Simulink_Auto* CSV it
  1. builds the same 18-element messages Simulink publishes on /simulink/tcn_in (L = true_l) and the /simulink/vel sample
     (vel_x, vel_y, vel_z columns),
  2. feeds them one by one through TcnStreamCoreV3 (the exact code tcn_node_v3.py runs),
  3. compares with preprocess_dataset_v3.process_single_segment (the training reference):
       - feature error  : max |X_node - X_preprocess| over all channels   (must be ~1e-9; > 1e-6 = feature builder mismatch)
       - swing error    : RMSE of [alpha, beta] (yaw-free) vs the dataset labels, overall and per horizontal-speed bin
       - tau error      : RMSE of tau_comp at the deployment horizon vs label Y[t+h], reduction vs predicting 0,
                          plain and after the sigma / OOD gate
       - gate           : mean gain and fraction of ticks with gain < 0.5

Run from the project root with the training environment (needs pandas + torch for preprocess_dataset_v3):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\tcn_replay_csv_v3.py <file.csv>
        [--deploy_dir tcn_deploy_v3] [--stats Training\\norm_dataset_v3\\norm_stats.json]
"""
import argparse
import collections
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "WSL File"))
TRAINING_DIR = PROJECT_DIR / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import preprocess_dataset_v3 as pp  # noqa: E402
from tcn_node_v3 import TcnStreamCoreV3, N_IN  # noqa: E402

# PARAMETERS ---------------------------------------------------------------------------------------------
DEPLOY_DIR_DEFAULT = PROJECT_DIR / "Deploy" / "tcn_deploy_v3"
STATS_DEFAULT = TRAINING_DIR / "norm_dataset_v3" / "norm_stats.json"
DEFAULT_CSV_DIR = PROJECT_DIR / "Dataset_Simulink_Auto_V2" / "ob_type_01"
STEADY_FROM_DEFAULT = 700
SPEED_BIN_EDGES_MS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
SPEED_BIN_MIN_ROWS = 200
MSG_COLUMNS = ["time", "att_roll", "att_pitch", "att_yaw", "rate_p", "rate_q", "rate_r", "acc_x", "acc_y", "acc_z",
               "sp_roll", "sp_pitch", "tau_x", "tau_y", "tau_z", "u1N", "mp_hat", "true_l"]
VEL_COLUMNS = ["vel_x", "vel_y", "vel_z"]
# --------------------------------------------------------------------------------------------------------


def make_cfg(cls, src: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in src.items() if k in names})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", type=Path, default=None)
    ap.add_argument("--deploy_dir", type=Path, default=DEPLOY_DIR_DEFAULT)
    ap.add_argument("--stats", type=Path, default=STATS_DEFAULT)
    ap.add_argument("--steady_from", type=int, default=STEADY_FROM_DEFAULT)
    args = ap.parse_args()
    assert len(MSG_COLUMNS) == N_IN

    csv_path = args.csv or sorted(DEFAULT_CSV_DIR.glob("*.csv"))[0]
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    params = make_cfg(pp.QuadPhysicalParams, stats["physical_params"])
    win_cfg = make_cfg(pp.WindowAndFilterConfig, stats["window_config"])
    qc_cfg = make_cfg(pp.PhysicsQCConfig, stats["physics_qc_config"])
    min_valid_len = max(win_cfg.fast_len, (win_cfg.slow_len - 1) * win_cfg.slow_stride + 1) + win_cfg.horizon + 10

    core = TcnStreamCoreV3(args.deploy_dir)
    use_vel = any(n.startswith("v_psi_") for n in core.names)
    pp.INPUT_FEATURE_NAMES = list(core.names)
    h = int(core.cfg["deploy_horizon_steps"])
    df = pd.read_csv(csv_path)
    print(f"[FILE] {csv_path.name} | rows={len(df)} | features={len(core.names)} | deploy horizon={h} | epoch={core.cfg['checkpoint_epoch']}")

    counters = collections.defaultdict(int)
    segs = pp.extract_clean_airborne_segments(df, params, win_cfg, qc_cfg, min_valid_len, counters)
    print(f"[SEGMENTS] airborne segments after QC: {len(segs)}")
    acc = dict(feat=0.0, n=0, se_sw=np.zeros(2), n_tau=0, se_tau=0.0, se_gated=0.0, se_zero=0.0, gate_sum=0.0, gate_low=0)
    steady = dict(n=0, se_sw=np.zeros(2))
    spd_all, esw_all = [], []

    for si, seg in enumerate(segs):
        pairs = pp.process_single_segment(seg, params, win_cfg, qc_cfg, min_valid_len, torch.device("cpu"), counters,
                                          use_velocity_features=use_vel)
        msgs = seg[MSG_COLUMNS].to_numpy(dtype=np.float64)
        vels = seg[VEL_COLUMNS].to_numpy(dtype=np.float64)
        core.reset()
        feats, preds, gates = [], [], []
        for k in range(len(msgs)):
            o = core.step(msgs[k], vels[k])
            feats.append(o["x_raw"])
            preds.append(np.concatenate([o["tau"], o["swing"]]))
            gates.append(o["gate"])
        feats, preds, gates = np.asarray(feats), np.asarray(preds), np.asarray(gates)
        for pi, (X_raw, Y_raw, *_rest) in enumerate(pairs):
            k0 = int(np.argmin(np.abs(feats - X_raw[0]).max(axis=1)))
            n = len(X_raw)
            fe = float(np.abs(feats[k0:k0 + n] - X_raw).max())
            P, G = preds[k0:k0 + n], gates[k0:k0 + n]
            sw_err = P[:, 2:4] - Y_raw[:, 2:4]
            n_t = n - h
            tau_err = P[:n_t, 0:2] - Y_raw[h:h + n_t, 0:2]
            gated_err = G[:n_t, None] * P[:n_t, 0:2] - Y_raw[h:h + n_t, 0:2]
            acc["feat"] = max(acc["feat"], fe)
            acc["n"] += n
            acc["se_sw"] += (sw_err ** 2).sum(axis=0)
            acc["n_tau"] += n_t
            acc["se_tau"] += float((tau_err ** 2).sum())
            acc["se_gated"] += float((gated_err ** 2).sum())
            acc["se_zero"] += float((Y_raw[h:h + n_t, 0:2] ** 2).sum())
            acc["gate_sum"] += float(G.sum())
            acc["gate_low"] += int((G < 0.5).sum())
            st = slice(min(args.steady_from, n), n)
            steady["n"] += n - st.start
            steady["se_sw"] += (sw_err[st] ** 2).sum(axis=0)
            vsl = vels[k0:k0 + n]
            spd_all.append(np.hypot(vsl[:, 0], vsl[:, 1]))
            esw_all.append(sw_err)
            print(f"  seg {si} run {pi}: rows={n} start_in_seg={k0} | feature max|diff|={fe:.2e} | "
                  f"swing RMSE a/b = {np.degrees(np.sqrt((sw_err ** 2).mean(axis=0))).round(2)} deg")

    if acc["n"] == 0:
        print("[RESULT] no clean runs in this file (rejected by QC); pick another CSV.")
        return
    rm = np.degrees(np.sqrt(acc["se_sw"] / acc["n"]))
    rm_s = np.degrees(np.sqrt(steady["se_sw"] / max(steady["n"], 1)))
    rt = math.sqrt(acc["se_tau"] / (2 * acc["n_tau"]))
    rg = math.sqrt(acc["se_gated"] / (2 * acc["n_tau"]))
    rz = math.sqrt(acc["se_zero"] / (2 * acc["n_tau"]))
    print("[RESULT]")
    print(f"  feature max|diff| vs preprocess : {acc['feat']:.2e}   (expect < 1e-6; larger = feature builder mismatch)")
    print(f"  swing RMSE alpha/beta (all rows): {rm.round(3)} deg | steady (rows >= {args.steady_from}): {rm_s.round(3)} deg")
    print(f"  tau_comp RMSE @h={h}: plain {rt:.4f} | gated {rg:.4f} | zero-baseline {rz:.4f} N.m "
          f"-> reduction plain {100 * (1 - rt / max(rz, 1e-12)):.1f}% / gated {100 * (1 - rg / max(rz, 1e-12)):.1f}%")
    print(f"  gate: mean gain {acc['gate_sum'] / acc['n']:.3f} | gain<0.5 on {100 * acc['gate_low'] / acc['n']:.2f}% of ticks")
    spd, esw = np.concatenate(spd_all), np.concatenate(esw_all)
    print("  swing RMSE (alpha/beta) by horizontal speed:")
    for lo, hi in zip(SPEED_BIN_EDGES_MS[:-1], SPEED_BIN_EDGES_MS[1:]):
        m = (spd >= lo) & (spd < hi)
        if int(m.sum()) >= SPEED_BIN_MIN_ROWS:
            r = np.degrees(np.sqrt((esw[m] ** 2).mean(axis=0)))
            print(f"    {lo:3.1f}-{hi:3.1f} m/s  n={int(m.sum()):6d}  alpha {r[0]:5.2f}  beta {r[1]:5.2f} deg")


if __name__ == "__main__":
    main()
