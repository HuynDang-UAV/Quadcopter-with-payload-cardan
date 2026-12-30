#!/usr/bin/env python3
"""
tcn_replay_csv.py  -  offline check of tcn_node's model core against the training pipeline, using a recorded CSV.

For one Dataset_Simulink_Auto CSV it
  1. builds the same 18-element messages Simulink publishes on /simulink/tcn_in (L = true_l column),
  2. feeds them one by one through TcnStreamCore (the exact code tcn_node.py runs) starting at each airborne segment,
  3. compares with preprocess_dataset_v2.process_single_segment (the training reference):
       - feature error: max |X_node - X_preprocess| over the 19 raw features   (must be ~1e-9)
       - swing error  : RMSE of the predicted [alpha, beta] (yaw-free) vs the dataset labels
       - tau error    : RMSE of tau_comp at the deployment horizon vs label Y[t+h], and the reduction vs predicting 0
  4. optionally writes the per-tick predictions to a CSV.

Run on Windows with the training environment (needs pandas, torch for preprocess_dataset_v2):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe tcn_replay_csv.py <file.csv> [--deploy_dir tcn_deploy]
Without a file argument it picks the first CSV of Dataset_Simulink_Auto/ob_type_01.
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

PROJECT_DIR = Path(__file__).resolve().parent.parent   # this script lives in <project>/claude_tool/
sys.path.insert(0, str(PROJECT_DIR / "WSL File"))       # tcn_node.py lives in <project>/WSL File (copied to WSL)
TRAINING_DIR = PROJECT_DIR / "Training"                # preprocess_dataset_v2, dynamics_torch, norm_dataset*, checkpoints*
sys.path.insert(0, str(TRAINING_DIR))                  # import preprocess_dataset_v2 from Training/

import preprocess_dataset_v2 as pp  # noqa: E402
from tcn_node import TcnStreamCore, N_IN  # noqa: E402


def make_cfg(cls, src: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in src.items() if k in names})


def csv_to_messages(df: pd.DataFrame) -> np.ndarray:
    cols = ["time", "att_roll", "att_pitch", "att_yaw", "rate_p", "rate_q", "rate_r", "acc_x", "acc_y", "acc_z",
            "sp_roll", "sp_pitch", "tau_x", "tau_y", "tau_z", "u1N", "mp_hat", "true_l"]
    assert len(cols) == N_IN
    return df[cols].to_numpy(dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", type=Path, default=None)
    ap.add_argument("--deploy_dir", type=Path, default=PROJECT_DIR / "Deploy" / "tcn_deploy")
    ap.add_argument("--stats", type=Path, default=TRAINING_DIR / "norm_dataset_qc" / "norm_stats.json")
    ap.add_argument("--save_csv", type=Path, default=None)
    ap.add_argument("--steady_from", type=int, default=700, help="rows >= this index inside a segment count as 'steady' (full window)")
    args = ap.parse_args()

    csv_path = args.csv
    if csv_path is None:
        csv_path = sorted((PROJECT_DIR / "Dataset_Simulink_Auto" / "ob_type_01").glob("*.csv"))[0]
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    params = make_cfg(pp.QuadPhysicalParams, stats["physical_params"])
    win_cfg = make_cfg(pp.WindowAndFilterConfig, stats["window_config"])
    qc_cfg = make_cfg(pp.PhysicsQCConfig, stats["physics_qc_config"])
    min_valid_len = max(win_cfg.fast_len, (win_cfg.slow_len - 1) * win_cfg.slow_stride + 1) + win_cfg.horizon + 10
    trim = win_cfg.post_filter_trim

    core = TcnStreamCore(args.deploy_dir)
    h = int(core.cfg["deploy_horizon_steps"])
    df = pd.read_csv(csv_path)
    print(f"[FILE] {csv_path.name} | rows={len(df)} | deploy horizon={h} steps | epoch={core.cfg['checkpoint_epoch']}")

    counters = collections.defaultdict(int)
    segs = pp.extract_clean_airborne_segments(df, params, win_cfg, qc_cfg, min_valid_len, counters)
    print(f"[SEGMENTS] airborne segments after QC: {len(segs)}")
    rows_out = []
    tot = dict(feat=0.0, n_sw=0, se_sw=np.zeros(2), n_tau=0, se_tau=0.0, se_zero=0.0)
    steady = dict(n_sw=0, se_sw=np.zeros(2))

    for si, seg in enumerate(segs):
        pairs = pp.process_single_segment(seg, params, win_cfg, qc_cfg, min_valid_len, torch.device("cpu"), counters)
        msgs = csv_to_messages(seg)
        core.reset()
        feats, preds = [], []
        for k in range(len(msgs)):
            o = core.step(msgs[k])
            feats.append(o["x_raw"])
            preds.append(np.concatenate([o["tau"], o["swing"], o["a_psi"], o["a_ned"]]))
        feats, preds = np.asarray(feats), np.asarray(preds)
        for pi, (X_raw, Y_raw, *_rest) in enumerate(pairs):
            # locate this clean run inside the segment by its first feature row
            k0 = int(np.argmin(np.abs(feats - X_raw[0]).max(axis=1)))
            n = len(X_raw)
            fe = float(np.abs(feats[k0:k0 + n] - X_raw).max())
            P = preds[k0:k0 + n]
            sw_err = P[:, 2:4] - Y_raw[:, 2:4]  # predicted [alpha, beta] (columns 2:4 of P) vs labels
            n_t = n - h
            tau_err = P[:n_t, 0:2] - Y_raw[h:h + n_t, 0:2]
            zero_err = Y_raw[h:h + n_t, 0:2]
            tot["feat"] = max(tot["feat"], fe)
            tot["n_sw"] += n
            tot["se_sw"] += (sw_err ** 2).sum(axis=0)
            tot["n_tau"] += n_t
            tot["se_tau"] += float((tau_err ** 2).sum())
            tot["se_zero"] += float((zero_err ** 2).sum())
            st = slice(min(args.steady_from, n), n)
            steady["n_sw"] += n - st.start
            steady["se_sw"] += (sw_err[st] ** 2).sum(axis=0)
            print(f"  seg {si} run {pi}: rows={n} start_in_seg={k0} | feature max|diff|={fe:.2e} | "
                  f"swing RMSE a/b = {np.degrees(np.sqrt((sw_err ** 2).mean(axis=0))).round(2)} deg")
            if args.save_csv is not None:
                rows_out.append(pd.DataFrame({
                    "seg": si, "run": pi, "i": np.arange(n),
                    "tau_x": P[:, 0], "tau_y": P[:, 1], "alpha": P[:, 2], "beta": P[:, 3],
                    "dalpha": P[:, 4], "dbeta": P[:, 5], "a_psi_x": P[:, 6], "a_psi_y": P[:, 7],
                    "a_N": P[:, 8], "a_E": P[:, 9],
                    "alpha_true": Y_raw[:, 2], "beta_true": Y_raw[:, 3], "dalpha_true": Y_raw[:, 4], "dbeta_true": Y_raw[:, 5]}))

    if tot["n_sw"] == 0:
        print("[RESULT] no clean runs in this file (rejected by QC); pick another CSV.")
        return
    rm = np.degrees(np.sqrt(tot["se_sw"] / tot["n_sw"]))
    rm_s = np.degrees(np.sqrt(steady["se_sw"] / max(steady["n_sw"], 1)))
    rt = math.sqrt(tot["se_tau"] / (2 * tot["n_tau"]))
    rz = math.sqrt(tot["se_zero"] / (2 * tot["n_tau"]))
    print("[RESULT]")
    print(f"  feature max|diff| vs preprocess : {tot['feat']:.2e}   (expect < 1e-6; larger = feature builder mismatch)")
    print(f"  swing RMSE alpha/beta (all rows): {rm.round(3)} deg")
    print(f"  swing RMSE alpha/beta (steady)  : {rm_s.round(3)} deg  (rows >= {args.steady_from} of a segment, full history)")
    print(f"  tau_comp RMSE @h={h}: {rt:.4f} N.m | zero-baseline {rz:.4f} N.m | reduction {100 * (1 - rt / max(rz, 1e-12)):.1f}%")
    if args.save_csv is not None and rows_out:
        pd.concat(rows_out).to_csv(args.save_csv, index=False)
        print(f"  wrote {args.save_csv}")


if __name__ == "__main__":
    main()
