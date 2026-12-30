#!/usr/bin/env python3
"""
eval_flight_log_v1_v3.py  -  replay recorded SITL flights through BOTH deployed TCNs and grade them on the same labels.

Flights: the interleaved logs of campaign E1 (3D hourglass, up to 4-5 m/s, mp 0.8, L 2), i.e. the fast regime where the V1/V2
model was found to misread rotor drag as swing (about -1.45 deg per m/s of yaw-free velocity). Each log is cut into clean
airborne segments and labelled by the V3 training pipeline (preprocess_dataset_v3: swing from the payload columns, tau from
dynamics_torch); the recorded 18-element /simulink/tcn_in messages (+ the logged NED velocity for V3) are replayed through

    V1  tcn_node.TcnStreamCore      with tcn_deploy/      (checkpoints_v2c, 19 inputs)
    V3  tcn_node_v3.TcnStreamCoreV3 with tcn_deploy_v3/   (A1, 21 inputs, drag-corrected T_psi + velocity)

exactly the code the WSL nodes run. Replay is open loop: it grades the ESTIMATOR on the recorded inputs, not the closed loop
(the flights were flown with V1 in the loop or with the compensator off). Rows closer than one slow window (620 ticks) to the
segment start are dropped (cold start). Reported: pooled and per-log swing-angle RMSE, error by horizontal speed, the speed
proportional bias (error vs yaw-free velocity), tau error vs the label at the deployment horizon.

Run from the project root (training environment: pandas, torch, onnxruntime):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\eval_flight_log_v1_v3.py [--campaign collector_logs\\fly_campaign_*.json ...]
        [--logs <csv> ...] [--deploy_v1 tcn_deploy] [--deploy_v3 tcn_deploy_v3] [--save_csv out.csv]
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "WSL File"))
sys.path.insert(0, str(PROJECT_DIR / "Training"))
sys.path.insert(0, str(PROJECT_DIR / "claude_tool"))

import preprocess_dataset_v3 as pp  # noqa: E402
from tcn_node import TcnStreamCore  # noqa: E402
from tcn_node_v3 import TcnStreamCoreV3, N_IN  # noqa: E402
from tcn_replay_csv_v3 import make_cfg, MSG_COLUMNS, VEL_COLUMNS  # noqa: E402

# PARAMETERS ---------------------------------------------------------------------------------------------
DEPLOY_V1_DEFAULT = PROJECT_DIR / "Deploy" / "tcn_deploy"
DEPLOY_V3_DEFAULT = PROJECT_DIR / "Deploy" / "tcn_deploy_v3"
STATS_V3 = PROJECT_DIR / "Training" / "norm_dataset_v3" / "norm_stats.json"
CAMPAIGNS_DEFAULT = [PROJECT_DIR / "collector_logs" / "fly_campaign_20261210_160252.json",     # E1 eccentric (lx=0.02, ly=-0.02)
                     PROJECT_DIR / "collector_logs" / "fly_campaign_20261210_164905.json"]     # E1 concentric
SPEED_BINS_MS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
SPEED_BIN_MIN_ROWS = 300
FEATURE_MISMATCH_WARN = 1e-6
RENAME = {"pay_alpha": "val_alpha", "pay_beta": "val_beta", "pay_dalpha": "val_d_alpha", "pay_dbeta": "val_d_beta"}
V_PSI_NAMES = ("v_psi_x", "v_psi_y")
# --------------------------------------------------------------------------------------------------------
DEG = 180.0 / math.pi


def rmse(x) -> float:
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def slope(v: np.ndarray, e: np.ndarray) -> Dict[str, float]:
    a = np.vstack([v, np.ones_like(v)]).T
    coef, *_ = np.linalg.lstsq(a, e, rcond=None)
    return {"slope_deg_per_mps": float(coef[0]), "intercept_deg": float(coef[1]),
            "r2": float(1.0 - (e - a @ coef).var() / max(e.var(), 1e-12))}


def collect_logs(args: argparse.Namespace) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for c in args.campaign:
        d = json.loads(Path(c).read_text(encoding="utf-8"))
        for r in d.get("runs", []):
            if r.get("csv"):
                items.append({"csv": str(PROJECT_DIR / r["csv"]), "condition": r.get("condition", "?"), "campaign": Path(c).stem})
    for p in args.logs:
        items.append({"csv": str(p), "condition": "?", "campaign": "manual"})
    return [i for i in items if Path(i["csv"]).is_file()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, nargs="*", default=CAMPAIGNS_DEFAULT)
    ap.add_argument("--logs", type=Path, nargs="*", default=[])
    ap.add_argument("--deploy_v1", type=Path, default=DEPLOY_V1_DEFAULT)
    ap.add_argument("--deploy_v3", type=Path, default=DEPLOY_V3_DEFAULT)
    ap.add_argument("--stats", type=Path, default=STATS_V3)
    ap.add_argument("--save_csv", type=Path, default=None)
    args = ap.parse_args()

    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    params = make_cfg(pp.QuadPhysicalParams, stats["physical_params"])
    win_cfg = make_cfg(pp.WindowAndFilterConfig, stats["window_config"])
    qc_cfg = make_cfg(pp.PhysicsQCConfig, stats["physics_qc_config"])
    min_valid_len = max(win_cfg.fast_len, (win_cfg.slow_len - 1) * win_cfg.slow_stride + 1) + win_cfg.horizon + 10
    steady_from = (win_cfg.slow_len - 1) * win_cfg.slow_stride
    core1, core3 = TcnStreamCore(args.deploy_v1), TcnStreamCoreV3(args.deploy_v3)
    h = int(core3.cfg["deploy_horizon_steps"])
    if int(core1.cfg["deploy_horizon_steps"]) != h:
        raise SystemExit("the two bundles use different deployment horizons")
    v_idx = [core3.names.index(n) for n in V_PSI_NAMES]

    logs = collect_logs(args)
    if not logs:
        raise SystemExit("no flight log found (campaign manifests / --logs)")
    print(f"[LOGS] {len(logs)} flights | V1 bundle {args.deploy_v1.name} | V3 bundle {args.deploy_v3.name} | h={h} | steady from tick {steady_from}")

    frames, per_log, worst_feat = [], [], 0.0
    for li, item in enumerate(logs):
        raw = pd.read_csv(item["csv"])
        df = raw.rename(columns=RENAME)
        counters: Dict = collections.defaultdict(int)
        segs = pp.extract_clean_airborne_segments(df, params, win_cfg, qc_cfg, min_valid_len, counters)
        for si, seg in enumerate(segs):
            pairs = pp.process_single_segment(seg, params, win_cfg, qc_cfg, min_valid_len, torch.device("cpu"), counters)
            msgs = seg[MSG_COLUMNS].to_numpy(dtype=np.float64)
            vel = seg[VEL_COLUMNS].to_numpy(dtype=np.float64)
            core1.reset(); core3.reset()
            feats, p1, p3, gate, zsc = [], [], [], [], []
            for k in range(len(msgs)):
                o3 = core3.step(msgs[k], vel[k])
                o1 = core1.step(msgs[k])
                feats.append(o3["x_raw"])
                gate.append(o3["gate"])
                zsc.append(o3["z"])
                p3.append(np.concatenate([o3["tau"], o3["swing"]]))
                p1.append(np.concatenate([o1["tau"], o1["swing"]]))
            feats, p1, p3 = np.asarray(feats), np.asarray(p1), np.asarray(p3)
            gate, zsc = np.asarray(gate), np.asarray(zsc)
            for X_raw, Y_raw, *_rest in pairs:
                k0 = int(np.argmin(np.abs(feats - X_raw[0]).max(axis=1)))
                n = len(X_raw)
                worst_feat = max(worst_feat, float(np.abs(feats[k0:k0 + n] - X_raw).max()))
                keep = (np.arange(k0, k0 + n) >= steady_from) & (np.arange(n) + h < n)
                tgt = np.full((n, 2), np.nan)
                tgt[:n - h] = Y_raw[h:, :2]
                v_psi = X_raw[:, v_idx]
                frames.append(pd.DataFrame({
                    "log": li, "campaign": item["campaign"], "condition": item["condition"], "t": seg["time"].to_numpy()[k0:k0 + n],
                    "speed": np.hypot(vel[k0:k0 + n, 0], vel[k0:k0 + n, 1]), "vpx": v_psi[:, 0], "vpy": v_psi[:, 1],
                    "lab_a": Y_raw[:, 2], "lab_b": Y_raw[:, 3], "tgt_tx": tgt[:, 0], "tgt_ty": tgt[:, 1],
                    "v1_a": p1[k0:k0 + n, 2], "v1_b": p1[k0:k0 + n, 3], "v1_tx": p1[k0:k0 + n, 0], "v1_ty": p1[k0:k0 + n, 1],
                    "v3_a": p3[k0:k0 + n, 2], "v3_b": p3[k0:k0 + n, 3], "v3_tx": p3[k0:k0 + n, 0], "v3_ty": p3[k0:k0 + n, 1],
                    "gate": gate[k0:k0 + n], "z": zsc[k0:k0 + n], "keep": keep}))
        print(f"  [{li + 1:2d}/{len(logs)}] {Path(item['csv']).name} ({item['campaign'][-6:]}, {item['condition']}): segments {len(segs)}")
    if not frames:
        raise SystemExit("no labelled rows")
    D = pd.concat(frames, ignore_index=True)
    if worst_feat > FEATURE_MISMATCH_WARN:
        print(f"[WARN] V3 node features differ from the preprocess features by {worst_feat:.2e} (> {FEATURE_MISMATCH_WARN:g}): alignment suspect")
    else:
        print(f"[CHECK] V3 node features == preprocess features (max|diff| {worst_feat:.1e})")
    K = D[D.keep & np.isfinite(D.tgt_tx)].reset_index(drop=True)
    print(f"[ROWS] {len(K):,} graded rows ({len(K) / 125.0:.0f} s of flight, {K.log.nunique()} flights); speed median {K.speed.median():.2f} m/s, "
          f"P95 {K.speed.quantile(0.95):.2f}, max {K.speed.max():.2f}")

    e1 = np.c_[K.v1_a - K.lab_a, K.v1_b - K.lab_b]
    e3 = np.c_[K.v3_a - K.lab_a, K.v3_b - K.lab_b]
    lab = np.c_[K.lab_a, K.lab_b]
    print("\n=== SWING ANGLE (alpha, beta yaw-free), replay of recorded flights ===")
    print(f"{'':28s}{'zero':>9s}{'V1':>9s}{'V3':>9s}   ratio V3/V1")
    print(f"{'pooled RMSE [deg]':28s}{rmse(lab) * DEG:9.2f}{rmse(e1) * DEG:9.2f}{rmse(e3) * DEG:9.2f}   {rmse(e3) / rmse(e1):.3f}")
    print(f"{'  alpha':28s}{rmse(lab[:, 0]) * DEG:9.2f}{rmse(e1[:, 0]) * DEG:9.2f}{rmse(e3[:, 0]) * DEG:9.2f}")
    print(f"{'  beta':28s}{rmse(lab[:, 1]) * DEG:9.2f}{rmse(e1[:, 1]) * DEG:9.2f}{rmse(e3[:, 1]) * DEG:9.2f}")
    print("\nby horizontal speed [deg]")
    print(f"{'  speed [m/s]':28s}{'rows':>9s}{'zero':>9s}{'V1':>9s}{'V3':>9s}")
    for lo, hi in zip(SPEED_BINS_MS[:-1], SPEED_BINS_MS[1:]):
        m = ((K.speed >= lo) & (K.speed < hi)).to_numpy()
        if m.sum() >= SPEED_BIN_MIN_ROWS:
            print(f"  {lo:.0f}-{hi:.0f}".ljust(28) + f"{int(m.sum()):9d}{rmse(lab[m]) * DEG:9.2f}{rmse(e1[m]) * DEG:9.2f}{rmse(e3[m]) * DEG:9.2f}")
    print("\nspeed-proportional bias: error [deg] = slope * yaw-free velocity [m/s] + intercept   [R2]")
    for name, col, v in (("beta vs vx", 1, K.vpx.to_numpy()), ("alpha vs vy", 0, K.vpy.to_numpy())):
        s1, s3 = slope(v, e1[:, col] * DEG), slope(v, e3[:, col] * DEG)
        print(f"  {name:12s} V1 {s1['slope_deg_per_mps']:+6.2f} [{s1['r2']:.2f}] (intercept {s1['intercept_deg']:+.2f})   "
              f"V3 {s3['slope_deg_per_mps']:+6.2f} [{s3['r2']:.2f}] (intercept {s3['intercept_deg']:+.2f})")

    tg = np.r_[K.tgt_tx, K.tgt_ty]
    t1 = np.r_[K.v1_tx, K.v1_ty] - tg
    t3 = np.r_[K.v3_tx, K.v3_ty] - tg
    print(f"\n=== V3 sigma / OOD gate (gain applied by tcn_node_v3 before the safety envelope; OOD z soft/hard {core3.gate['ood_soft']:.2f}/{core3.gate['ood_hard']:.2f}) ===")
    print(f"{'  speed [m/s]':28s}{'rows':>9s}{'mean gain':>11s}{'gain<0.5':>10s}{'median z':>10s}")
    for lo, hi in zip(SPEED_BINS_MS[:-1], SPEED_BINS_MS[1:]):
        m = ((K.speed >= lo) & (K.speed < hi)).to_numpy()
        if m.sum() >= SPEED_BIN_MIN_ROWS:
            print(f"  {lo:.0f}-{hi:.0f}".ljust(28) + f"{int(m.sum()):9d}{K.gate[m].mean():11.2f}{100 * (K.gate[m] < 0.5).mean():9.1f}%{K.z[m].median():10.2f}")
    print(f"  all rows: mean gain {K.gate.mean():.2f}, gain < 0.5 in {100 * (K.gate < 0.5).mean():.1f} % of ticks")

    print(f"\n=== TAU_COMP vs label at +{h * 8} ms (both axes, raw model output, no safety/gate) ===")
    print(f"  label rms {rmse(tg):.4f} N.m | V1 err {rmse(t1):.4f} ({100 * (1 - rmse(t1) / rmse(tg)):+.1f} %) | "
          f"V3 err {rmse(t3):.4f} ({100 * (1 - rmse(t3) / rmse(tg)):+.1f} %)")

    print("\n=== per flight: swing-angle RMSE [deg] ===")
    print(f"{'flight':>7s} {'campaign':>8s} {'cond':>5s} {'rows':>7s} {'v_med':>6s} {'zero':>7s} {'V1':>7s} {'V3':>7s}")
    wins = 0
    n_log = 0
    for li, g in K.groupby("log"):
        idx = g.index.to_numpy()
        r1, r3 = rmse(e1[idx]) * DEG, rmse(e3[idx]) * DEG
        wins += int(r3 < r1)
        n_log += 1
        print(f"{li + 1:7d} {g.campaign.iloc[0][-6:]:>8s} {g.condition.iloc[0]:>5s} {len(g):7d} {g.speed.median():6.2f} "
              f"{rmse(lab[idx]) * DEG:7.2f} {r1:7.2f} {r3:7.2f}")
    print(f"V3 better than V1 in {wins}/{n_log} flights")
    if args.save_csv:
        K.to_csv(args.save_csv, index=False)
        print(f"wrote {args.save_csv}")


if __name__ == "__main__":
    main()
