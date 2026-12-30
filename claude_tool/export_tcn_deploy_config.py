#!/usr/bin/env python3
"""
export_tcn_deploy_config.py

Bundle everything tcn_node.py needs into ONE folder so the node only depends on numpy + onnxruntime
(no PyTorch on WSL / Raspberry Pi):

    tcn_deploy/
        dual_rate_tcn_v4_streaming.onnx
        dual_rate_tcn_v4_streaming_init.npz
        tcn_deploy_config.json

Run on Windows with the training environment:
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe export_tcn_deploy_config.py
        [--ckpt_dir Training\\checkpoints_v2c] [--stats Training\\norm_dataset_qc\\norm_stats.json] [--out_dir Deploy\\tcn_deploy]

Single source of truth: normalisation statistics come from the checkpoint ("norm"), physical constants and QC
clip limits from norm_stats.json. Nothing is re-derived here.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent   # this script lives in <project>/claude_tool/
sys.path.insert(0, str(PROJECT_DIR))                    # keep project-root modules importable
TRAINING_DIR = PROJECT_DIR / "Training"                # norm_dataset*, checkpoints*, training scripts

FEATURE_NAMES_EXPECTED = [
    "acc_psi_x_norm", "acc_psi_y_norm", "T_psi_x_norm", "T_psi_y_norm", "T_psi_z_norm",
    "e_tilde_psi_x", "e_tilde_psi_y", "att_roll", "att_pitch", "rate_p", "rate_q", "rate_r",
    "sp_roll", "sp_pitch", "u1_norm", "tau_x_norm", "tau_y_norm", "mp_hat_ratio", "L_declared_ratio",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, default=TRAINING_DIR / "checkpoints_v2c")
    ap.add_argument("--ckpt_name", type=str, default="best_tcn_v4.pt")
    ap.add_argument("--stats", type=Path, default=TRAINING_DIR / "norm_dataset_qc" / "norm_stats.json")
    ap.add_argument("--out_dir", type=Path, default=PROJECT_DIR / "Deploy" / "tcn_deploy")
    args = ap.parse_args()

    ck = torch.load(args.ckpt_dir / args.ckpt_name, map_location="cpu", weights_only=False)
    cfg, nrm = ck["config"], ck["norm"]
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))

    if cfg.get("model_version") != "v4":
        raise SystemExit(f"Checkpoint model_version={cfg.get('model_version')!r}, expected 'v4'")
    if list(stats["input_features"]) != FEATURE_NAMES_EXPECTED:
        raise SystemExit("input_features of norm_stats.json differ from the layout tcn_node.py implements:\n"
                         f"  stats   : {stats['input_features']}\n  expected: {FEATURE_NAMES_EXPECTED}")
    if not np.allclose(np.asarray(stats["x_mean"]), np.asarray(nrm["x_mean"]), rtol=1e-6, atol=1e-9):
        raise SystemExit("x_mean in the checkpoint != x_mean in --stats: wrong dataset for this checkpoint.")

    horizons = [int(h) for h in cfg["horizons"]]
    dep_h = int(cfg["deployment_safety"]["horizon_steps"])
    if dep_h not in horizons:
        raise SystemExit(f"deployment horizon {dep_h} not in {horizons}")

    phys, qc, win = stats["physical_params"], stats["physics_qc_config"], stats["window_config"]
    out = {
        "schema": "tcn_deploy/1",
        "source_checkpoint": str(args.ckpt_dir / args.ckpt_name),
        "checkpoint_epoch": int(ck.get("epoch", -1)),
        "model_version": cfg["model_version"],
        "rod_prior": cfg.get("rod_prior"),
        "feature_names": FEATURE_NAMES_EXPECTED,
        "x_mean": [float(v) for v in np.asarray(nrm["x_mean"], dtype=np.float64)],
        "x_std": [float(v) for v in np.asarray(nrm["x_std"], dtype=np.float64)],
        "x_clip": float(nrm["x_clip"]),
        "x_clip_mode": str(nrm["x_clip_mode"]),
        "soft_clip_knee_ratio": float(nrm["soft_clip_knee_ratio"]),
        "fs_hz": float(win["fs_hz"]),
        "physical": {k: float(phys[k]) for k in ("mq", "g", "tau_ref_xy", "L_ref")},
        "e_tilde_clip": float(qc["e_tilde_clip"]),
        "t_z_min_norm": float(qc["t_z_min_norm"]),
        # decoding (same floors as V4Norms in train_tcn_v2.py)
        "y_mean": [float(v) for v in np.asarray(nrm["y_mean"], dtype=np.float64)],
        "y_std": [float(v) for v in np.maximum(np.asarray(nrm["y_std"], dtype=np.float64), 1e-6)],
        "a_damp_mean": [float(v) for v in np.asarray(nrm["a_damp_mean"], dtype=np.float64)],
        "a_damp_std": [float(v) for v in np.maximum(np.asarray(nrm["a_damp_std"], dtype=np.float64), 1e-3)],
        "horizons": horizons,
        "deploy_horizon_steps": dep_h,
        "deploy_horizon_index": horizons.index(dep_h),
        "safety": dict(cfg["deployment_safety"]),
        "output_conventions": {
            "comp_pred_norm": "(1, n_horizons, 4) = [tau_x, tau_y, a_damp_psi_x, a_damp_psi_y], decode: n*std+mean "
                              "with mean/std = concat(y_mean[:2], a_damp_mean) / concat(y_std[:2], a_damp_std)",
            "payload_pred_norm": "(1, 4) = [alpha, beta, d_alpha, d_beta] yaw-free, decode: n*y_std[2:6]+y_mean[2:6]",
            "a_damp": "yaw-free frame; NED = Rz(+psi) @ a_psi",
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dual_rate_tcn_v4_streaming.onnx", "dual_rate_tcn_v4_streaming_init.npz"):
        src = args.ckpt_dir / name
        if not src.exists():
            raise SystemExit(f"missing {src} (training run without ONNX export?)")
        shutil.copy2(src, args.out_dir / name)
    (args.out_dir / "tcn_deploy_config.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_dir} | epoch={out['checkpoint_epoch']} | deploy horizon={dep_h} "
          f"(index {out['deploy_horizon_index']}) | a_damp mean/std={out['a_damp_mean']}/{out['a_damp_std']}")


if __name__ == "__main__":
    main()
