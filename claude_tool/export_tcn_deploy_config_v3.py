#!/usr/bin/env python3
"""
export_tcn_deploy_config_v3.py

Bundle everything tcn_node_v3.py needs into ONE folder (numpy + onnxruntime only on WSL / Raspberry Pi):

    tcn_deploy_v3/
        dual_rate_tcn_v3_streaming.onnx
        dual_rate_tcn_v3_streaming_init.npz
        tcn_deploy_config.json

Differences to export_tcn_deploy_config.py (V1/V2 bundle, untouched):
  - feature layout is read from the checkpoint (19 channels = v2 layout, 21 = v2 + v_psi_x/v_psi_y), validated against the
    layout tcn_node_v3.py implements;
  - drag parameters (mode, n_rotors, b_coef, rotor_drag_coeff) come from norm_stats.json["physical_params"], so the node
    applies exactly the correction preprocess_dataset_v3.py applied to the training data;
  - the input mask (H3), the unmasked channel indices (OOD z-score) and the sigma / OOD gate thresholds that
    train_tcn_v3.py stored in the checkpoint config["uncertainty_calibration"] (validation split) are exported.

Run from the project root with the training environment:
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\export_tcn_deploy_config_v3.py
        [--ckpt_dir Training\\checkpoints_v3] [--stats Training\\norm_dataset_v3\\norm_stats.json] [--out_dir tcn_deploy_v3]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent   # this script lives in <project>/claude_tool/
sys.path.insert(0, str(PROJECT_DIR))
TRAINING_DIR = PROJECT_DIR / "Training"

# PARAMETERS ---------------------------------------------------------------------------------------------
CKPT_DIR_DEFAULT = TRAINING_DIR / "checkpoints_v3"
CKPT_NAME_DEFAULT = "best_tcn_v3.pt"
STATS_DEFAULT = TRAINING_DIR / "norm_dataset_v3" / "norm_stats.json"
OUT_DIR_DEFAULT = PROJECT_DIR / "Deploy" / "tcn_deploy_v3"
ARTIFACTS = ("dual_rate_tcn_v3_streaming.onnx", "dual_rate_tcn_v3_streaming_init.npz")
FEATURE_NAMES_V2 = [
    "acc_psi_x_norm", "acc_psi_y_norm", "T_psi_x_norm", "T_psi_y_norm", "T_psi_z_norm",
    "e_tilde_psi_x", "e_tilde_psi_y", "att_roll", "att_pitch", "rate_p", "rate_q", "rate_r",
    "sp_roll", "sp_pitch", "u1_norm", "tau_x_norm", "tau_y_norm", "mp_hat_ratio", "L_declared_ratio",
]
FEATURE_NAMES_V3 = FEATURE_NAMES_V2 + ["v_psi_x", "v_psi_y"]
PHYS_KEYS = ("mq", "g", "tau_ref_xy", "L_ref")
DRAG_KEYS = ("n_rotors", "b_coef", "rotor_drag_coeff")
# --------------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, default=CKPT_DIR_DEFAULT)
    ap.add_argument("--ckpt_name", type=str, default=CKPT_NAME_DEFAULT)
    ap.add_argument("--stats", type=Path, default=STATS_DEFAULT)
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR_DEFAULT)
    args = ap.parse_args()

    ck = torch.load(args.ckpt_dir / args.ckpt_name, map_location="cpu", weights_only=False)
    cfg, nrm = ck["config"], ck["norm"]
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))

    if cfg.get("model_version") != "v3":
        raise SystemExit(f"Checkpoint model_version={cfg.get('model_version')!r}, expected 'v3'")
    names = list(cfg["input_feature_names"])
    if names not in (FEATURE_NAMES_V2, FEATURE_NAMES_V3):
        raise SystemExit(f"input feature layout not implemented by tcn_node_v3.py:\n  checkpoint: {names}")
    if list(stats["input_features"]) != names:
        raise SystemExit("input_features of norm_stats.json differ from the checkpoint:\n"
                         f"  stats     : {stats['input_features']}\n  checkpoint: {names}")
    if not np.allclose(np.asarray(stats["x_mean"]), np.asarray(nrm["x_mean"]), rtol=1e-6, atol=1e-9):
        raise SystemExit("x_mean in the checkpoint != x_mean in --stats: wrong dataset for this checkpoint.")
    cal = cfg.get("uncertainty_calibration")
    if not cal:
        raise SystemExit("checkpoint has no config['uncertainty_calibration'] (the V3 diagnostics block of train_tcn_v3.py did not "
                         "finish); re-run the training script with --epochs equal to the finished epochs to regenerate it.")

    horizons = [int(h) for h in cfg["horizons"]]
    dep_h = int(cfg["deployment_safety"]["horizon_steps"])
    if dep_h not in horizons:
        raise SystemExit(f"deployment horizon {dep_h} not in {horizons}")

    phys, qc, win = stats["physical_params"], stats["physics_qc_config"], stats["window_config"]
    mask = np.asarray(cfg["input_mask"], dtype=np.float64)
    sigma_ok = bool(cal.get("sigma_available", False))
    out = {
        "schema": "tcn_deploy/2",
        "source_checkpoint": str(args.ckpt_dir / args.ckpt_name),
        "checkpoint_epoch": int(ck.get("epoch", -1)),
        "model_version": cfg["model_version"],
        "rod_prior": cfg.get("rod_prior"),
        "feature_names": names,
        "x_mean": [float(v) for v in np.asarray(nrm["x_mean"], dtype=np.float64)],
        "x_std": [float(v) for v in np.asarray(nrm["x_std"], dtype=np.float64)],
        "x_clip": float(nrm["x_clip"]),
        "x_clip_mode": str(nrm["x_clip_mode"]),
        "soft_clip_knee_ratio": float(nrm["soft_clip_knee_ratio"]),
        "fs_hz": float(win["fs_hz"]),
        "physical": {k: float(phys[k]) for k in PHYS_KEYS},
        "drag": {"mode": str(phys.get("drag_mode", "physical")), **{k: float(phys[k]) for k in DRAG_KEYS}},
        "e_tilde_clip": float(qc["e_tilde_clip"]),
        "t_z_min_norm": float(qc["t_z_min_norm"]),
        "mask_features": list(cfg["mask_features"]),
        "unmasked_indices": [int(i) for i in np.flatnonzero(mask > 0.5)],
        "gate": {
            "sigma_available": sigma_ok,
            "sigma_lo": float(cal["gate_sigma_tau_lo"]) if sigma_ok else 0.0,
            "sigma_hi": float(cal["gate_sigma_tau_hi"]) if sigma_ok else 0.0,
            "ood_soft": float(cal["ood_z_soft"]), "ood_hard": float(cal["ood_z_hard"]),
            "ood_channel_scale": [float(v) for v in cal["ood_channel_scale"]],
            "percentiles": {"ood": list(cal["ood_percentiles"]), "sigma": list(cal.get("gate_sigma_percentiles", []))},
            "note": "gain = clip((sigma_hi - sigma_tau)/(sigma_hi - sigma_lo),0,1) * clip((ood_hard - z)/(ood_hard - ood_soft),0,1); "
                    "z = max(|x_norm|/ood_channel_scale) over unmasked_indices; sigma_tau = sqrt(0.5*(sigma_tau_x^2+sigma_tau_y^2)) [N.m]",
        },
        "train_speed_ms": cfg.get("train_speed_ms"),
        "y_mean": [float(v) for v in np.asarray(nrm["y_mean"], dtype=np.float64)],
        "y_std": [float(v) for v in np.maximum(np.asarray(nrm["y_std"], dtype=np.float64), 1e-6)],
        "a_damp_mean": [float(v) for v in np.asarray(nrm["a_damp_mean"], dtype=np.float64)],
        "a_damp_std": [float(v) for v in np.maximum(np.asarray(nrm["a_damp_std"], dtype=np.float64), 1e-3)],
        "horizons": horizons,
        "deploy_horizon_steps": dep_h,
        "deploy_horizon_index": horizons.index(dep_h),
        "safety": dict(cfg["deployment_safety"]),
        "output_conventions": {
            "comp_pred_norm": "(1, n_horizons, 4) = [tau_x, tau_y, a_damp_psi_x, a_damp_psi_y], decode: n*std+mean",
            "payload_pred_norm": "(1, 4) = [alpha, beta, d_alpha, d_beta] yaw-free, decode: n*y_std[2:6]+y_mean[2:6]",
            "unc_logvar_norm": "(1, 4) log-variance (normalised units) of [alpha, beta, tau_x, tau_y @ deploy horizon]; "
                               "sigma = exp(0.5*lv) * [y_std[2], y_std[3], y_std[0], y_std[1]]",
            "a_damp": "yaw-free frame; NED = Rz(+psi) @ a_psi",
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        src = args.ckpt_dir / name
        if not src.exists():
            raise SystemExit(f"missing {src} (training run without ONNX export?)")
        shutil.copy2(src, args.out_dir / name)
    (args.out_dir / "tcn_deploy_config.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_dir} | epoch={out['checkpoint_epoch']} | features={len(names)} | masked={out['mask_features'] or 'none'} | "
          f"drag={out['drag']['mode']} | sigma={'on' if sigma_ok else 'off'} | OOD z soft/hard={out['gate']['ood_soft']:.2f}/{out['gate']['ood_hard']:.2f}")


if __name__ == "__main__":
    main()
