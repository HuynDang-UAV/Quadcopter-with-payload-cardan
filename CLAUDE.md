# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

UAV (PX4 X500) carrying a rigid-rod suspended payload. An SMC controller in Simulink is augmented by a Dual-Rate Causal TCN that (A) estimates payload swing states `[alpha, beta, d_alpha, d_beta]` (replacing a swing-angle sensor) and (B) predicts compensation torque `tau_comp (x, y)` at horizons 0..10 steps (0..80 ms) to offset motor lag. Data is sampled at 125 Hz. There is no git repo, build system, test suite, or linter; everything is run as standalone scripts. Source comments/docstrings are in Vietnamese or unaccented Vietnamese.

## Pipeline (run in order)

1. **Collect** — `python auto_collect_uav_dataset.py` (Windows). Orchestrates MATLAB Engine + `Quad_Pay_SMC_Adaptive_TCN_V3_collect.slx` + WSL2 (`Ubuntu-22.04`: ROS 2 Humble, MicroXRCEAgent, `ros_gz_bridge`, `~/px4_matlab_bridge.py`, PX4 SITL + Gazebo). Loops until each of 6 trajectory types (`ob_type_01..06`) reaches `traj_target_counts`. Writes CSVs to `Dataset_Simulink_Auto/ob_type_XX/traj_obXX_<ts>_mp<>_L<>_N<>.csv`; service logs go to `collector_logs/`. Ctrl+C triggers a graceful multi-stage cleanup (do not kill abruptly — leaves orphan PX4/Gazebo/wsl.exe processes).
2. **Preprocess** — `python preprocess_dataset_v2.py [--raw_dir ... --out_dir norm_dataset --init_param Copy_of_InitParam_v2.m]` → `norm_dataset/norm_dataset.npz` + `norm_stats.json` (schema `3.0`). Does Savitzky-Golay/Butterworth filtering, dt-discontinuity splitting, physics sanity gating, stratified source-file split, train-only float64 stats, soft_tanh input clipping. Tau labels are computed through `dynamics_torch.quad_payload_dynamics`.
3. **Train** — `python train_tcn_v4.py [--epochs 120 --out_dir checkpoints_v4 ...]` (current; v3 → `checkpoints_v3`). `train_tcn_v4.py` imports `train_tcn_v3 as v3` and reuses its dataset loader, `GPUResidentEpisodeStore`, `CausalTCNEncoder`, EMA, scheduler, yaw-free↔inertial transforms, and constants. **Do not edit/rename things in v3 without checking v4 consumers.** `train_tcn_v3.py` is also runnable standalone (full CLI via `parse_args`, ONNX streaming export).

Running v4 requires `norm_dataset/` to exist (already present) and a CUDA GPU is auto-used if available.

## Architecture notes (cross-file)

- **`norm_stats.json` is the single source of truth**: `physical_params`, `window_config` (fs_hz, fast_len, slow_len, slow_stride, x_clip, x_clip_mode) are written by preprocess and read by training. Changing windowing/clipping in preprocess requires retraining; `train_*` un-normalizes X by inverting soft_tanh/tanh before physics.
- **`dynamics_torch.py`** is auto-generated from MATLAB (`quad_payload_dynamics.m`/`quad_payload_forces.m`, not in repo). Do not hand-edit; regenerate from MATLAB. Input shapes: `in1=q (...,8)`, `in2=dq (...,8)`, `in3=params (...,10)` or `(...,4)`; `in3` index order is `[mq, mp, lx, ly, lz, l, g, Ixx, Iyy, Izz]`. Used both for labeling (preprocess) and as differentiable physics loss (train).
- **Physical params**: `InitParam_v2.m` / `Copy_of_InitParam_v2.m` (the two differ; preprocess defaults to the `Copy_of_` file for nominal values; `simulink_run_callbacks.m` loads `InitParam_v2.m`). `param` is a 15×1 vector `[mq; mp; lx; ly; lz; l; g; Ixx; Iyy; Izz; n_rotors; b_coef; w_max; w_min; mot_del]`.
- **Per-run randomization** (`simulink_run_callbacks.m`, stages `init/start/stop/cleanup/install_flip_monitor`): randomizes payload mass `mp`, rod length `L`, hook offset `(lx, ly)`, trajectory; rewrites the Gazebo `model.sdf` via `update_x500_payload_sdf.m`; launches PX4+Gazebo in WSL; stops sim on landing when `h <= stop_h_factor * L`; saves `out.raw_log`/`out.val_log` to CSV only for valid (non-flipped) episodes.
- **`+bus_conv_fcns/`** are MATLAB-generated ROS 2 message↔bus converters (std_msgs, sensor_msgs/JointState); regenerate via MATLAB rather than editing.
- Deployment limits in v3: `DEPLOYMENT_TAU_MAX_NM = 1.25`, slew `12 N·m/s`; streaming ONNX wrapper must match PyTorch to <1e-5.

## Conventions specific to this repo

- Payload states are **yaw-free** in training; conversion to inertial NED uses `psi, dpsi` from `physics_state`.
- Offset `(lx, ly)` estimation branch is off by default in v4 (`--w_offset 0`); `mp`, `L` are conditioned via FiLM, not estimated.
- Checkpoint selection uses swing angle + rate + tau on both steady and cold-start windows.
- Hard-coded Windows paths exist in `auto_collect_uav_dataset.py` (`Dataset_Simulink_Auto` dir around line 91) and WSL distro name (`wsl_distro`); update these when relocating the project.
