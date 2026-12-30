"""
train_tcn_v5.py  -  V5: the V4 structured-observer dual-rate causal TCN trained on Collect V5 (flown attitude gains, |lx|,|ly| <= 0.10 m).
Copy of train_tcn_v4.py (untouched). Differences: data/run/bundle folders (norm_dataset_v5, checkpoints_v5, tcn_deploy_v5), one more hook-moment bin (>= 0.5 N.m)
with its sampling / loss weights, OFFSET_SCALE_M 0.10 and OFFSET_MAX_M 0.30 (same 3x room above the training range as V4). The artifact FILE names inside the
folders keep their v4 names (best_tcn_v4.pt, dual_rate_tcn_v4_streaming.onnx) so the V4 node wrappers read the V5 bundle unchanged.
Press Run in VS Code (env: torch_gpu); no arguments.

Self-contained: this file imports nothing from train_tcn_v1/v2/v3 or any other project script (only torch, numpy, matplotlib,
onnx / onnxruntime). The causal TCN blocks and the O(1) streaming / ONNX wrapper are written out here again because the
deployed node (tcn_node_v3.py core) needs exactly that streaming convention.

Data: Training/norm_dataset_v5 (preprocess_dataset_v5.py: the Collect V5 episodes, SMC attitude loop WITH integral action at lambda 70.2,
|lx|,|ly| <= 0.10 m, 21 input channels, Y = [tau_x, tau_y, alpha, beta, d_alpha, d_beta] in physical units (normalised here with y_mean / y_std), need-stratified split).

What this model is (every choice below comes from a measured failure of an earlier variant; see CLAUDE.md):
  1. INPUT MASK.  sp_roll / sp_pitch are zeroed at the encoder input (the sp cue is the loop path of the deployed SP_EFF block:
     E9 + Jacobian analysis).  tau_x/tau_y stay visible by default (MASK_FEATURES): with the node wired as flown (tau_raw = SMC
     output before the compensation) the loop through tau is a NEGATIVE feedback, hence stable; a tau-blind observer (p2) flipped at
     +0.08 m.  Add "tau_x_norm", "tau_y_norm" to MASK_FEATURES to get the tau-blind variant back.
  2. STRUCTURED COMPENSATION HEAD.  tau_comp = r_hat x T_psi  (+ a bounded dynamic residual), with r_hat = (lx, ly) in metres estimated
     by the network (supervised by the true offsets) and T_psi the drag-corrected rod-tension estimate read from the input.
     Convention (verified against the labels, static part within 4-6 %):  tau_x = -ly*Tz + lz*Ty,  tau_y = +lx*Tz - lz*Tx.
     The product extrapolates linearly in r_hat and in T; the residual is limited to +-RESIDUAL_MAX_NM so the dynamic part (the part that
     excited the payload mode in E1 / E3-S3) cannot grow.
  3. SWING HEAD as V3 (drag-corrected T_psi + velocity inputs; flight-validated 0.3-0.5 deg).
  4. NEED / SPEED WEIGHTED SAMPLING and per-need-bin loss weights: the concentric bin learns to output ~0, the high-moment bin is
     over-sampled.
  5. NO Jacobian penalty, NO uncertainty / OOD gate (both tried, both lost accuracy or switched the model off in flight).
  6. EARLY-PHASE FOCUS (the compensator must help the SMC attitude loop in the first seconds after the payload leaves the ground, while
     the integrator (time constant 3-9 s) has not yet built up the hook moment): (a) COLD_START_PROB of every batch comes from the first
     5 s of an episode (zero-padded history) and the row inside that window is drawn with a bias to the earliest rows (COLD_ROW_POWER),
     (b) those windows carry EARLY_LOSS_WEIGHT on the tau, offset and swing losses, (c) SCORE_COLD_FRACTION of the checkpoint score comes
     from them, (d) the final report prints, per time since the start of the episode (EARLY_BIN_EDGES_S), the tau reduction, the delivered
     fraction of the hook torque and the offset error on the hook-moment-rich episodes, and checks the pre-registered hypothesis (e).
     (g) TAU-UNCONVERGED AUGMENTATION: in flight the attitude integrator (time constant 3-9 s) has NOT yet built up the hook moment when the
     payload leaves the ground, so the applied torque tau_raw the model reads is far below the need; the collection data hold no such
     regime.  A model that leans on tau would then deliver ~nothing exactly when it is needed (the p1 pilot, V1).  Cold windows therefore get
     their tau channels multiplied by s ~ U(TAU_DROP_MIN_SCALE, 1) with probability TAU_DROP_COLD_PROB (label unchanged), and the report
     repeats the early table with tau scaled by EARLY_STRESS_TAU_SCALE (hypothesis f).  TAU_DROP_COLD_PROB = 0 switches it off (ablation).
     Known mismatch, NOT removed: in flight the first window holds the ground-phase history of the real node, here it is zero padded.
  7. PHYSICS-CONSISTENCY LOSS (V5, Training/dynamics_torch.py, the same Euler-Lagrange model that makes the labels).  The structured head
     tau = r_hat x T_psi captures the static hook moment; the exact label also contains the dynamic coupling of the payload (inertial
     terms, swing, mp, rope length).  Every PHYS_EVERY_N_STEPS-th step the predicted offset r_hat is plugged into quad_payload_dynamics
     together with the MEASURED state of the same row (q, dq, ddq stored by the preprocess) and the true mp, l; the resulting full-model torque
     tau_phys(r_hat) is compared with tau_phys(r_true) (Huber, PHYS_SCALE_NM).  This weights an offset error by its real torque impact in
     that state instead of in metres, and the supervision is exact outside the sampled (lx, ly) grid because the dynamics are valid for any r.
     W_PHYS = 0 switches the loss off (ablation; the report still prints the physics-torque error of the offset head).  Hypothesis: it lowers the offset / torque error on offsets
     beyond the training box (BC test set Dataset_Simulink_Auto_V5BC) without hurting the in-box metrics; falsified if the BC offset error
     is not lower than the W_PHYS = 0 run.
  8. RESUME is ALWAYS ON (RESUME_ENABLE = 1): if OUTPUT_DIR holds last_tcn_v4.pt training continues from it.  RESUME_ENABLE = 0 starts
     from scratch and moves an existing OUTPUT_DIR aside (never overwritten).

Outputs (OUTPUT_DIR): best_tcn_v4.pt, last_tcn_v4.pt, training_history_v4.csv/.json, eval_summary_v4.json, figures/, ONNX
(dual_rate_tcn_v4_streaming.onnx + _init.npz).  Deploy bundle (DEPLOY_DIR, copied to WSL ~/Tcn_px4_ws/): ONNX, init npz,
tcn_deploy_config.json in the schema tcn_node_v3.py reads; node = WSL File/tcn_node_v4.py (model code 9).
"""
import copy
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))               # dynamics_torch.py lives next to this file (the only project module imported; loaded lazily the first time it is needed)

# ==============================================================================
# USER CONFIGURATION  (every tunable lives here; functions receive them as arguments)
# ==============================================================================
TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TRAINING_DIR.parent

# --- paths ---------------------------------------------------------------------------------------------------------------
DATASET_PATH = TRAINING_DIR / "norm_dataset_v5" / "norm_dataset.npz"   # preprocess_dataset_v5.py output
STATS_PATH = TRAINING_DIR / "norm_dataset_v5" / "norm_stats.json"
# OUTPUT_DIR = TRAINING_DIR / "checkpoints_v5"   
OUTPUT_DIR = TRAINING_DIR / "checkpoints_v5_nophys"                        # new run folder per experiment
DEPLOY_DIR = PROJECT_DIR / "Deploy" / "tcn_deploy_v5_nophys"                             # bundle for tcn_node_v5sched.py (written at the end of a run)
BEST_NAME = "best_tcn_v4.pt"
LAST_NAME = "last_tcn_v4.pt"
ONNX_STEM = "dual_rate_tcn_v4_streaming"                               # tcn_node_v4.py sets tcn_node_v3.ONNX_STEM to this

# --- resume (ALWAYS ON by default) -----------------------------------------------------------------------------------------
RESUME_ENABLE = 1                                                      # 1 = continue from OUTPUT_DIR/last_tcn_v4.pt when it exists | 0 = fresh run (old folder moved aside)
RESET_PATIENCE_ON_RESUME = 0                                           # 1 = early-stopping counter back to 0 when resuming
RUN_EPOCHS = 200                                                       # length of the cosine schedule; resume continues up to this epoch (raise it to train longer)
EARLY_STOP_PATIENCE = 30                                               # epochs without a better validation score before stopping (0 = never stop early)
RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- inputs ---------------------------------------------------------------------------------------------------------------
MASK_FEATURES = ("sp_roll", "sp_pitch")                                # channels zeroed at the encoder input (still read by the physics head); () = none
CONTEXT_NAMES = ("T_psi_x_norm", "T_psi_y_norm", "T_psi_z_norm", "mp_hat_ratio", "L_declared_ratio")  # read unmasked: rod tension (structured head) + FiLM context
TAU_CHANNEL_NAMES = ("tau_x_norm", "tau_y_norm")                       # the applied-torque channels (flight-wiring check shifts them)
SPEED_CHANNEL_NAMES = ("v_psi_x", "v_psi_y")                           # yaw-free velocity channels (speed statistics)

# --- architecture ---------------------------------------------------------------------------------------------------------
HORIZONS = (0, 2, 4, 6, 8, 10)                                         # prediction steps (125 Hz): 0, 16, ..., 80 ms
DEPLOY_HORIZON = 4                                                     # horizon read by the node (32 ms)
FAST_CHANNELS = 48
SLOW_CHANNELS = 48
FUSION_DIM = 96
KERNEL_SIZE = 3
DROPOUT = 0.12
OFFSET_SCALE_M = 0.10                                                  # offset head output unit: r_hat / OFFSET_SCALE_M (the training range is +-0.10 m)
OFFSET_MAX_M = 0.30                                                    # soft bound of |r_hat| (tanh, linear near 0); room above the +-0.10 m training range (V4: 0.15 over +-0.05)
RESIDUAL_MAX_NM = 0.10                                                 # bound of the learned dynamic residual added to r_hat x T_psi [N.m]

# --- optimisation ---------------------------------------------------------------------------------------------------------
LEARNING_RATE = 1.5e-3
MIN_LEARNING_RATE = 1e-5
LR_WARMUP_EPOCHS = 2
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 1.0
OOM_MAX_CONSECUTIVE = 30                                               # CUDA out-of-memory (another program holds the GPU): skip the batch and retry; stop cleanly after this many in a row
OOM_WAIT_S = 2.0                                                       # pause after an out-of-memory before the next batch
EMA_DECAY = 0.995
BATCH_SIZE = 512
SAMPLES_PER_EPOCH = 120_000
COLD_START_PROB = 0.30                                                 # share of windows taken from the first rows of an episode (zero-padded history; the take-off phase)
COLD_ROW_POWER = 2.0                                                   # row inside the cold range = floor(u^power * n_rows): 1 = uniform, 2 = median at 25 % of the range (earliest rows over-sampled)
TAU_DROP_COLD_PROB = 0.5                                               # share of cold windows whose tau channels are scaled down (integrator not yet converged); 0 = off
TAU_DROP_MIN_SCALE = 0.0                                               # scale drawn from U(TAU_DROP_MIN_SCALE, 1); 0 = tau fully missing is possible
EARLY_LOSS_WEIGHT = 2.0                                                # loss weight of the cold windows (tau, offset, swing); 1 = same as steady windows
EPISODE_SAMPLING_ALPHA = 0.5                                           # episode weight ~ length^alpha
NEED_EDGES_NM = (0.02, 0.2, 0.3, 0.5)                                  # hook-moment bins (only used when the data set carries no need_bin; must equal NEED_EDGES_NM of preprocess_dataset_v5.py)
NEED_SAMPLING_WEIGHTS = (1.0, 1.0, 1.8, 2.8, 3.5)                      # episode sampling weight per need bin (bins: <.02, .02-.2, .2-.3, .3-.5, >=.5 N.m)
FAST_SPEED_MS = 2.0                                                    # episodes with speed P95 above this get FAST_SAMPLING_WEIGHT
FAST_SAMPLING_WEIGHT = 2.0

# --- loss -----------------------------------------------------------------------------------------------------------------
W_SWING = 1.0                                                          # Huber on the normalised [alpha, beta, d_alpha, d_beta]
W_TAU = 1.0                                                            # Huber on the normalised tau at every horizon
W_OFFSET = 0.5                                                         # Huber on r_hat / OFFSET_SCALE_M against the true (lx, ly)
W_RESIDUAL = 0.2                                                       # mean square of (residual / RESIDUAL_MAX_NM): keeps the dynamic part small
TAU_BIN_LOSS_WEIGHTS = (2.0, 1.0, 1.2, 1.5, 1.8)                       # tau loss weight per need bin (bin 0 = concentric: must output ~0)
HUBER_DELTA = 1.0
# W_PHYS = 0.5 
W_PHYS = 0.0                # no_physics                                                   # physics-consistency loss (see header item 7); 0 = off (ablation)
PHYS_EVERY_N_STEPS = 4                                                 # one quad_payload_dynamics pass (fwd + bwd, ~50 ms, launch-bound) every N optimiser steps
PHYS_BATCH_ROWS = 256                                                  # rows of the batch used by that pass (3x this many rows enter the dynamics: r_hat, r_true, nominal)
PHYS_SCALE_NM = 0.1                                                    # torque difference is divided by this before the Huber loss [N.m]
PHYS_EVAL_ROWS = 4000                                                  # rows of each split used for the physics-torque error in the report
HORIZON_PRIORITY_SIGMA = 4.5                                           # Gaussian weight of the horizons around DEPLOY_HORIZON (0 = uniform)

# --- validation / score ---------------------------------------------------------------------------------------------------
VAL_EVAL_STRIDE = 4
TEST_EVAL_STRIDE = 2
EVAL_BATCH_SIZE = 2048
SCORE_W_SWING = 0.50                                                   # val_score = weighted sum of normalised RMSEs (lower is better)
SCORE_W_TAU = 0.35
SCORE_W_OFFSET = 0.15
SCORE_COLD_FRACTION = 0.35                                             # share of the score taken from cold-start windows
SPEED_BIN_EDGES_MS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 99.0)             # speed-binned swing error table
EARLY_BIN_EDGES_S = (0.0, 1.0, 2.0, 3.0, 5.0)                          # time since the episode start (payload just free) for the early-phase table
EARLY_MIN_NEED_BIN = 2                                                 # delivered fraction / offset error use episodes of this need bin and above (>= 0.2 N.m)
EARLY_PASS_WINDOW_S = 2.0                                              # hypothesis (e): delivered fraction over the first EARLY_PASS_WINDOW_S ...
EARLY_STRESS_TAU_SCALE = 0.3                                          # report / score: cold windows re-evaluated with tau scaled by this (integrator at ~30 % of the hook moment)
EARLY_STRESS_SCORE_SHARE = 0.5                                         # share of the cold part of the checkpoint score taken from the stressed windows (0 = ignore the stress)
EARLY_PASS_FRACTION = 0.5                                              # ... must reach this value (fraction of the label torque, regression slope)

# --- flight-wiring delivery check (offline, forward passes only) -------------------------------------------------------------
FLIGHT_GAINS = (0.5, 0.7, 0.9)                                         # tcn_gain_max values tested
FLIGHT_SIGN_XY = (-1.0, 1.0)                                           # tcn_sign_xy of InitParam_v3.m
FLIGHT_MIN_NEED_NM = 0.15                                              # windows with a hook torque below this are not used in the ratio
FLIGHT_MAX_WINDOWS = 3000
FLIGHT_ITERATIONS = 3                                                  # fixed-point iterations of  tau_in = T - sign*gain*y(tau_in)
DELIVERY_PASS_FRACTION = 0.4                                           # pre-registered hypothesis (d): delivered fraction at gain 0.5 on both axes

# --- export / deploy ------------------------------------------------------------------------------------------------------
EXPORT_ONNX = 1
WRITE_DEPLOY_BUNDLE = 1
ONNX_OPSET = 17
STREAM_CHECK_TOL = 1e-4                                                # max |diff| streaming-vs-batch and ORT-vs-torch (float32)
STREAM_CHECK_EXTRA_STEPS = 120
CPU_BENCHMARK_STEPS = 500
OOD_QUANTILE = 99.9                                                    # per-channel |x_norm| percentile stored for the node's (disabled) OOD score
OOD_MAX_ROWS = 2_000_000
DEPLOY_FADE_IN_S = 0.5                                                 # node safety envelope (the wrapper node overrides hold / fade)
DEPLOY_TAU_MAX_NM = 1.25
DEPLOY_TAU_SLEW_NM_PER_S = 12.0
DEPLOY_MAX_SWING_RAD = 1.2
DEPLOY_A_DAMP_MAX = 1.0                                                # unused channel (a_damp outputs are exactly 0), kept for the node's config schema
DEPLOY_A_DAMP_SLEW = 10.0
GATE_DISABLED_Z = 1.0e6                                                # OOD thresholds written to the bundle: gain 1 everywhere

# --- figures --------------------------------------------------------------------------------------------------------------
FIGURES_ENABLE = 1
FIGURE_DPI = 140
SCATTER_MAX_POINTS = 60_000
# ==============================================================================


# ==============================================================================
# 1. UTILITIES
# ==============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng() -> Dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] RNG state not restored ({exc})")


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def select_matched_dilations(window_len: int, kernel_size: int) -> Tuple[List[int], int]:
    """Dilations (2 convs per block) with receptive field 1 + 2 (k-1) sum(d) <= window_len."""
    step = 2 * (kernel_size - 1)
    max_sum = max(1, (window_len - 1) // step)
    dils: List[int] = []
    cur, d = 0, 1
    while cur + d <= max_sum:
        dils.append(d)
        cur += d
        d *= 2
    rem = max_sum - cur
    if rem > 0 and (not dils or rem >= max(1, dils[-1] // 2)):
        dils.append(rem)
    return dils, 1 + step * sum(dils)


def learning_rate_at(epoch_index: int, base_lr: float, min_lr: float, warmup: int, total: int) -> float:
    """Linear warm-up then cosine; epoch_index counts from 0. Recomputed every epoch, so RUN_EPOCHS may change between resumes."""
    min_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))
    if warmup > 0 and epoch_index < warmup:
        return base_lr * (epoch_index + 1) / warmup
    span = max(1, total - max(warmup, 0))
    progress = min(1.0, (epoch_index - max(warmup, 0)) / span)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


def horizon_weights(horizons: Sequence[int], center: int, sigma: float) -> np.ndarray:
    h = np.asarray(horizons, dtype=np.float64)
    w = np.ones_like(h) if sigma <= 0 else np.exp(-0.5 * ((h - center) / sigma) ** 2)
    return (w / w.mean()).astype(np.float32)


def unnormalize_x(z: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float, mode: str, knee_ratio: float) -> np.ndarray:
    """Inverse of the preprocess normalisation (z-score followed by soft_tanh / tanh / hard clip)."""
    z = np.asarray(z, dtype=np.float64).copy()
    if clip > 0.0 and mode == "soft_tanh":
        knee = clip * knee_ratio
        margin = max(clip - knee, 1e-8)
        a = np.abs(z)
        m = a > knee
        if np.any(m):
            u = np.clip((a[m] - knee) / margin, 0.0, 1.0 - 1e-6)
            z[m] = np.sign(z[m]) * (knee + margin * np.arctanh(u))
    elif clip > 0.0 and mode == "tanh":
        z = clip * np.arctanh(np.clip(z / clip, -(1.0 - 1e-6), 1.0 - 1e-6))
    return z * std + mean


def soft_tanh_inverse_torch(z: torch.Tensor, clip: float, knee_ratio: float) -> torch.Tensor:
    knee = clip * knee_ratio
    margin = max(clip - knee, 1e-8)
    a = z.abs()
    u = torch.clamp((a - knee) / margin, min=0.0, max=1.0 - 1e-6)
    atanh_u = 0.5 * torch.log((1.0 + u) / (1.0 - u))                      # torch.atanh has no ONNX opset-17 symbolic
    return torch.where(a > knee, torch.sign(z) * (knee + margin * atanh_u), z)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> Dict[str, Any]:
        return {"updates": self.updates, "decay": self.decay, "module": self.ema.state_dict()}

    def load_state_dict(self, s: Dict[str, Any]) -> None:
        self.updates = int(s.get("updates", 0))
        self.decay = float(s.get("decay", self.decay))
        self.ema.load_state_dict(s["module"])


# ==============================================================================
# 2. DATA
# ==============================================================================
def load_dataset(npz_path: Path, stats_path: Path) -> Dict[str, Any]:
    """Read norm_dataset.npz + norm_stats.json (schema 4.x written by preprocess_dataset_v5.py)."""
    if not npz_path.is_file() or not stats_path.is_file():
        raise SystemExit(f"[V5] data set not found: {npz_path}\n     run Training/preprocess_dataset_v5.py first (press Run in VS Code).")
    data = np.load(npz_path, allow_pickle=True)
    meta = json.loads(stats_path.read_text(encoding="utf-8"))
    names = list(meta["input_features"])
    win = dict(meta["window_config"])
    phys = dict(meta["physical_params"])
    x_mean = data["x_mean"].astype(np.float64)
    x_std = data["x_std"].astype(np.float64)
    y_mean = data["y_mean"].astype(np.float64)
    y_std = np.maximum(data["y_std"].astype(np.float64), 1e-6)
    eps_meta = {int(e["episode_id"]): e for e in meta.get("episodes_meta", [])}
    g = float(phys["g"])

    def need_bin_of(in3: np.ndarray) -> int:
        need = float(in3[1]) * g * float(np.hypot(in3[2], in3[3]))
        return int(np.searchsorted(np.asarray(NEED_EDGES_NM), need, side="right"))

    iv = [names.index(n) for n in SPEED_CHANNEL_NAMES if n in names]

    def gather(ids: List[int]) -> List[Dict[str, Any]]:
        out = []
        for i in ids:
            x = data[f"X_{i}"].astype(np.float32)
            y = ((data[f"Y_{i}"].astype(np.float64) - y_mean) / y_std).astype(np.float32)   # the npz stores physical units (N.m, rad, rad/s)
            in3 = data[f"in3_{i}"].astype(np.float32)
            taut = data[f"taut_mask_{i}"].astype(np.bool_) if f"taut_mask_{i}" in data else np.ones(len(y), np.bool_)
            if f"physics_state_{i}" not in data:
                raise SystemExit(f"[V5] physics_state_{i} missing in {npz_path.name}: the data set was written by a preprocess without the Lagrangian state")
            ps = data[f"physics_state_{i}"].astype(np.float32)
            m = eps_meta.get(i, {})
            if len(iv) == 2:
                v = unnormalize_x(x[:, iv], x_mean[iv], x_std[iv], win["x_clip"], win["x_clip_mode"], win["soft_clip_knee_ratio"])
                speed = np.hypot(v[:, 0], v[:, 1]).astype(np.float32)
            else:
                speed = np.zeros(len(x), np.float32)
            out.append({"id": i, "x": x, "y": y, "in3": in3, "ps": ps, "taut": taut, "speed": speed,
                        "need_bin": int(m["need_bin"]) if "need_bin" in m else need_bin_of(in3),
                        "traj": int(m.get("trajectory_type", 0))})
        return out

    ids = {k: [int(v) for v in data[f"{k}_ids"]] for k in ("train", "val", "test")}
    ds = {"names": names, "window": win, "physical": phys, "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std,
          "meta": meta, "ids": ids}
    for k in ("train", "val", "test"):
        ds[k] = gather(ids[k])
    return ds


class EpisodeStore:
    """GPU-resident, left-zero-padded episodes; windows are gathered by index (fast 64 @ 125 Hz, slow 125 @ stride 5)."""

    def __init__(self, episodes: List[Dict[str, Any]], fast_len: int, slow_len: int, slow_stride: int, horizons: Sequence[int],
                 device: torch.device, need_w: Sequence[float], fast_speed_ms: float, fast_w: float, alpha: float):
        self.device = device
        self.horizons = tuple(int(h) for h in horizons)
        self.max_h = max(self.horizons)
        self.min_steady = max(fast_len - 1, (slow_len - 1) * slow_stride)
        self.alpha = float(alpha)
        pad = self.min_steady
        in_dim, out_dim = episodes[0]["x"].shape[1], episodes[0]["y"].shape[1]
        cx, cy, cp, cb, cs, ct, cr, cq, ce = [], [], [], [], [], [], [], [], []
        in3_tab = []
        steady, cold, st_rng, co_rng, ep_w = [], [], [], [], []
        cursor = st_cur = co_cur = 0
        for ep in episodes:
            T = len(ep["x"])
            if T <= self.max_h + 1:
                continue
            xp = np.zeros((pad + T, in_dim), np.float32)
            xp[pad:] = ep["x"]
            yp = np.zeros((pad + T, out_dim), np.float32)
            yp[pad:] = ep["y"]
            pp = np.zeros((pad + T, 2), np.float32)
            pp[pad:] = ep["in3"][2:4]
            bp = np.full(pad + T, ep["need_bin"], np.int64)
            sp = np.zeros(pad + T, np.float32)
            sp[pad:] = ep["speed"]
            tp = np.zeros(pad + T, np.bool_)
            tp[pad:] = ep["taut"]
            rp = np.full(pad + T, -1, np.int32)
            rp[pad:] = np.arange(T, dtype=np.int32)                       # row inside the episode (-1 = padding)
            qp = np.zeros((pad + T, ep["ps"].shape[1]), np.float32)
            qp[pad:] = ep["ps"]                                            # Lagrangian state [q, dq, ddq] of the row (24)
            epi = np.full(pad + T, 0, np.int32)
            epi[pad:] = len(in3_tab)                                       # index into the per-episode parameter table
            in3_tab.append(ep["in3"])
            cx.append(xp), cy.append(yp), cp.append(pp), cb.append(bp), cs.append(sp), ct.append(tp), cr.append(rp), cq.append(qp), ce.append(epi)
            max_t = T - 1 - self.max_h                                    # last row whose whole horizon label exists
            valid_rows = np.flatnonzero(ep["taut"][: max_t + 1])
            s_rows = valid_rows[valid_rows >= self.min_steady]
            c_rows = valid_rows[valid_rows < self.min_steady]
            if len(c_rows):
                cold.append(cursor + pad + c_rows)
                co_rng.append((co_cur, len(c_rows)))
                co_cur += len(c_rows)
            if len(s_rows):
                steady.append(cursor + pad + s_rows)
                st_rng.append((st_cur, len(s_rows)))
                st_cur += len(s_rows)
                p95 = float(np.percentile(ep["speed"], 95)) if len(ep["speed"]) else 0.0
                w = float(len(s_rows)) ** self.alpha * float(need_w[ep["need_bin"]]) * (fast_w if p95 > fast_speed_ms else 1.0)
                ep_w.append(w)
            cursor += pad + T
        dev = device
        self.X = torch.from_numpy(np.concatenate(cx)).to(dev)
        self.Y = torch.from_numpy(np.concatenate(cy)).to(dev)
        self.R = torch.from_numpy(np.concatenate(cp)).to(dev)             # true (lx, ly) per row
        self.NB = torch.from_numpy(np.concatenate(cb)).to(dev)
        self.SPD = torch.from_numpy(np.concatenate(cs)).to(dev)
        self.ROW = torch.from_numpy(np.concatenate(cr)).to(dev)
        self.PS = torch.from_numpy(np.concatenate(cq)).to(dev)             # physics state per row (float32; cast to float64 for the dynamics)
        self.EPI = torch.from_numpy(np.concatenate(ce)).to(dev)
        self.IN3 = torch.from_numpy(np.stack(in3_tab)).to(dev)             # (n_episodes, 10) [mq, mp, lx, ly, lz, l, g, Ixx, Iyy, Izz]
        self.steady = torch.from_numpy(np.concatenate(steady)).to(dev) if steady else torch.empty(0, dtype=torch.long, device=dev)
        self.cold = torch.from_numpy(np.concatenate(cold)).to(dev) if cold else torch.empty(0, dtype=torch.long, device=dev)
        self.st_start = torch.tensor([r[0] for r in st_rng], device=dev, dtype=torch.long)
        self.st_len = torch.tensor([r[1] for r in st_rng], device=dev, dtype=torch.long)
        self.co_start = torch.tensor([r[0] for r in co_rng], device=dev, dtype=torch.long)
        self.co_len = torch.tensor([r[1] for r in co_rng], device=dev, dtype=torch.long)
        self.ep_weight = torch.tensor(ep_w, device=dev, dtype=torch.float32)
        self.fast_off = torch.arange(-(fast_len - 1), 1, device=dev)
        self.slow_off = torch.arange(-(slow_len - 1) * slow_stride, 1, slow_stride, device=dev)
        self.h_off = torch.tensor(self.horizons, device=dev)

    def _pick(self, pool: torch.Tensor, starts: torch.Tensor, lens: torch.Tensor, weights: Optional[torch.Tensor], n: int, power: float = 1.0) -> torch.Tensor:
        if n <= 0 or len(pool) == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        w = weights if weights is not None and len(weights) == len(lens) else lens.float().pow(self.alpha)
        ep = torch.multinomial(w, n, replacement=True)
        ln = lens[ep]
        off = torch.minimum((torch.rand(n, device=self.device).pow(power) * ln.float()).long(), ln - 1)
        return pool[starts[ep] + off]

    def sample(self, n: int, cold_prob: float, cold_power: float = 1.0) -> torch.Tensor:
        n_cold = int(round(n * cold_prob)) if len(self.cold) else 0
        s = self._pick(self.steady, self.st_start, self.st_len, self.ep_weight, n - n_cold)
        c = self._pick(self.cold, self.co_start, self.co_len, None, n_cold, cold_power)
        both = torch.cat([s, c])
        return both[torch.randperm(len(both), device=self.device)]

    def eval_indices(self, stride: int, cold: bool) -> torch.Tensor:
        pool = self.cold if cold else self.steady
        return pool[:: max(1, int(stride))]

    def fetch(self, idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        fp = idx[:, None] + self.fast_off[None, :]
        sp = idx[:, None] + self.slow_off[None, :]
        tp = idx[:, None] + self.h_off[None, :]
        return {"xf": self.X[fp].transpose(1, 2).contiguous(), "xs": self.X[sp].transpose(1, 2).contiguous(),
                "y_tau": self.Y[tp, :2], "y_sw": self.Y[idx, 2:6], "y_off": self.R[idx], "nb": self.NB[idx], "spd": self.SPD[idx],
                "row": self.ROW[idx], "cold": (self.ROW[idx] < self.min_steady).float(),
                "ps": self.PS[idx], "in3": self.IN3[self.EPI[idx]]}


# ==============================================================================
# 3. MODEL: dual-rate causal TCN + structured observer heads
# ==============================================================================
class ChannelLayerNorm1d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        return self.ln(x_t)


class CausalConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, dilation: int):
        super().__init__()
        self.kernel_size, self.dilation = k, dilation
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)) if self.pad > 0 else x)


class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1, self.norm1, self.act1, self.drop1 = CausalConv1d(c_in, c_out, k, dilation), ChannelLayerNorm1d(c_out), nn.SiLU(), nn.Dropout(dropout)
        self.conv2, self.norm2, self.act2, self.drop2 = CausalConv1d(c_out, c_out, k, dilation), ChannelLayerNorm1d(c_out), nn.SiLU(), nn.Dropout(dropout)
        self.downsample = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.norm1(self.conv1(x))))
        h = self.drop2(self.act2(self.norm2(self.conv2(h))))
        return h + (self.downsample(x) if self.downsample is not None else x)


class CausalTCNEncoder(nn.Module):
    def __init__(self, c_in: int, hidden: int, dilations: Sequence[int], k: int, dropout: float):
        super().__init__()
        blocks, c = [], c_in
        for d in dilations:
            blocks.append(TemporalBlock(c, hidden, k, d, dropout))
            c = hidden
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x[:, :, -1]


class StructuredObserverTCN(nn.Module):
    """
    Dual-rate causal TCN encoders -> gated fusion + FiLM(mp, L) -> heads:
      payload_pred (B, 4)      normalised [alpha, beta, d_alpha, d_beta] (yaw-free)
      offset_pred  (B, 2)      r_hat / OFFSET_SCALE_M, r_hat = OFFSET_MAX tanh(OFFSET_SCALE o / OFFSET_MAX) [m]
      comp_pred    (B, nh, 4)  [tau_x, tau_y, 0, 0] normalised with (y_mean, y_std); the two zero channels keep the node's layout
    tau(h) = r_hat x T_psi + RESIDUAL_MAX tanh(res_head)(h);   tau_x = -ly Tz + lz Ty,  tau_y = lx Tz - lz Tx.
    """
    HEAD_OUTPUT_NAMES = ("comp_pred_norm", "payload_pred_norm", "offset_pred_norm")

    def __init__(self, in_dim: int, fast_dil: Sequence[int], slow_dil: Sequence[int], ctx_idx: Sequence[int], input_mask: np.ndarray,
                 ctx_mean: np.ndarray, ctx_std: np.ndarray, y_mean_tau: np.ndarray, y_std_tau: np.ndarray, mq_g: float, lz: float,
                 x_clip: float, knee_ratio: float, fast_ch: int, slow_ch: int, fusion_dim: int, kernel: int, dropout: float,
                 horizons: Sequence[int], offset_scale: float, offset_max: float, residual_max: float):
        super().__init__()
        self.in_dim, self.horizons = int(in_dim), tuple(int(h) for h in horizons)
        self.fast_dilations, self.slow_dilations = list(fast_dil), list(slow_dil)
        self.fast_ch, self.slow_ch, self.fusion_dim, self.kernel_size = int(fast_ch), int(slow_ch), int(fusion_dim), int(kernel)
        self.ctx_idx = [int(i) for i in ctx_idx]                       # [T_x, T_y, T_z, mp, L] positions in the feature vector
        self.x_clip, self.knee_ratio = float(x_clip), float(knee_ratio)
        self.lz, self.offset_scale, self.offset_max, self.residual_max = float(lz), float(offset_scale), float(offset_max), float(residual_max)
        self.n_h = len(self.horizons)
        self.register_buffer("input_mask", torch.as_tensor(input_mask, dtype=torch.float32))
        self.register_buffer("ctx_mean", torch.as_tensor(ctx_mean, dtype=torch.float32))
        self.register_buffer("ctx_std", torch.as_tensor(ctx_std, dtype=torch.float32))
        self.register_buffer("y_mean_tau", torch.as_tensor(y_mean_tau, dtype=torch.float32))
        self.register_buffer("y_std_tau", torch.as_tensor(y_std_tau, dtype=torch.float32))
        self.register_buffer("mq_g", torch.tensor(float(mq_g)))
        self.fast_encoder = CausalTCNEncoder(in_dim, fast_ch, fast_dil, kernel, dropout)
        self.slow_encoder = CausalTCNEncoder(in_dim, slow_ch, slow_dil, kernel, dropout)
        self.fast_proj, self.slow_proj = nn.Linear(fast_ch, fusion_dim), nn.Linear(slow_ch, fusion_dim)
        self.fusion_gate = nn.Linear(fast_ch + slow_ch, fusion_dim)
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.physics_film = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2 * fusion_dim))
        nn.init.zeros_(self.physics_film[-1].weight)
        nn.init.zeros_(self.physics_film[-1].bias)
        self.fusion_drop = nn.Dropout(dropout)
        self.payload_head = nn.Sequential(nn.Linear(fusion_dim, 48), nn.SiLU(), nn.Linear(48, 4))
        self.offset_head = nn.Sequential(nn.Linear(slow_ch + fusion_dim, 48), nn.SiLU(), nn.Linear(48, 2))
        self.res_head = nn.Sequential(nn.Linear(fusion_dim + 4 + 2, 64), nn.SiLU(), nn.Linear(64, self.n_h * 2))
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)

    def heads(self, hf: torch.Tensor, hs: torch.Tensor, ctx: torch.Tensor) -> Dict[str, torch.Tensor]:
        gate = torch.sigmoid(self.fusion_gate(torch.cat([hf, hs], -1)))
        fused = self.fusion_norm(gate * self.fast_proj(hf) + (1.0 - gate) * self.slow_proj(hs))
        gamma, beta = torch.split(self.physics_film(ctx[:, 3:5]), self.fusion_dim, -1)
        feat = self.fusion_drop(F.silu((1.0 + gamma) * fused + beta))
        payload = self.payload_head(feat)
        o_raw = self.offset_head(torch.cat([hs, feat], -1))
        r_hat = self.offset_max * torch.tanh(self.offset_scale * o_raw / self.offset_max)               # metres
        t_unit = soft_tanh_inverse_torch(ctx[:, :3], self.x_clip, self.knee_ratio) * self.ctx_std + self.ctx_mean
        T = t_unit * self.mq_g                                                                          # N, yaw-free
        tau_ff = torch.stack([-r_hat[:, 1] * T[:, 2] + self.lz * T[:, 1], r_hat[:, 0] * T[:, 2] - self.lz * T[:, 0]], -1)
        res = self.residual_max * torch.tanh(self.res_head(torch.cat([feat, payload, o_raw], -1)).view(-1, self.n_h, 2))
        tau_phys = tau_ff.unsqueeze(1) + res
        tau_norm = (tau_phys - self.y_mean_tau) / self.y_std_tau
        comp = torch.cat([tau_norm, torch.zeros_like(tau_norm)], -1)
        return {"comp": comp, "payload": payload, "offset": r_hat / self.offset_scale, "res": res, "tau_ff": tau_ff}

    def forward_heads(self, hf: torch.Tensor, hs: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        o = self.heads(hf, hs, ctx)
        return o["comp"], o["payload"], o["offset"]

    def forward_full(self, x_fast: torch.Tensor, x_slow: torch.Tensor) -> Dict[str, torch.Tensor]:
        m = self.input_mask.view(1, -1, 1)
        hf = self.fast_encoder(x_fast * m)
        hs = self.slow_encoder(x_slow * m)
        return self.heads(hf, hs, x_fast[:, self.ctx_idx, -1])

    def forward(self, x_fast: torch.Tensor, x_slow: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        o = self.forward_full(x_fast, x_slow)
        return o["comp"], o["payload"], o["offset"]


# ==============================================================================
# 4. O(1) STREAMING INFERENCE + ONNX (same convention as the deployed node: states = conv ring buffers per slow phase)
# ==============================================================================
class StreamingConv:
    def __init__(self, layer: CausalConv1d):
        self.weight = layer.conv.weight.detach()
        self.bias = layer.conv.bias.detach()
        self.in_ch, self.k, self.d = self.weight.shape[1], layer.kernel_size, layer.dilation
        self.buf_len = (self.k - 1) * self.d + 1
        self.buf: Optional[torch.Tensor] = None

    def reset(self, device: torch.device) -> None:
        self.buf = torch.zeros((self.in_ch, self.buf_len), device=device)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        if self.buf_len > 1:
            self.buf[:, :-1] = self.buf[:, 1:].clone()
        self.buf[:, -1] = x_t
        return torch.einsum("ock,ck->o", self.weight, self.buf[:, 0:: self.d]) + self.bias


class StreamingBlock:
    def __init__(self, blk: TemporalBlock):
        self.blk = blk
        self.c1, self.c2 = StreamingConv(blk.conv1), StreamingConv(blk.conv2)
        self.ds_w = blk.downsample.weight.detach().squeeze(-1) if blk.downsample is not None else None
        self.ds_b = blk.downsample.bias.detach() if blk.downsample is not None else None

    def reset(self, device: torch.device) -> None:
        self.c1.reset(device)
        self.c2.reset(device)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.blk.act1(self.blk.norm1.step(self.c1.step(x_t)))
        h = self.blk.act2(self.blk.norm2.step(self.c2.step(h)))
        res = (self.ds_w @ x_t + self.ds_b) if self.ds_w is not None else x_t
        return h + res


class StreamingEncoder:
    def __init__(self, enc: CausalTCNEncoder):
        self.blocks = [StreamingBlock(b) for b in enc.blocks]

    def reset(self, device: torch.device) -> None:
        for b in self.blocks:
            b.reset(device)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x_t = b.step(x_t)
        return x_t


class StreamingModel:
    """Reference O(1) streaming (python loop, no ONNX); its zero-history warm-up reproduces the zero-padded batch windows."""

    def __init__(self, model: StructuredObserverTCN, fast_len: int, slow_len: int, slow_stride: int):
        model.eval()
        self.model, self.fast_len, self.slow_len, self.stride = model, int(fast_len), int(slow_len), int(slow_stride)
        self.fast = StreamingEncoder(model.fast_encoder)
        self.slow = [StreamingEncoder(model.slow_encoder) for _ in range(self.stride)]
        self.tick = 0

    @torch.no_grad()
    def reset(self, device: torch.device) -> None:
        self.fast.reset(device)
        for s in self.slow:
            s.reset(device)
        z = torch.zeros(self.model.in_dim, device=device)
        for _ in range(self.fast_len):
            self.fast.step(z)
        for s in self.slow:
            for _ in range(self.slow_len):
                s.step(z)
        self.tick = 0

    @torch.no_grad()
    def step(self, x_t: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x_enc = x_t * self.model.input_mask
        hf = self.fast.step(x_enc).unsqueeze(0)
        hs = self.slow[self.tick % self.stride].step(x_enc).unsqueeze(0)
        self.tick += 1
        outs = self.model.forward_heads(hf, hs, x_t[self.model.ctx_idx].unsqueeze(0))
        return tuple(o[0] for o in outs)


class StreamingONNXWrapper(nn.Module):
    """One tick: inputs (x_t, slow_phase, ring buffers) -> outputs (heads, slow_phase_next, ring buffers next)."""

    def __init__(self, model: StructuredObserverTCN, fast_len: int, slow_len: int, slow_stride: int):
        super().__init__()
        self.model, self.fast_len, self.slow_len, self.slow_stride = model, int(fast_len), int(slow_len), int(slow_stride)
        self.fast_specs: List[Dict[str, int]] = []
        self.slow_specs: List[Dict[str, int]] = []

        def register(enc: CausalTCNEncoder, prefix: str, specs: List[Dict[str, int]]) -> None:
            for bi, blk in enumerate(enc.blocks):
                for ci, layer in enumerate((blk.conv1, blk.conv2)):
                    w = layer.conv.weight.detach()
                    c_out, c_in, k = w.shape
                    self.register_buffer(f"{prefix}_b{bi}_c{ci}_w", w.reshape(c_out, c_in * k).t().contiguous())
                    self.register_buffer(f"{prefix}_b{bi}_c{ci}_b", layer.conv.bias.detach().clone())
                    specs.append({"block": bi, "conv": ci, "in_ch": int(c_in), "out_ch": int(c_out), "k": int(k), "d": int(layer.dilation),
                                  "buf_len": int((k - 1) * layer.dilation + 1)})
                if blk.downsample is not None:
                    self.register_buffer(f"{prefix}_b{bi}_ds_w", blk.downsample.weight.detach().squeeze(-1).t().contiguous())
                    self.register_buffer(f"{prefix}_b{bi}_ds_b", blk.downsample.bias.detach().clone())

        register(model.fast_encoder, "fast", self.fast_specs)
        register(model.slow_encoder, "slow", self.slow_specs)
        self.register_buffer("ctx_index", torch.tensor(model.ctx_idx, dtype=torch.long))
        self.n_fast, self.n_slow = len(self.fast_specs), len(self.slow_specs)

    def _conv(self, x_t: torch.Tensor, buf: torch.Tensor, prefix: str, s: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        nxt = torch.cat([buf[:, :, 1:], x_t.unsqueeze(-1)], 2) if s["buf_len"] > 1 else x_t.unsqueeze(-1)
        taps = nxt[:, :, 0:: s["d"]]
        w, b = getattr(self, f"{prefix}_b{s['block']}_c{s['conv']}_w"), getattr(self, f"{prefix}_b{s['block']}_c{s['conv']}_b")
        return torch.matmul(taps.reshape(-1, s["in_ch"] * s["k"]), w) + b, nxt

    def _encoder(self, x_t: torch.Tensor, enc: CausalTCNEncoder, prefix: str, specs: List[Dict[str, int]], bufs: Sequence[torch.Tensor]):
        h, out = x_t, []
        for bi, blk in enumerate(enc.blocks):
            y1, n1 = self._conv(h, bufs[2 * bi], prefix, specs[2 * bi])
            h1 = blk.act1(blk.norm1.step(y1))
            y2, n2 = self._conv(h1, bufs[2 * bi + 1], prefix, specs[2 * bi + 1])
            h2 = blk.act2(blk.norm2.step(y2))
            out += [n1, n2]
            res = (torch.matmul(h, getattr(self, f"{prefix}_b{bi}_ds_w")) + getattr(self, f"{prefix}_b{bi}_ds_b")) if blk.downsample is not None else h
            h = h2 + res
        return h, out

    @torch.no_grad()
    def initial_states(self, device: torch.device) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        ref = StreamingModel(self.model, self.fast_len, self.slow_len, self.slow_stride)
        ref.reset(device)
        fast, slow = [], []
        for blk in ref.fast.blocks:
            fast += [blk.c1.buf.unsqueeze(0).contiguous(), blk.c2.buf.unsqueeze(0).contiguous()]
        for bi in range(len(self.model.slow_encoder.blocks)):
            slow.append(torch.stack([ref.slow[p].blocks[bi].c1.buf for p in range(self.slow_stride)]).unsqueeze(0).contiguous())
            slow.append(torch.stack([ref.slow[p].blocks[bi].c2.buf for p in range(self.slow_stride)]).unsqueeze(0).contiguous())
        return torch.zeros((), dtype=torch.long, device=device), fast, slow

    def io_names(self) -> Tuple[List[str], List[str]]:
        ins = ["x_t", "slow_phase"] + [f"fast_buf_{i}" for i in range(self.n_fast)] + [f"slow_buf_{i}" for i in range(self.n_slow)]
        outs = list(self.model.HEAD_OUTPUT_NAMES) + ["slow_phase_next"] + [f"fast_buf_{i}_next" for i in range(self.n_fast)] \
            + [f"slow_buf_{i}_next" for i in range(self.n_slow)]
        return ins, outs

    def forward(self, x_t: torch.Tensor, slow_phase: torch.Tensor, *bufs: torch.Tensor):
        fb, sb = bufs[: self.n_fast], bufs[self.n_fast:]
        x_enc = x_t * self.model.input_mask.view(1, -1)
        hf, fast_next = self._encoder(x_enc, self.model.fast_encoder, "fast", self.fast_specs, fb)
        act = [b[:, slow_phase, :, :] for b in sb]
        hs, act_next = self._encoder(x_enc, self.model.slow_encoder, "slow", self.slow_specs, act)
        pm = (torch.arange(self.slow_stride, device=slow_phase.device) == slow_phase).view(1, self.slow_stride, 1, 1)
        slow_next = [torch.where(pm, n.unsqueeze(1), o) for n, o in zip(act_next, sb)]
        heads = self.model.forward_heads(hf, hs, torch.index_select(x_t, 1, self.ctx_index))
        return (*heads, torch.remainder(slow_phase + 1, self.slow_stride), *fast_next, *slow_next)


@torch.no_grad()
def export_and_verify_onnx(model: StructuredObserverTCN, x_episode: np.ndarray, fast_len: int, slow_len: int, slow_stride: int,
                           out_dir: Path) -> Dict[str, Any]:
    """Exports the streaming graph; checks (1) torch ring-buffer graph == batch model on steady windows, (2) ORT == torch graph."""
    model = model.cpu().eval()
    wrapper = StreamingONNXWrapper(model, fast_len, slow_len, slow_stride).eval()
    dev = torch.device("cpu")
    phase0, fast0, slow0 = wrapper.initial_states(dev)
    min_steady = max(fast_len - 1, (slow_len - 1) * slow_stride)
    n_steps = min(len(x_episode), min_steady + STREAM_CHECK_EXTRA_STEPS)
    if n_steps <= min_steady:
        raise ValueError(f"episode too short for the streaming check: {len(x_episode)} rows, need > {min_steady}")
    fo = np.arange(-(fast_len - 1), 1)
    so = np.arange(-(slow_len - 1) * slow_stride, 1, slow_stride)
    xp = np.concatenate([np.zeros((min_steady, x_episode.shape[1]), np.float32), x_episode[:n_steps].astype(np.float32)])
    n_head = len(model.HEAD_OUTPUT_NAMES)
    phase, bufs = phase0, [*fast0, *slow0]
    d_batch = 0.0
    for t in range(n_steps):
        x_t = torch.from_numpy(x_episode[t]).float().view(1, -1)
        outs = wrapper(x_t, phase, *bufs)
        phase, bufs = outs[n_head], list(outs[n_head + 1:])
        if t % 7 == 0:                                                # cold-start windows (zero history) included
            xf = torch.from_numpy(xp[min_steady + t + fo]).float().t().unsqueeze(0)
            xs = torch.from_numpy(xp[min_steady + t + so]).float().t().unsqueeze(0)
            ref = model(xf, xs)
            d_batch = max(d_batch, *[float((a - b).abs().max()) for a, b in zip(outs[:n_head], ref)])
    if d_batch >= STREAM_CHECK_TOL:
        raise AssertionError(f"streaming graph != batch model: max|diff| {d_batch:.3e}")
    in_names, out_names = wrapper.io_names()
    onnx_path = out_dir / f"{ONNX_STEM}.onnx"
    init_path = out_dir / f"{ONNX_STEM}_init.npz"
    init = {"slow_phase": phase0.numpy()}
    init.update({f"fast_buf_{i}": b.numpy() for i, b in enumerate(fast0)})
    init.update({f"slow_buf_{i}": b.numpy() for i, b in enumerate(slow0)})
    np.savez(init_path, **init)
    dyn = {n: {0: "batch"} for n in in_names + out_names if "slow_phase" not in n}
    torch.onnx.export(wrapper, (torch.from_numpy(x_episode[0]).float().view(1, -1), phase0, *fast0, *slow0), str(onnx_path),
                      input_names=in_names, output_names=out_names, opset_version=ONNX_OPSET, dynamic_axes=dyn)
    d_ort, ms = None, None
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        print("[WARN] onnxruntime missing: ORT equivalence not checked")
    else:
        so_ = ort.SessionOptions()
        so_.intra_op_num_threads = so_.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so_, providers=["CPUExecutionProvider"])
        t_phase, t_bufs = phase0.clone(), [b.clone() for b in [*fast0, *slow0]]
        o_phase, o_bufs = phase0.numpy().copy(), [b.numpy().copy() for b in [*fast0, *slow0]]
        d_ort = 0.0
        for t in range(n_steps):
            x_t = torch.from_numpy(x_episode[t]).float().view(1, -1)
            to = wrapper(x_t, t_phase, *t_bufs)
            t_phase, t_bufs = to[n_head], list(to[n_head + 1:])
            feed = {"x_t": x_t.numpy(), "slow_phase": o_phase, **{n: b for n, b in zip(in_names[2:], o_bufs)}}
            oo = sess.run(None, feed)
            d_ort = max(d_ort, *[float(np.max(np.abs(a.numpy() - b))) for a, b in zip(to, oo)])
            o_phase, o_bufs = oo[n_head], list(oo[n_head + 1:])
        if d_ort >= STREAM_CHECK_TOL:
            raise AssertionError(f"ORT != torch streaming graph: max|diff| {d_ort:.3e}")
        feed = {"x_t": x_episode[0].astype(np.float32).reshape(1, -1), "slow_phase": phase0.numpy().copy(),
                **{n: init[n].copy() for n in in_names[2:]}}
        t0 = time.perf_counter()
        for i in range(CPU_BENCHMARK_STEPS):
            feed["x_t"] = x_episode[i % n_steps].astype(np.float32).reshape(1, -1)
            oo = sess.run(None, feed)
            feed["slow_phase"] = oo[n_head]
            for j, n in enumerate(in_names[2:]):
                feed[n] = oo[n_head + 1 + j]
        ms = (time.perf_counter() - t0) * 1e3 / CPU_BENCHMARK_STEPS
    print(f"[ONNX] {onnx_path.name} | streaming-vs-batch max|diff| {d_batch:.2e} | ORT-vs-torch "
          f"{'n/a' if d_ort is None else f'{d_ort:.2e}'} | ORT 1 thread {'n/a' if ms is None else f'{ms:.3f}'} ms/tick (host, not Raspberry Pi)")
    return {"onnx": str(onnx_path), "init": str(init_path), "streaming_vs_batch_max_diff": d_batch, "ort_vs_torch_max_diff": d_ort,
            "ort_1thread_ms_per_tick": ms, "n_state_buffers": len(in_names) - 2}


# ==============================================================================
# 5. TRAINING STEP, EVALUATION, FLIGHT-WIRING CHECK
# ==============================================================================
class TauScaler:
    """Linear z-space equivalent of multiplying the applied torque by s: z' = s z + (s - 1) mean / std (soft-clip ignored; tau channels rarely clip)."""

    def __init__(self, ds: Dict[str, Any], device: torch.device):
        self.ti = [ds["names"].index(n) for n in TAU_CHANNEL_NAMES]
        self.mu_sd = torch.as_tensor(ds["x_mean"][self.ti] / ds["x_std"][self.ti], dtype=torch.float32, device=device)

    def apply(self, b: Dict[str, torch.Tensor], s: torch.Tensor) -> Dict[str, torch.Tensor]:
        """s: (B,) scale per window; modifies the (freshly gathered) window tensors of b in place and returns b."""
        for k in ("xf", "xs"):
            b[k][:, self.ti, :] = s.view(-1, 1, 1) * b[k][:, self.ti, :] + (s - 1.0).view(-1, 1, 1) * self.mu_sd.view(1, -1, 1)
        return b

    def augment_cold(self, b: Dict[str, torch.Tensor], prob: float, min_scale: float) -> Dict[str, torch.Tensor]:
        if prob <= 0.0:
            return b
        n = len(b["cold"])
        pick = (b["cold"] > 0.5) & (torch.rand(n, device=b["cold"].device) < prob)
        if not bool(pick.any()):
            return b
        s = torch.ones(n, device=b["cold"].device)
        s[pick] = min_scale + (1.0 - min_scale) * torch.rand(int(pick.sum()), device=b["cold"].device)
        return self.apply(b, s)

    def fixed(self, scale: float):
        return lambda b: self.apply(b, torch.full((len(b["cold"]),), float(scale), device=b["cold"].device))


def huber(x: torch.Tensor, delta: float) -> torch.Tensor:
    a = x.abs()
    return torch.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


_DYN = None


def dynamics_fn():
    """quad_payload_dynamics from Training/dynamics_torch.py (auto-generated from the MATLAB Lagrangian), imported on first use."""
    global _DYN
    if _DYN is None:
        from dynamics_torch import quad_payload_dynamics  # noqa: PLC0415
        _DYN = quad_payload_dynamics
    return _DYN


def physics_torque_pair(r_hat_m: torch.Tensor, ps: torch.Tensor, in3: torch.Tensor, nominal: Dict[str, float]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full-model hook-moment torque (x, y) [N.m] at the measured state ps for the offset r_hat_m (differentiable) and for the true offset in in3.
    Same formula as preprocess_dataset_v3.compute_tau_comp: tau = B[3:6, 1:4]^-1 (Q_full - Q_nom)[3:6], Q = M ddq + C dq + G."""
    n = r_hat_m.shape[0]
    ps, in3 = ps.double(), in3.double()
    in3_hat = torch.cat([in3[:, :2], r_hat_m.double(), in3[:, 4:]], dim=1)
    in3_nom = in3.clone()
    in3_nom[:, 1], in3_nom[:, 2], in3_nom[:, 3] = nominal["mp_nom"], nominal["lx_nom"], nominal["ly_nom"]
    in3_all = torch.cat([in3_hat, in3, in3_nom], dim=0)
    ps3 = ps.repeat(3, 1)
    q, dq, ddq = ps3[:, :8], ps3[:, 8:16], ps3[:, 16:24]
    M, C, G, B = dynamics_fn()(q, dq, in3_all)
    Q = torch.bmm(M, ddq.unsqueeze(-1)).squeeze(-1) + torch.bmm(C, dq.unsqueeze(-1)).squeeze(-1) + G
    Qh, Qt, Qn = Q[:n], Q[n:2 * n], Q[2 * n:]
    tau_h = torch.linalg.solve(B[:n, 3:6, 1:4], (Qh[:, 3:6] - Qn[:, 3:6]).unsqueeze(-1)).squeeze(-1)[:, :2]
    tau_t = torch.linalg.solve(B[n:2 * n, 3:6, 1:4], (Qt[:, 3:6] - Qn[:, 3:6]).unsqueeze(-1)).squeeze(-1)[:, :2]
    return tau_h, tau_t


def compute_loss(model: StructuredObserverTCN, b: Dict[str, torch.Tensor], hw: torch.Tensor, bin_w: torch.Tensor, cfg: Dict[str, Any],
                 use_phys: bool = False) -> Tuple[torch.Tensor, Dict[str, float]]:
    o = model.forward_full(b["xf"], b["xs"])
    d = cfg["huber_delta"]
    tau_err = huber(o["comp"][..., :2] - b["y_tau"], d).mean(-1)                       # (B, nh)
    ew = 1.0 + (cfg["early_loss_weight"] - 1.0) * b["cold"]                           # (B,) extra weight of the take-off (cold) windows
    w = hw.view(1, -1) * (bin_w[b["nb"]] * ew).view(-1, 1)
    l_tau = (tau_err * w).sum() / w.sum()
    l_sw = (huber(o["payload"] - b["y_sw"], d).mean(-1) * ew).sum() / ew.sum()
    l_off = (huber(o["offset"] - b["y_off"] / cfg["offset_scale"], d).mean(-1) * ew).sum() / ew.sum()
    l_res = ((o["res"] / cfg["residual_max"]) ** 2).mean()
    total = cfg["w_tau"] * l_tau + cfg["w_swing"] * l_sw + cfg["w_offset"] * l_off + cfg["w_residual"] * l_res
    parts = {"tau": float(l_tau), "swing": float(l_sw), "offset": float(l_off), "res": float(l_res)}
    if use_phys and cfg["w_phys"] > 0.0:
        k = min(int(cfg["phys_batch_rows"]), len(b["ps"]))
        tau_h, tau_t = physics_torque_pair(o["offset"][:k] * cfg["offset_scale"], b["ps"][:k], b["in3"][:k], cfg["nominal"])
        l_ph = huber((tau_h - tau_t) / cfg["phys_scale_nm"], cfg["huber_delta"]).mean()
        if torch.isfinite(l_ph):
            parts["total"] = float(total) + cfg["w_phys"] * float(l_ph)                # logged on the average-weight basis
            total = total + cfg["w_phys"] * cfg["phys_every_n_steps"] * l_ph      # x N: the term acts on 1 step of N, keep its average weight w_phys
            parts["phys"] = float(l_ph)
            return total, parts
    parts["total"] = float(total)
    return total, parts


@torch.no_grad()
def predict(model: StructuredObserverTCN, store: EpisodeStore, idx: torch.Tensor, nrm: Dict[str, np.ndarray], batch: int, xform=None) -> Dict[str, np.ndarray]:
    model.eval()
    ymt, yst = nrm["y_mean"], nrm["y_std"]
    acc: Dict[str, List[np.ndarray]] = {k: [] for k in ("tau_p", "tau_t", "sw_p", "sw_t", "off_p", "off_t", "nb", "spd", "row")}
    for s in range(0, len(idx), batch):
        b = store.fetch(idx[s: s + batch])
        if xform is not None:
            b = xform(b)
        comp, pay, off = model(b["xf"], b["xs"])
        acc["tau_p"].append((comp[..., :2].cpu().numpy() * yst[:2] + ymt[:2]))
        acc["tau_t"].append((b["y_tau"].cpu().numpy() * yst[:2] + ymt[:2]))
        acc["sw_p"].append(pay.cpu().numpy() * yst[2:6] + ymt[2:6])
        acc["sw_t"].append(b["y_sw"].cpu().numpy() * yst[2:6] + ymt[2:6])
        acc["off_p"].append(off.cpu().numpy() * OFFSET_SCALE_M)
        acc["off_t"].append(b["y_off"].cpu().numpy())
        acc["nb"].append(b["nb"].cpu().numpy())
        acc["spd"].append(b["spd"].cpu().numpy())
        acc["row"].append(b["row"].cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in acc.items()}


def r2(t: np.ndarray, p: np.ndarray) -> float:
    var = float(((t - t.mean()) ** 2).sum())
    return float(1.0 - ((t - p) ** 2).sum() / var) if var > 1e-12 else float("nan")


def metrics_from(P: Dict[str, np.ndarray], nrm: Dict[str, np.ndarray], h_index: int) -> Dict[str, Any]:
    """Pooled / per-need-bin / per-speed-bin metrics. Angles in degrees, torques in N.m, offsets in m."""
    if len(P["nb"]) == 0:
        return {"n": 0}
    yst = nrm["y_std"]
    tau_p, tau_t = P["tau_p"][:, h_index, :], P["tau_t"][:, h_index, :]
    ang_e = np.degrees(P["sw_p"][:, :2] - P["sw_t"][:, :2])
    rate_e = P["sw_p"][:, 2:4] - P["sw_t"][:, 2:4]
    rms = lambda a: float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")  # noqa: E731
    red = lambda tp, tt: float(1.0 - rms(tp - tt) / max(rms(tt), 1e-12)) if tt.size else float("nan")  # noqa: E731
    out: Dict[str, Any] = {
        "n": int(len(P["nb"])),
        "angle_rmse_deg": rms(ang_e), "alpha_rmse_deg": rms(ang_e[:, 0]), "beta_rmse_deg": rms(ang_e[:, 1]), "rate_rmse_rad_s": rms(rate_e),
        "angle_true_rms_deg": rms(np.degrees(P["sw_t"][:, :2])),
        "tau_rmse_nm": rms(tau_p - tau_t), "tau_true_rms_nm": rms(tau_t), "tau_reduction_vs_zero": red(tau_p, tau_t),
        "tau_axis_reduction": [red(tau_p[:, a], tau_t[:, a]) for a in range(2)],
        "offset_r2": [r2(P["off_t"][:, a], P["off_p"][:, a]) for a in range(2)],
        "offset_mae_m": [float(np.mean(np.abs(P["off_t"][:, a] - P["off_p"][:, a]))) for a in range(2)],
        "tau_rmse_by_horizon_nm": [rms(P["tau_p"][:, h, :] - P["tau_t"][:, h, :]) for h in range(P["tau_p"].shape[1])],
        # normalised terms of the checkpoint score
        "swing_nrmse": rms((P["sw_p"] - P["sw_t"]) / yst[2:6]), "tau_nrmse": rms((tau_p - tau_t) / yst[:2]),
        "offset_nrmse": rms((P["off_p"] - P["off_t"]) / OFFSET_SCALE_M),
    }
    out["by_need_bin"] = {}
    for k in np.unique(P["nb"]):
        m = P["nb"] == k
        out["by_need_bin"][int(k)] = {"n": int(m.sum()), "tau_reduction_vs_zero": red(tau_p[m], tau_t[m]), "tau_true_rms_nm": rms(tau_t[m]),
                                      "tau_pred_rms_nm": rms(tau_p[m]), "angle_rmse_deg": rms(ang_e[m])}
    out["by_speed_bin"] = []
    edges = SPEED_BIN_EDGES_MS
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (P["spd"] >= lo) & (P["spd"] < hi)
        if m.sum() >= 50:
            out["by_speed_bin"].append({"lo": lo, "hi": hi, "n": int(m.sum()), "angle_rmse_deg": rms(ang_e[m]), "tau_reduction_vs_zero": red(tau_p[m], tau_t[m])})
    return out


def score_of(steady: Dict[str, Any], cold: Dict[str, Any], cold_stress: Optional[Dict[str, Any]] = None) -> float:
    def one(m: Dict[str, Any]) -> float:
        return SCORE_W_SWING * m["swing_nrmse"] + SCORE_W_TAU * m["tau_nrmse"] + SCORE_W_OFFSET * m["offset_nrmse"]
    if steady.get("n", 0) == 0:
        return float("inf")
    if cold.get("n", 0) == 0:
        return one(steady)
    cold_part = one(cold)
    if cold_stress is not None and cold_stress.get("n", 0) > 0 and EARLY_STRESS_SCORE_SHARE > 0.0:
        cold_part = (1.0 - EARLY_STRESS_SCORE_SHARE) * cold_part + EARLY_STRESS_SCORE_SHARE * one(cold_stress)
    return (1.0 - SCORE_COLD_FRACTION) * one(steady) + SCORE_COLD_FRACTION * cold_part


def evaluate(model: StructuredObserverTCN, store: EpisodeStore, nrm: Dict[str, np.ndarray], h_index: int, stride: int,
             scaler: Optional[TauScaler] = None) -> Dict[str, Any]:
    """steady / cold (nominal) / cold under the stress (tau scaled by EARLY_STRESS_TAU_SCALE) windows: metrics 's', 'c', 'cs' and raw predictions."""
    Ps = predict(model, store, store.eval_indices(stride, False), nrm, EVAL_BATCH_SIZE)
    ic = store.eval_indices(stride, True)
    Pc = predict(model, store, ic, nrm, EVAL_BATCH_SIZE)
    Pcs = predict(model, store, ic, nrm, EVAL_BATCH_SIZE, scaler.fixed(EARLY_STRESS_TAU_SCALE)) if scaler is not None else None
    return {"s": metrics_from(Ps, nrm, h_index), "c": metrics_from(Pc, nrm, h_index),
            "cs": metrics_from(Pcs, nrm, h_index) if Pcs is not None else None, "Ps": Ps, "Pc": Pc, "Pcs": Pcs}


def early_table(P: Dict[str, np.ndarray], nrm: Dict[str, np.ndarray], h_index: int, fs_hz: float) -> Dict[str, Any]:
    """
    Cold windows (first rows of an episode = the take-off phase) grouped by the time since the episode start (EARLY_BIN_EDGES_S).
    Per bin: tau reduction vs zero (all episodes), and on the episodes of need bin >= EARLY_MIN_NEED_BIN the delivered fraction of the
    label torque (regression slope sum(pred*label)/sum(label^2) per axis, mean of the two) and the offset error relative to the true offset.
    delivered_first_window = the same slope pooled over [0, EARLY_PASS_WINDOW_S) (hypothesis e).
    """
    out: Dict[str, Any] = {"bins": [], "delivered_first_window": float("nan")}
    if len(P.get("row", [])) == 0:
        return out
    t_s = P["row"].astype(np.float64) / fs_hz
    tau_p, tau_t = P["tau_p"][:, h_index, :], P["tau_t"][:, h_index, :]
    rich = P["nb"] >= EARLY_MIN_NEED_BIN

    def slope(m: np.ndarray) -> float:
        if m.sum() < 20:
            return float("nan")
        return float(np.mean([(tau_p[m, a] * tau_t[m, a]).sum() / max((tau_t[m, a] ** 2).sum(), 1e-12) for a in range(2)]))

    for lo, hi in zip(EARLY_BIN_EDGES_S[:-1], EARLY_BIN_EDGES_S[1:]):
        m = (t_s >= lo) & (t_s < hi)
        mr = m & rich
        if m.sum() < 20:
            continue
        rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
        out["bins"].append({
            "t_lo_s": lo, "t_hi_s": hi, "n": int(m.sum()), "n_rich": int(mr.sum()),
            "tau_reduction_vs_zero": float(1.0 - rms(tau_p[m] - tau_t[m]) / max(rms(tau_t[m]), 1e-12)),
            "delivered_fraction": slope(mr),
            "offset_mae_m": float(np.mean(np.abs(P["off_p"][mr] - P["off_t"][mr]))) if mr.sum() >= 20 else float("nan"),
            "offset_true_abs_m": float(np.mean(np.abs(P["off_t"][mr]))) if mr.sum() >= 20 else float("nan"),
            "swing_angle_rmse_deg": float(np.degrees(rms(P["sw_p"][m][:, :2] - P["sw_t"][m][:, :2])))})
    out["delivered_first_window"] = slope((t_s < EARLY_PASS_WINDOW_S) & rich)
    return out


def print_early_table(split: str, et: Dict[str, Any], note: str) -> None:
    print(f"[{split.upper()}] early phase{note} (cold windows, time since the payload is free; delivered fraction and offset error on need bin >= {EARLY_MIN_NEED_BIN}):")
    for r in et["bins"]:
        print(f"        {r['t_lo_s']:.0f}-{r['t_hi_s']:.0f} s: n={r['n']:6d} (rich {r['n_rich']:6d}) tau reduction {100 * r['tau_reduction_vs_zero']:6.1f} % | "
              f"delivered {r['delivered_fraction']:.2f} | offset MAE {r['offset_mae_m'] * 1000:.1f} mm (true |r| {r['offset_true_abs_m'] * 1000:.1f} mm) | swing {r['swing_angle_rmse_deg']:.2f} deg")


@torch.no_grad()
def flight_delivery(model: StructuredObserverTCN, store: EpisodeStore, ds: Dict[str, Any], nrm: Dict[str, np.ndarray], h_index: int) -> Dict[str, Any]:
    """
    Fixed point of the flown wiring: the node reads tau_raw = T - sign*gain*y.  tau channels of both windows are shifted by that term
    (z-space, linear), y is recomputed FLIGHT_ITERATIONS times.  delivered = sum(comp * T) / sum(T^2) per axis, T = the data torque.
    """
    names, win = ds["names"], ds["window"]
    ti = [names.index(n) for n in TAU_CHANNEL_NAMES]
    tau_ref = float(ds["physical"]["tau_ref_xy"])
    xs_tau = torch.as_tensor(ds["x_std"][ti], dtype=torch.float32, device=store.device)
    xm_tau = ds["x_mean"][ti]
    sign = torch.as_tensor(FLIGHT_SIGN_XY, dtype=torch.float32, device=store.device)
    idx = store.eval_indices(1, False)
    if len(idx) == 0:
        return {}
    sel = idx[torch.randperm(len(idx), device=store.device)[: FLIGHT_MAX_WINDOWS * 8]]
    b = store.fetch(sel)
    z = b["xf"][:, ti, -1].cpu().numpy()
    t_ref = unnormalize_x(z, xm_tau, ds["x_std"][ti], win["x_clip"], win["x_clip_mode"], win["soft_clip_knee_ratio"]) * tau_ref
    keep = np.flatnonzero(np.hypot(t_ref[:, 0], t_ref[:, 1]) >= FLIGHT_MIN_NEED_NM)[:FLIGHT_MAX_WINDOWS]
    if len(keep) < 20:
        return {"n_windows": int(len(keep))}
    kt = torch.as_tensor(keep, device=store.device)
    xf0, xs0 = b["xf"][kt], b["xs"][kt]
    T = torch.as_tensor(t_ref[keep], dtype=torch.float32, device=store.device)
    ymt = torch.as_tensor(nrm["y_mean"][:2], dtype=torch.float32, device=store.device)
    yst = torch.as_tensor(nrm["y_std"][:2], dtype=torch.float32, device=store.device)
    model.eval()
    out: Dict[str, Any] = {"n_windows": int(len(keep))}
    for g in FLIGHT_GAINS:
        y = torch.zeros_like(T)
        for _ in range(max(1, FLIGHT_ITERATIONS)):
            shift = -(sign * g * y) / tau_ref / xs_tau                              # z-space change of the tau channels
            xf, xs = xf0.clone(), xs0.clone()
            xf[:, ti, :] += shift[:, :, None]
            xs[:, ti, :] += shift[:, :, None]
            comp, _, _ = model(xf, xs)
            y = comp[:, h_index, :2] * yst + ymt
        comp_applied = sign * g * y
        out[f"gain_{g}"] = [float((comp_applied[:, a] * T[:, a]).sum() / (T[:, a] ** 2).sum()) for a in range(2)]
    return out


# ==============================================================================
# 6. CHECKPOINTS, HISTORY, FIGURES
# ==============================================================================
def run_signature(cfg: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("feature_names", "in_dim", "fast_ch", "slow_ch", "fusion_dim", "kernel_size", "horizons", "mask_features", "context_names")
    return {k: cfg[k] for k in keys}


def save_atomic(payload: Dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_history(history: List[Dict[str, Any]], out_dir: Path) -> None:
    (out_dir / "training_history_v4.json").write_text(json.dumps(jsonable(history), indent=1), encoding="utf-8")
    if history:
        cols = list(history[0].keys())
        lines = [",".join(cols)] + [",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) for r in history]
        (out_dir / "training_history_v4.csv").write_text("\n".join(lines), encoding="utf-8")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def make_figures(history: List[Dict[str, Any]], best_epoch: int, P: Dict[str, np.ndarray], test_m: Dict[str, Any], h_index: int,
                 deploy_h: int, fig_dir: Path) -> None:
    plt = _plt()
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name: str) -> None:
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"{name}.{ext}", dpi=FIGURE_DPI)
        plt.close(fig)

    ep = [r["epoch"] for r in history]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ep, [r["train_total"] for r in history], label="train total")
    ax[0].set_yscale("log"), ax[0].set_xlabel("epoch"), ax[0].legend(), ax[0].set_title("training loss")
    ax[1].plot(ep, [r["val_score"] for r in history]), ax[1].axvline(best_epoch, color="k", ls=":", label=f"best {best_epoch}")
    ax[1].set_xlabel("epoch"), ax[1].set_title("validation score (lower is better)"), ax[1].legend()
    ax[2].plot(ep, [100 * r["val_tau_reduction"] for r in history], label="tau reduction vs zero [%]")
    ax[2].plot(ep, [r["val_angle_rmse_deg"] * 10 for r in history], label="swing RMSE x10 [deg]")
    ax[2].set_xlabel("epoch"), ax[2].legend(), ax[2].set_title("validation")
    save(fig, "fig01_training_history")

    rng = np.random.default_rng(0)
    n = len(P["nb"])
    sel = rng.choice(n, min(n, SCATTER_MAX_POINTS), replace=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, (name, k) in zip(ax[:2], (("alpha", 0), ("beta", 1))):
        a.scatter(np.degrees(P["sw_t"][sel, k]), np.degrees(P["sw_p"][sel, k]), s=1, alpha=0.2)
        lim = a.get_xlim()
        a.plot(lim, lim, "k--", lw=0.8), a.set_xlabel(f"true {name} [deg]"), a.set_ylabel("estimate [deg]")
    ax[2].scatter(P["tau_t"][sel, h_index, 0], P["tau_p"][sel, h_index, 0], s=1, alpha=0.2, label="tau_x")
    ax[2].scatter(P["tau_t"][sel, h_index, 1], P["tau_p"][sel, h_index, 1], s=1, alpha=0.2, label="tau_y")
    lim = ax[2].get_xlim()
    ax[2].plot(lim, lim, "k--", lw=0.8), ax[2].set_xlabel("label [N.m]"), ax[2].set_ylabel(f"prediction @ horizon {deploy_h} [N.m]"), ax[2].legend(markerscale=6)
    save(fig, "fig02_test_scatter")

    bins = sorted(test_m["by_need_bin"].keys())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].bar([str(b) for b in bins], [100 * test_m["by_need_bin"][b]["tau_reduction_vs_zero"] for b in bins])
    ax[0].axhline(0, color="k", lw=0.8), ax[0].set_xlabel("need bin (0 = concentric ... 3 = >= 0.3 N.m)"), ax[0].set_ylabel("tau reduction vs zero [%]")
    sb = test_m["by_speed_bin"]
    ax[1].bar([f"{s['lo']:g}-{s['hi']:g}" if s["hi"] < 50 else f">{s['lo']:g}" for s in sb], [s["angle_rmse_deg"] for s in sb])
    ax[1].set_xlabel("speed bin [m/s]"), ax[1].set_ylabel("swing RMSE [deg]")
    ax[2].scatter(P["off_t"][sel, 0], P["off_p"][sel, 0], s=1, alpha=0.2, label=f"lx R2={test_m['offset_r2'][0]:.2f}")
    ax[2].scatter(P["off_t"][sel, 1], P["off_p"][sel, 1], s=1, alpha=0.2, label=f"ly R2={test_m['offset_r2'][1]:.2f}")
    ax[2].set_xlabel("true offset [m]"), ax[2].set_ylabel("r_hat [m]"), ax[2].legend(markerscale=6)
    save(fig, "fig03_need_speed_offset")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    hs = [h for h in HORIZONS]
    ax.plot([h * 8 for h in hs], test_m["tau_rmse_by_horizon_nm"], "o-"), ax.set_xlabel("horizon [ms]"), ax.set_ylabel("tau RMSE [N.m]")
    save(fig, "fig04_horizon_error")


# ==============================================================================
# 7. DEPLOY BUNDLE (schema read by tcn_node_v3.py's TcnStreamCoreV3)
# ==============================================================================
def write_deploy_bundle(ckpt: Dict[str, Any], ds: Dict[str, Any], train_store: EpisodeStore, onnx_info: Dict[str, Any], out_dir: Path) -> None:
    cfg, nrm = ckpt["config"], ckpt["norm"]
    stats, names = ds["meta"], ds["names"]
    phys, qc = stats["physical_params"], stats["physics_qc_config"]
    rows = train_store.X[train_store.steady]
    if len(rows) > OOD_MAX_ROWS:
        rows = rows[torch.randperm(len(rows), device=rows.device)[:OOD_MAX_ROWS]]
    ood = np.percentile(rows.abs().cpu().numpy(), OOD_QUANTILE, axis=0)
    mask = np.asarray(cfg["input_mask"], dtype=np.float64)
    out = {
        "schema": "tcn_deploy/2", "source_checkpoint": str(OUTPUT_DIR / BEST_NAME), "checkpoint_epoch": int(ckpt["epoch"]),
        "model_version": "v4", "feature_names": names,
        "x_mean": [float(v) for v in nrm["x_mean"]], "x_std": [float(v) for v in nrm["x_std"]],
        "x_clip": float(nrm["x_clip"]), "x_clip_mode": str(nrm["x_clip_mode"]), "soft_clip_knee_ratio": float(nrm["soft_clip_knee_ratio"]),
        "fs_hz": float(stats["window_config"]["fs_hz"]),
        "physical": {k: float(phys[k]) for k in ("mq", "g", "tau_ref_xy", "L_ref")},
        "drag": {"mode": str(phys.get("drag_mode", "physical")), **{k: float(phys[k]) for k in ("n_rotors", "b_coef", "rotor_drag_coeff")}},
        "e_tilde_clip": float(qc["e_tilde_clip"]), "t_z_min_norm": float(qc["t_z_min_norm"]),
        "mask_features": list(cfg["mask_features"]), "unmasked_indices": [int(i) for i in np.flatnonzero(mask > 0.5)],
        "gate": {"sigma_available": False, "sigma_lo": 0.0, "sigma_hi": 0.0, "ood_soft": GATE_DISABLED_Z, "ood_hard": 2 * GATE_DISABLED_Z,
                 "ood_channel_scale": [float(max(v, 1e-6)) for v in ood], "percentiles": {"ood": [OOD_QUANTILE], "sigma": []},
                 "note": "no uncertainty head; OOD thresholds set so large that the gain is 1 (the V4 node also runs with --no_gate)"},
        "y_mean": [float(v) for v in nrm["y_mean"]], "y_std": [float(v) for v in np.maximum(nrm["y_std"], 1e-6)],
        "a_damp_mean": [0.0, 0.0], "a_damp_std": [1.0, 1.0],
        "horizons": [int(h) for h in HORIZONS], "deploy_horizon_steps": int(DEPLOY_HORIZON), "deploy_horizon_index": list(HORIZONS).index(DEPLOY_HORIZON),
        "safety": {"fade_in_seconds": DEPLOY_FADE_IN_S, "tau_max_nm": DEPLOY_TAU_MAX_NM, "tau_slew_nm_per_s": DEPLOY_TAU_SLEW_NM_PER_S,
                   "a_damp_max_ms2": DEPLOY_A_DAMP_MAX, "a_damp_slew_ms3": DEPLOY_A_DAMP_SLEW, "max_swing_rad": DEPLOY_MAX_SWING_RAD},
        "v4": {"offset_scale_m": OFFSET_SCALE_M, "offset_max_m": OFFSET_MAX_M, "residual_max_nm": RESIDUAL_MAX_NM, "lz_m": float(phys["lz"]),
               "outputs": list(StructuredObserverTCN.HEAD_OUTPUT_NAMES)},
        "output_conventions": {"comp_pred_norm": "(1, n_h, 4) = [tau_x, tau_y, 0, 0], decode n*std+mean (a_damp channels are exactly 0)",
                               "payload_pred_norm": "(1, 4) = [alpha, beta, d_alpha, d_beta] yaw-free, decode n*y_std[2:6]+y_mean[2:6]",
                               "offset_pred_norm": "(1, 2) = [lx, ly] / offset_scale_m (not read by the node)"},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in (Path(onnx_info["onnx"]), Path(onnx_info["init"])):
        shutil.copy2(f, out_dir / f.name)
    (out_dir / "tcn_deploy_config.json").write_text(json.dumps(jsonable(out), indent=2), encoding="utf-8")
    print(f"[DEPLOY] bundle written to {out_dir} (copy it with tcn_node_v4.py to WSL ~/Tcn_px4_ws/)")


# ==============================================================================
# 8. MODEL FACTORY, RUN
# ==============================================================================
def build_config(ds: Dict[str, Any]) -> Dict[str, Any]:
    names, win = ds["names"], ds["window"]
    for n in tuple(CONTEXT_NAMES) + tuple(TAU_CHANNEL_NAMES):
        if n not in names:
            raise SystemExit(f"[V5] feature {n!r} missing in the data set ({names})")
    bad = [n for n in MASK_FEATURES if n not in names]
    if bad:
        raise SystemExit(f"[V5] MASK_FEATURES names not in the data set: {bad}")
    fast_dil, fast_rf = select_matched_dilations(int(win["fast_len"]), KERNEL_SIZE)
    slow_dil, slow_rf = select_matched_dilations(int(win["slow_len"]), KERNEL_SIZE)
    return {"feature_names": names, "in_dim": len(names), "fast_ch": FAST_CHANNELS, "slow_ch": SLOW_CHANNELS, "fusion_dim": FUSION_DIM,
            "kernel_size": KERNEL_SIZE, "horizons": [int(h) for h in HORIZONS], "mask_features": list(MASK_FEATURES), "context_names": list(CONTEXT_NAMES),
            "fast_dilations": fast_dil, "slow_dilations": slow_dil, "fast_rf": fast_rf, "slow_rf": slow_rf,
            "input_mask": [0.0 if n in MASK_FEATURES else 1.0 for n in names], "ctx_idx": [names.index(n) for n in CONTEXT_NAMES],
            "window": dict(win), "offset_scale": OFFSET_SCALE_M, "residual_max": RESIDUAL_MAX_NM, "huber_delta": HUBER_DELTA,
            "w_tau": W_TAU, "w_swing": W_SWING, "w_offset": W_OFFSET, "w_residual": W_RESIDUAL, "w_phys": W_PHYS, "phys_every_n_steps": PHYS_EVERY_N_STEPS,
            "phys_batch_rows": PHYS_BATCH_ROWS, "phys_scale_nm": PHYS_SCALE_NM,
            "nominal": {k: float(ds["physical"][k]) for k in ("mp_nom", "lx_nom", "ly_nom")}, "early_loss_weight": EARLY_LOSS_WEIGHT, "cold_start_prob": COLD_START_PROB, "cold_row_power": COLD_ROW_POWER,
            "tau_drop_cold_prob": TAU_DROP_COLD_PROB, "tau_drop_min_scale": TAU_DROP_MIN_SCALE, "early_stress_tau_scale": EARLY_STRESS_TAU_SCALE}


def build_model(cfg: Dict[str, Any], ds: Dict[str, Any]) -> StructuredObserverTCN:
    ci = cfg["ctx_idx"]
    phys = ds["physical"]
    return StructuredObserverTCN(
        cfg["in_dim"], cfg["fast_dilations"], cfg["slow_dilations"], ci, np.asarray(cfg["input_mask"], np.float32), ds["x_mean"][ci[:3]],
        ds["x_std"][ci[:3]], ds["y_mean"][:2], ds["y_std"][:2], float(phys["mq"]) * float(phys["g"]), float(phys["lz"]),
        float(cfg["window"]["x_clip"]), float(cfg["window"]["soft_clip_knee_ratio"]), cfg["fast_ch"], cfg["slow_ch"], cfg["fusion_dim"],
        cfg["kernel_size"], DROPOUT, cfg["horizons"], cfg["offset_scale"], OFFSET_MAX_M, cfg["residual_max"])


def build_stores(ds: Dict[str, Any], device: torch.device) -> Dict[str, EpisodeStore]:
    w = ds["window"]
    mk = lambda eps: EpisodeStore(eps, int(w["fast_len"]), int(w["slow_len"]), int(w["slow_stride"]), HORIZONS, device,  # noqa: E731
                                  NEED_SAMPLING_WEIGHTS, FAST_SPEED_MS, FAST_SAMPLING_WEIGHT, EPISODE_SAMPLING_ALPHA)
    return {k: mk(ds[k]) for k in ("train", "val", "test")}


def norm_bundle(ds: Dict[str, Any]) -> Dict[str, Any]:
    w = ds["window"]
    return {"x_mean": ds["x_mean"], "x_std": ds["x_std"], "y_mean": ds["y_mean"], "y_std": ds["y_std"], "x_clip": float(w["x_clip"]),
            "x_clip_mode": str(w["x_clip_mode"]), "soft_clip_knee_ratio": float(w["soft_clip_knee_ratio"])}


def prepare_output_dir(out_dir: Path, resume: bool) -> None:
    """RESUME_ENABLE = 1 keeps the folder (training continues if last checkpoint exists); 0 moves a non-empty folder aside."""
    if not resume and out_dir.exists() and any(out_dir.iterdir()):
        aside = out_dir.with_name(f"{out_dir.name}_prev_{datetime.now():%Y%m%d_%H%M%S}")
        out_dir.rename(aside)
        print(f"[RUN] RESUME_ENABLE = 0: previous run moved to {aside.name}")
    out_dir.mkdir(parents=True, exist_ok=True)


def train(ds: Dict[str, Any], stores: Dict[str, EpisodeStore], cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    model = build_model(cfg, ds).to(device)
    ema = ModelEMA(model, EMA_DECAY)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    nrm = norm_bundle(ds)
    h_index = list(HORIZONS).index(DEPLOY_HORIZON)
    hw = torch.as_tensor(horizon_weights(HORIZONS, DEPLOY_HORIZON, HORIZON_PRIORITY_SIGMA), device=device)
    bin_w = torch.as_tensor(TAU_BIN_LOSS_WEIGHTS, dtype=torch.float32, device=device)
    scaler = TauScaler(ds, device)
    history: List[Dict[str, Any]] = []
    start_epoch, best_score, best_epoch, patience = 0, float("inf"), -1, 0
    last_path = OUTPUT_DIR / LAST_NAME
    if RESUME_ENABLE and last_path.is_file():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if run_signature(ck["config"]) != run_signature(cfg):
            raise SystemExit(f"[V5] {last_path} was trained with a different input/architecture signature.\n"
                             f"     Set RESUME_ENABLE = 0 (fresh run, old folder moved aside) or change OUTPUT_DIR.\n"
                             f"     checkpoint: {run_signature(ck['config'])}\n     now       : {run_signature(cfg)}")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        history, start_epoch = list(ck["history"]), int(ck["epoch"])
        best_score, best_epoch, patience = float(ck["best_score"]), int(ck["best_epoch"]), (0 if RESET_PATIENCE_ON_RESUME else int(ck["patience"]))
        restore_rng(ck.get("rng"))
        print(f"[RESUME] continuing from epoch {start_epoch} (best {best_epoch}, score {best_score:.4f}, patience {patience}) -> target epoch {RUN_EPOCHS}")
    elif RESUME_ENABLE:
        print("[RESUME] RESUME_ENABLE = 1 but no last checkpoint in the run folder: starting a fresh run")
    if start_epoch >= RUN_EPOCHS:
        print(f"[RUN] epoch {start_epoch} >= RUN_EPOCHS {RUN_EPOCHS}: no training, evaluation / export only (raise RUN_EPOCHS to train longer)")

    def payload(epoch: int, model_sd: Dict[str, Any]) -> Dict[str, Any]:
        return {"model": model_sd, "ema": ema.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "history": history,
                "best_score": best_score, "best_epoch": best_epoch, "patience": patience, "rng": capture_rng(), "config": cfg, "norm": nrm,
                "created": datetime.now().isoformat(timespec="seconds")}

    steps = max(1, SAMPLES_PER_EPOCH // BATCH_SIZE)
    oom_streak = oom_total = 0
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"[V5] GPU memory free {free_b / 2**30:.1f} / {total_b / 2**30:.1f} GiB before training")
    for epoch in range(start_epoch, RUN_EPOCHS):
        t0 = time.time()
        lr = learning_rate_at(epoch, LEARNING_RATE, MIN_LEARNING_RATE, LR_WARMUP_EPOCHS, RUN_EPOCHS)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        idx_all = stores["train"].sample(steps * BATCH_SIZE, COLD_START_PROB, COLD_ROW_POWER)
        sums: Dict[str, float] = {}
        for s in range(steps):
            try:
                b = stores["train"].fetch(idx_all[s * BATCH_SIZE: (s + 1) * BATCH_SIZE])
                b = scaler.augment_cold(b, TAU_DROP_COLD_PROB, TAU_DROP_MIN_SCALE)
                loss, parts = compute_loss(model, b, hw, bin_w, cfg, use_phys=(W_PHYS > 0.0 and s % PHYS_EVERY_N_STEPS == 0))
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                opt.step()
                ema.update(model)
                oom_streak = 0
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                oom_streak += 1
                oom_total += 1
                opt.zero_grad(set_to_none=True)
                b = loss = parts = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"[WARN] CUDA out of memory at epoch {epoch + 1} step {s} ({oom_streak} in a row, {oom_total} in this run): another program is using the GPU; "
                      f"batch skipped, waiting {OOM_WAIT_S:g} s")
                if oom_streak >= OOM_MAX_CONSECUTIVE:
                    raise SystemExit(f"[V5] stopped after {oom_streak} consecutive CUDA out-of-memory errors. The last finished epoch is saved ({last_path.name}); "
                                     f"close the programs that use the GPU (browser hardware acceleration, other Python runs, games) and press Run again to resume.")
                time.sleep(OOM_WAIT_S)
                continue
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + (v * PHYS_EVERY_N_STEPS if k == "phys" else v) / steps
        R = evaluate(ema.ema, stores["val"], nrm, h_index, VAL_EVAL_STRIDE, scaler)
        vs, vc, vcs = R["s"], R["c"], R["cs"]
        ve = early_table(R["Pc"], nrm, h_index, float(cfg["window"]["fs_hz"]))
        ves = early_table(R["Pcs"], nrm, h_index, float(cfg["window"]["fs_hz"]))
        score = score_of(vs, vc, vcs)
        row = {"epoch": epoch + 1, "lr": lr, **{f"train_{k}": v for k, v in sums.items()}, "val_score": score,
               "val_angle_rmse_deg": vs["angle_rmse_deg"], "val_tau_reduction": vs["tau_reduction_vs_zero"],
               "val_offset_r2_x": vs["offset_r2"][0], "val_offset_r2_y": vs["offset_r2"][1], "val_cold_tau_reduction": vc.get("tau_reduction_vs_zero"),
               "val_early_delivered_0_2s": ve["delivered_first_window"], "val_early_delivered_0_2s_stress": ves["delivered_first_window"],
               "seconds": time.time() - t0}
        history.append(row)
        improved = score < best_score - 1e-6
        if improved:
            best_score, best_epoch, patience = score, epoch + 1, 0
            save_atomic(payload(epoch + 1, ema.ema.state_dict()), OUTPUT_DIR / BEST_NAME)
        else:
            patience += 1
        save_atomic(payload(epoch + 1, model.state_dict()), last_path)
        save_history(history, OUTPUT_DIR)
        print(f"[{epoch + 1:3d}/{RUN_EPOCHS}] lr {lr:.2e} | train {sums.get('total', float('nan')):.4f} (tau {sums.get('tau', 0):.3f} sw {sums.get('swing', 0):.3f} "
              f"off {sums.get('offset', 0):.3f} phys {sums.get('phys', 0):.3f}) | val score {score:.4f}{' *' if improved else ''} | angle {vs['angle_rmse_deg']:.3f} deg | "
              f"tau red {100 * vs['tau_reduction_vs_zero']:.1f} % | off R2 {vs['offset_r2'][0]:.2f}/{vs['offset_r2'][1]:.2f} | "
              f"cold tau red {100 * (vc.get('tau_reduction_vs_zero') or float('nan')):.1f} %, delivered 0-{EARLY_PASS_WINDOW_S:g}s {ve['delivered_first_window']:.2f} (tau x{EARLY_STRESS_TAU_SCALE:g}: {ves['delivered_first_window']:.2f}) | {row['seconds']:.0f}s")
        if EARLY_STOP_PATIENCE > 0 and patience >= EARLY_STOP_PATIENCE:
            print(f"[RUN] early stop: no improvement for {patience} epochs (best epoch {best_epoch})")
            break
    if best_epoch < 0:
        raise SystemExit("[V5] no best checkpoint exists (no epoch finished)")
    return {"history": history, "best_epoch": best_epoch}


@torch.no_grad()
def physics_eval(model: StructuredObserverTCN, store: EpisodeStore, cfg: Dict[str, Any], stride: int, max_rows: int) -> Dict[str, Any]:
    """Torque error of the offset head through the full dynamics: RMS of tau_phys(r_hat) - tau_phys(r_true) at the measured state, and its
    reduction against predicting r = 0 (the hook-moment-free model), overall and per hook-moment bin.  Steady windows only."""
    model.eval()
    idx = store.eval_indices(stride, cold=False)
    if len(idx) > max_rows:
        idx = idx[torch.linspace(0, len(idx) - 1, max_rows, device=idx.device).long()]
    err, ref, err0, nb = [], [], [], []
    for s in range(0, len(idx), 512):
        b = store.fetch(idx[s: s + 512])
        o = model.forward_full(b["xf"], b["xs"])
        r_hat = o["offset"] * cfg["offset_scale"]
        tau_h, tau_t = physics_torque_pair(r_hat, b["ps"], b["in3"], cfg["nominal"])
        tau_0, _ = physics_torque_pair(torch.zeros_like(r_hat), b["ps"], b["in3"], cfg["nominal"])
        err.append((tau_h - tau_t).cpu().numpy()), ref.append(tau_t.cpu().numpy()), err0.append((tau_0 - tau_t).cpu().numpy()), nb.append(b["nb"].cpu().numpy())
    err, ref, err0, nb = (np.concatenate(v) for v in (err, ref, err0, nb))
    rms = lambda a: float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan")  # noqa: E731
    out = {"n": int(len(err)), "tau_phys_rmse_nm": rms(err), "tau_phys_true_rms_nm": rms(ref), "reduction_vs_zero_offset": 1.0 - rms(err) / max(rms(err0), 1e-12), "by_need_bin": {}}
    for k in sorted(set(nb.tolist())):
        m = nb == k
        out["by_need_bin"][int(k)] = {"n": int(m.sum()), "rmse_nm": rms(err[m]), "true_rms_nm": rms(ref[m]), "reduction_vs_zero_offset": 1.0 - rms(err[m]) / max(rms(err0[m]), 1e-12)}
    return out


def final_report(ds: Dict[str, Any], stores: Dict[str, EpisodeStore], cfg: Dict[str, Any], device: torch.device, history: List[Dict[str, Any]]) -> None:
    best = torch.load(OUTPUT_DIR / BEST_NAME, map_location=device, weights_only=False)
    model = build_model(cfg, ds).to(device)
    model.load_state_dict(best["model"])
    model.eval()
    nrm = norm_bundle(ds)
    scaler = TauScaler(ds, device)
    h_index = list(HORIZONS).index(DEPLOY_HORIZON)
    summary: Dict[str, Any] = {"best_epoch": int(best["epoch"]), "config": {k: v for k, v in cfg.items() if k not in ("input_mask",)},
                               "created": datetime.now().isoformat(timespec="seconds")}
    for split in ("val", "test"):
        R = evaluate(model, stores[split], nrm, h_index, TEST_EVAL_STRIDE if split == "test" else VAL_EVAL_STRIDE, scaler)
        s, c, P = R["s"], R["c"], R["Ps"]
        fs_hz = float(cfg["window"]["fs_hz"])
        et, ets = early_table(R["Pc"], nrm, h_index, fs_hz), early_table(R["Pcs"], nrm, h_index, fs_hz)
        summary[split] = {"steady": s, "cold_start": c, "cold_start_tau_stress": R["cs"], "early_by_time": et, "early_by_time_tau_stress": ets}
        print_early_table(split, et, "")
        print_early_table(split, ets, f" with tau x{EARLY_STRESS_TAU_SCALE:g} (integrator not converged)")
        ph = physics_eval(model, stores[split], cfg, TEST_EVAL_STRIDE if split == "test" else VAL_EVAL_STRIDE, PHYS_EVAL_ROWS)
        summary[split]["physics_torque"] = ph
        print(f"[{split.upper()}] physics torque (offset head through quad_payload_dynamics): RMSE {ph['tau_phys_rmse_nm']:.4f} N.m of {ph['tau_phys_true_rms_nm']:.3f} N.m, "
              f"reduction vs r = 0: {100 * ph['reduction_vs_zero_offset']:.1f} %  (n {ph['n']})  by need bin: "
              + ", ".join(f"{k}: {100 * v['reduction_vs_zero_offset']:.0f} %" for k, v in ph["by_need_bin"].items()))
        if split == "test":
            P_test, test_m, early_test, early_stress = P, s, et, ets
        print(f"[{split.upper()}] steady: angle {s['angle_rmse_deg']:.3f} deg (true RMS {s['angle_true_rms_deg']:.2f}) | tau RMSE {s['tau_rmse_nm']:.4f} N.m "
              f"(reduction vs zero {100 * s['tau_reduction_vs_zero']:.1f} %) | offset R2 {s['offset_r2'][0]:.2f}/{s['offset_r2'][1]:.2f}")
        for k, v in s["by_need_bin"].items():
            print(f"        need bin {k}: n={v['n']:7d} tau reduction {100 * v['tau_reduction_vs_zero']:6.1f} %  (label RMS {v['tau_true_rms_nm']:.3f}, pred RMS {v['tau_pred_rms_nm']:.3f} N.m)  angle {v['angle_rmse_deg']:.2f} deg")
    for r in test_m["by_speed_bin"]:
        print(f"        speed {r['lo']:g}-{r['hi']:g} m/s: n={r['n']:7d} angle RMSE {r['angle_rmse_deg']:.2f} deg | tau reduction {100 * r['tau_reduction_vs_zero']:.1f} %")
    delivery = flight_delivery(model, stores["test"], ds, nrm, h_index)
    summary["flight_delivery"] = delivery
    if delivery.get("n_windows", 0) >= 20:
        for g in FLIGHT_GAINS:
            d = delivery[f"gain_{g}"]
            print(f"[FLIGHT WIRING] gain {g}: delivered fraction of the hook torque x {d[0]:.2f}, y {d[1]:.2f}  ({delivery['n_windows']} windows)")
        d5 = delivery.get(f"gain_{FLIGHT_GAINS[0]}")
        if d5:
            summary["delivery_pass"] = bool(min(d5) >= DELIVERY_PASS_FRACTION)
    # pre-registered offline hypotheses
    bins = test_m["by_need_bin"]
    summary["hypotheses"] = {
        "a_offset_r2_both_axes_ge_0.85": bool(min(test_m["offset_r2"]) >= 0.85), "a_values": test_m["offset_r2"],
        "b_concentric_reduction_ge_0": bool(bins.get(0, {}).get("tau_reduction_vs_zero", -1.0) >= 0.0),
        "b_value": bins.get(0, {}).get("tau_reduction_vs_zero"),
        "d_delivery_at_gain_0.5_ge_%.2f" % DELIVERY_PASS_FRACTION: summary.get("delivery_pass"),
        "e_early_delivered_0_%gs_ge_%.2f" % (EARLY_PASS_WINDOW_S, EARLY_PASS_FRACTION): bool(early_test["delivered_first_window"] >= EARLY_PASS_FRACTION),
        "e_value": early_test["delivered_first_window"],
        "f_stress_delivered_0_%gs_ge_%.2f" % (EARLY_PASS_WINDOW_S, EARLY_PASS_FRACTION): bool(early_stress["delivered_first_window"] >= EARLY_PASS_FRACTION),
        "f_value": early_stress["delivered_first_window"],
    }
    print("[HYPOTHESES]", json.dumps(jsonable(summary["hypotheses"])))
    if EXPORT_ONNX:
        ep0 = max(ds["test"], key=lambda e: len(e["x"]))["x"]            # longest test episode drives the equivalence checks
        info = export_and_verify_onnx(model, ep0, int(ds["window"]["fast_len"]), int(ds["window"]["slow_len"]), int(ds["window"]["slow_stride"]), OUTPUT_DIR)
        summary["onnx"] = info
        if WRITE_DEPLOY_BUNDLE:
            write_deploy_bundle(best, ds, stores["train"], info, DEPLOY_DIR)
    (OUTPUT_DIR / "eval_summary_v4.json").write_text(json.dumps(jsonable(summary), indent=1), encoding="utf-8")
    if FIGURES_ENABLE:
        try:
            make_figures(history, int(best["epoch"]), P_test, test_m, h_index, DEPLOY_HORIZON, OUTPUT_DIR / "figures")
            print(f"[FIGURES] {OUTPUT_DIR / 'figures'}")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] figures failed: {exc}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    set_seed(RANDOM_SEED)
    device = torch.device(DEVICE)
    print(f"[V5] device {device} | data {DATASET_PATH} | run folder {OUTPUT_DIR} | RESUME_ENABLE={RESUME_ENABLE}")
    prepare_output_dir(OUTPUT_DIR, bool(RESUME_ENABLE))
    ds = load_dataset(DATASET_PATH, STATS_PATH)
    cfg = build_config(ds)
    print(f"[V5] {len(ds['train'])}/{len(ds['val'])}/{len(ds['test'])} train/val/test episodes | {cfg['in_dim']} inputs, masked {cfg['mask_features'] or 'none'} | "
          f"dilations fast {cfg['fast_dilations']} (RF {cfg['fast_rf']}), slow {cfg['slow_dilations']} (RF {cfg['slow_rf']})")
    stores = build_stores(ds, device)
    out = train(ds, stores, cfg, device)
    final_report(ds, stores, cfg, device, out["history"])


if __name__ == "__main__":
    main()
