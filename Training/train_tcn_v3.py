"""
train_tcn_v3.py  (built on train_tcn_v2.py; self-contained; train_tcn_v2.py is untouched)

V3 additions (section 12b + marked edits), each tied to a falsifiable hypothesis:
  H1 drag-aware input (preprocess_dataset_v3.py: T_psi corrected by +c_d*v, 2 velocity channels): swing error at 2-4 m/s drops.
     Evidence = speed-binned test error (print_speed_report) and the extrapolation split (--holdout_fast_quantile at preprocess).
  H3 causal-shortcut removal: --mask_features (default sp_roll sp_pitch) zeroes those channels at the ENCODER input only;
     the physics context (T_psi, att_roll/pitch, mp, L) is read from the unmasked sample. Ablation: --mask_features none.
  H4 uncertainty: unc head (detached features) trained with Gaussian NLL on [alpha, beta, tau_x, tau_y @ deploy horizon];
     calibrated on the validation split (Spearman, coverage, sigma percentiles, OOD z-score thresholds) and stored in the
     checkpoint config for the deployment gate (tcn_node_v3.py).
  Capacity (item 5) is the existing --fast_ch/--slow_ch/--fusion_dim; see claude_tool/tcn_capacity_bench.py for latency.

Original v2 docstring follows.
train_tcn_v2.py  (was train_tcn_v4.py; self-contained: train_tcn_v1 (ex-v3) code base + v4 additions; does NOT import train_tcn_v1)

v3 base (sections 1-7, unchanged unless listed below): utilities, EMA, scheduler, causal TCN blocks, DualRateCausalTCNv3,
O(1) streaming / ONNX wrapper, GPU-resident episode store, yaw-free <-> inertial transforms, physics sanity check,
dataset loader, v3 evaluation / strata, checkpoint helpers, streaming + ONNX verification, deployment safety wrapper.
The v3 CLI/main (section 8 of train_tcn_v1.py, ex train_tcn_v3.py) is replaced by the v4 entry point (section 13); train_tcn_v1.py itself
is untouched and still runnable.

Edits applied to the v3 code (all backward compatible with DualRateCausalTCNv3):
  - model.ctx_idx drives the physics context of the streaming / ONNX wrappers (v3: [mp_idx, l_idx], v4: 7 channels).
  - HEAD_OUTPUT_NAMES + `tag` argument in the ONNX / verification helpers; generic count_analytical_macs.
  - build_checkpoint_payload(checkpoint_version=...), evaluate_test_strata(eval_fn=...).

v4 additions (sections 9-13):
  A. State learning that follows BOTH the dynamics and norm_dataset:
     - supervised Huber loss on [alpha, beta, d_alpha, d_beta] (yaw-free) against norm_dataset labels;
     - rod-direction prior alpha0/beta0 from the dataset input T_psi (rod force on the UAV) as feature + learnable skip;
     - ONE dynamics_torch evaluation at the predicted state per batch -> (i) swing-row Euler-Lagrange residual,
       (ii) attitude torque decoded as W^-1(Q_full - Q_nom), (iii) swing-damping reference; all differentiable;
     - kinematic consistency d(angle)/dt ~ rate between two predictions 4 steps apart.
  B. Compensation of the CoG shift caused by large swing:
     - tau_comp head structured as -(r_hook x T_rod)_xy = swing-lever term (lz * horizontal rod force) +
       static CoG term (hook offset * vertical rod force) + learned dynamic remainder, multi-horizon (0..80 ms);
     - swing-damping acceleration reference a_damp (feedback linearisation of the payload rows of dynamics_torch,
       critically damped, soft-saturated) as extra multi-horizon output;
     - diagnostics: combined UAV+payload CoG shift, swing-acc residual vs GT-state floor.
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# USER CONFIGURATION
# ==============================================================================
TRAINING_DIR = Path(__file__).resolve().parent                      # Thư mục Training/ chứa script hiện tại (dùng để tạo đường dẫn tương đối an toàn)
if str(TRAINING_DIR) not in sys.path:                               # Kiểm tra thư mục dự án đã nằm trong PYTHONPATH chưa
    sys.path.insert(0, str(TRAINING_DIR))                           # Ưu tiên import các module nội bộ của dự án trước thư viện ngoài

DATASET_PATH = TRAINING_DIR / "norm_dataset_v3a" / "norm_dataset.npz"  # v3a: dataset đã chuẩn hóa từ Dataset_Simulink_Auto_V3 (gộp V1+V2), 21 đầu vào (drag + vận tốc)
STATS_PATH = TRAINING_DIR / "norm_dataset_v3a" / "norm_stats.json"     # File thống kê chuẩn hóa (mean/std) và thông số vật lý thực của dataset
OUTPUT_DIR = TRAINING_DIR / "checkpoints_v3a"                      # Thư mục lưu checkpoint, log và kết quả đánh giá (nên đổi tên khi thử nghiệm mới; run A1 cũ: checkpoints_v3_ablation/A1_s42, không đụng tới)
RESUME_CHECKPOINT: Optional[Path] = None                           # Đường dẫn file .pt/.pth nếu muốn train tiếp; None = train mới từ đầu (CLI: --resume none). v3a: train từ đầu
MASK_FEATURES = ("none",)                                          # Kênh đầu vào bị che ở encoder: ("none",) = công thức A1 (không che sp; giả thuyết che sp đã bị loại); ("sp_roll", "sp_pitch") = A2/A3
RUN_EPOCHS = 200                                                  # Tổng số epoch của lịch cosine; khi resume phải LỚN HƠN số epoch đã chạy, nếu không script chỉ đánh giá/xuất lại
RESET_PATIENCE_ON_RESUME = False                                   # True = reset bộ đếm early stopping về 0 khi resume; False = giữ nguyên bộ đếm cũ

DEFAULT_SAMPLE_RATE_HZ = 125.0                                     # Tần số lấy mẫu hệ thống (Hz) -> dt = 8 ms (phải khớp dataset & vòng lặp điều khiển)
HORIZONS = (0, 2, 4, 6, 8, 10)                                     # Các bước dự đoán tương lai: 0, 16, 32, 48, 64, 80 ms (đổi sẽ lệch shape output & checkpoint)
FAST_CHANNELS = 48                                                 # Số kênh ẩn nhánh Fast (trích xuất động lực học nhanh/cao tần của UAV)
SLOW_CHANNELS = 48                                                 # Số kênh ẩn nhánh Slow (trích xuất động lực học chậm của con lắc/tải treo)
FUSION_DIM = 96                                                    # Số chiều vector đặc trưng sau khi hợp nhất (fusion) hai nhánh Fast + Slow
KERNEL_SIZE = 3                                                    # Kích thước bộ lọc tích chập 1D (ảnh hưởng receptive field và chi phí tính toán)
DROPOUT = 0.12                                                     # Tỷ lệ tắt ngẫu nhiên neuron để chống overfit (tăng lên 0.18-0.20 nếu val loss tăng)
EPOCHS = 200                                                       # Số epoch huấn luyện tối đa (thực tế thường dừng sớm hơn nhờ Early Stopping)
SAMPLES_PER_EPOCH = 120_000                                        # Số mẫu trích xuất mỗi epoch (~234.4 gradient steps/epoch với batch 512)
BATCH_SIZE = 512                                                   # Kích thước mini-batch khi train (ảnh hưởng độ mượt gradient và VRAM)
COLD_START_PROB = 0.15                                             # Xác suất mô phỏng trạng thái khởi động nguội (15% cửa sổ lịch sử bị thiếu/pad khi mới cất cánh)
EPISODE_SAMPLING_ALPHA = 0.5                                       # Hệ số cân bằng lấy mẫu giữa các episode (0 = đều theo episode, 1 = tỷ lệ theo độ dài, 0.5 = trung hòa)
LEARNING_RATE = 1.5e-3                                             # Tốc độ học đỉnh (peak LR); giảm xuống 1.0e-3 nếu loss rung mạnh sau khi bật physics loss
WEIGHT_DECAY = 1e-4                                                # Hệ số phạt L2 (AdamW) giúp hạn chế trọng số quá lớn và giảm overfitting

TORQUE_LOSS_WEIGHT = 1.0                                           # Trọng số loss chính cho mô-men nhiễu tải treo (tau_x, tau_y, tau_z)
TORQUE_SLOPE_LOSS_WEIGHT = 0.30                                    # Trọng số loss đạo hàm theo thời gian (d_tau/dt), giúp bám nhanh pha biến thiên & tránh trễ pha
PAYLOAD_LOSS_WEIGHT = 0.35                                         # Trọng số loss nhánh phụ ước lượng tham số tải treo (khối lượng mp, chiều dài dây L, góc/vận tốc lắc)
OFFSET_LOSS_WEIGHT = 0.25                                          # Trọng số loss nhánh phụ ước lượng độ lệch trọng tâm/điểm treo (lx, ly)
TORQUE_LOSS_TYPE = "huber"                                         # Hàm loss cho mô-men ("huber" chống nhiễu/outlier tốt hơn MSE)
PAYLOAD_LOSS_TYPE = "huber"                                        # Hàm loss cho nhánh ước lượng tải treo
OFFSET_LOSS_TYPE = "huber"                                         # Hàm loss cho nhánh ước lượng lệch điểm treo (CG/attachment offset)
PHYSICS_LOSS_WEIGHT = 0.10                                         # Trọng số phần dư phương trình vật lý (PINN regularizer); quá lớn sẽ làm kém độ chính xác dữ liệu
PHYSICS_WARMUP_EPOCHS = 10                                         # Giữ physics loss = 0 trong 10 epoch đầu để mạng học khớp dữ liệu thô ổn định trước
PHYSICS_RAMP_END_EPOCH = 25                                        # Tăng tuyến tính physics loss từ 0 -> PHYSICS_LOSS_WEIGHT trong khoảng epoch 10..25

HUBER_DELTA_TAU = 1.0                                              # Ngưỡng chuyển từ L2 sang L1 của Huber loss mô-men (giảm xuống 0.5 nếu dữ liệu nhiều spike)
HUBER_DELTA_PAYLOAD = 1.0                                          # Ngưỡng chuyển từ L2 sang L1 của Huber loss tải treo (theo đơn vị đã chuẩn hóa)
HUBER_DELTA_OFFSET = 1.0                                           # Ngưỡng chuyển từ L2 sang L1 của Huber loss độ lệch điểm treo
HORIZON_PRIORITY_SIGMA = 4.5                                       # Độ rộng Gaussian ưu tiên trọng số theo horizon (nhỏ hơn = dồn trọng số chặt hơn vào horizon mục tiêu)
EMA_DECAY = 0.995                                                  # Hệ số trung bình trượt mũ trọng số model (cửa sổ hiệu dụng ~200 steps ≈ 0.85 epoch -> rất hợp lý)

EARLY_STOP_PATIENCE = 15                                           # Số epoch tối đa không cải thiện best_score trước khi dừng [NÊN XEM XÉT: tăng lên 25-30 vì ramp physics kéo dài tới epoch 25]
RANDOM_SEED = 42                                                   # Hạt giống ngẫu nhiên đảm bảo tái lập kết quả (reproducibility)
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"    # Thiết bị chạy mặc định (tự dùng GPU CUDA nếu có)
MIN_LEARNING_RATE = 1e-5                                           # Ngưỡng LR tối thiểu ở cuối lịch trình giảm tốc độ học (cosine/scheduler floor)
GRADIENT_CLIP_NORM = 1.0                                           # Giới hạn chuẩn L2 của gradient nhằm chống bùng nổ gradient (đặc biệt khi bật physics loss)
EVAL_BATCH_SIZE = 2048                                             # Batch size lúc validation/test (lớn hơn train do không cần lưu đồ thị gradient)
VAL_EVAL_STRIDE = 4                                                # Bước nhảy khi duyệt tập validation (lấy 1/4 mẫu để đánh giá nhanh hơn gấp 4 lần)
TEST_EVAL_STRIDE = 2                                               # Bước nhảy khi duyệt tập test (dày hơn val để báo cáo sai số chính xác hơn; để 1 nếu muốn đánh giá full)
CPU_BENCHMARK_STEPS = 500                                          # Số vòng chạy đo độ trễ inference trên CPU (kiểm tra khả năng chạy real-time < 8 ms ở 125 Hz)
LR_WARMUP_EPOCHS = 4                                               # Số epoch tăng dần LR từ thấp lên LEARNING_RATE để ổn định bước đầu huấn luyện
PHYSICS_SANITY_CHECK = True                                        # Bật kiểm tra tính hợp lệ/ổn định số học (NaN/Inf/thứ nguyên) của module vật lý trước khi train

BEST_SCORE_ANGLE_WEIGHT = 0.50                                     # Trọng số sai số góc/độ lớn trong tiêu chí chọn checkpoint tốt nhất [NÊN XEM XÉT: tổng 3 trọng số = 1.10 != 1.0]
BEST_SCORE_RATE_WEIGHT = 0.35                                      # Trọng số sai số tốc độ biến thiên (slope/rate) trong tiêu chí chọn checkpoint tốt nhất
BEST_SCORE_COLD_WEIGHT = 0.25                                      # Trọng số sai số ở tình huống cold-start trong tiêu chí chọn checkpoint tốt nhất

DEPLOYMENT_HORIZON = 4                                             # Horizon dùng khi xuất/triển khai thực tế (4 bước = 32 ms, bù trễ cảm biến + suy luận + ESC/motor)
DEPLOYMENT_FADE_IN_SECONDS = 2.0                                   # Thời gian tăng dần biên độ bù (0% -> 100%) trong 2.0 s khi kích hoạt để tránh giật UAV
DEPLOYMENT_TAU_MAX_NM = 1.25                                       # Giới hạn bão hòa mô-men bù cực đại (Nm) -> ~55.1 rad/s^2 [NÊN XEM XÉT: giảm còn 0.5-0.8 Nm khi bay thật lần đầu]
DEPLOYMENT_TAU_SLEW_NM_PER_S = 12.0                                # Giới hạn tốc độ biến thiên mô-men (0.096 Nm/bước ở 125 Hz) [NÊN XEM XÉT: giảm còn 6-8 Nm/s khi bay thật]
DEPLOYMENT_MAX_SWING_RAD = 1.2                                     # Giới hạn góc lắc dây an toàn khi deploy (~68.8 deg) [NÊN XEM XÉT: giảm còn 0.7-0.9 rad (~40-51 deg) cho bay thật]

# Default fallback physical constants (overridden by norm_stats.json physical_params)
DEFAULT_PHYSICAL_PARAMS = {
    "mq": 2.075,                                                   # Khối lượng quadrotor không tải (kg)
    "mp_nom": 0.0,                                                 # Khối lượng tải danh định mặc định (kg; 0.0 khi chưa có tải hoặc ước lượng hoàn toàn động)
    "lx_nom": 0.0,                                                 # Độ lệch điểm treo theo trục X thân máy bay (m)
    "ly_nom": 0.0,                                                 # Độ lệch điểm treo theo trục Y thân máy bay (m)
    "lz": 0.05,                                                    # Khoảng cách thẳng đứng từ trọng tâm UAV đến điểm móc dây (m) — tạo cánh tay đòn mô-men
    "g": 9.81,                                                     # Gia tốc trọng trường (m/s^2)
    "Ixx": 0.0227,                                                 # Mô-men quán tính trục Roll (kg*m^2)
    "Iyy": 0.0227,                                                 # Mô-men quán tính trục Pitch (kg*m^2)
    "Izz": 0.0420,                                                 # Mô-men quán tính trục Yaw (kg*m^2)
    "tau_ref_xy": 2.0,                                             # Giá trị mô-men tham chiếu trục X/Y để chuẩn hóa/scale không thứ nguyên (Nm)
    "tau_ref_z": 1.0,                                              # Giá trị mô-men tham chiếu trục Z để chuẩn hóa/scale (Nm)
    "L_ref": 1.0,                                                  # Chiều dài dây tham chiếu để chuẩn hóa (m)
    "min_rope_length": 0.2,                                        # Chiều dài dây tối thiểu hợp lệ (m -> chu kỳ con lắc ~0.90 s; tránh chia cho 0)
    "max_rope_length": 3.0,                                        # Chiều dài dây tối đa hợp lệ (m -> chu kỳ con lắc ~3.47 s)
}

DEFAULT_WINDOW_CONFIG = {
    "fs_hz": DEFAULT_SAMPLE_RATE_HZ,                               # Tần số lấy mẫu của cửa sổ đầu vào (125 Hz)
    "fast_len": 64,                                                # Độ dài cửa sổ nhánh Fast: 64 mẫu = 0.512 s (bắt dao động nhanh & phản ứng attitude)
    "slow_len": 125,                                               # Độ dài cửa sổ nhánh Slow: 125 mẫu sau khi giảm mẫu (effective 25 Hz)
    "slow_stride": 5,                                              # Bước nhảy nhánh Slow -> tầm nhìn lịch sử = 125 * 5 / 125 = 5.0 s (đủ quan sát L, mp, lx, ly)
    "x_clip": 10.0,                                                # Ngưỡng cắt/bão hòa biên độ đầu vào chuẩn hóa (+/-10 sigma) chống outlier cảm biến
    "x_clip_mode": "soft_tanh",                                    # Chế độ cắt mềm bằng tanh để giữ gradient mượt thay vì cắt cứng (hard clip)
    "soft_clip_knee_ratio": 0.7,                                   # Điểm bắt đầu uốn cong mềm (= 0.7 * 10.0 = 7.0 sigma); trong [-7, 7] giữ tuyến tính 1:1
}

# Numerical safety limits for the training-only physics regularizer.
PHYSICS_MAX_ANGLE_RAD = 1.3                                        # Giới hạn góc lắc tối đa trong physics loss (~74.5 deg) tránh kỳ dị tan/sec hoặc mẫu số tiến về 0
PHYSICS_MAX_RATE_RADS = 5.5                                        # Giới hạn vận tốc góc lắc tối đa (rad/s) tránh lực ly tâm L*omega^2 bùng nổ số học
PHYSICS_MAX_ACCEL_RADS2 = 100.0                                    # Giới hạn gia tốc góc tối đa (rad/s^2) [NÊN XEM XÉT: có thể mở lên 120-150 nếu bay gắt với dây L=0.2 m]
PHYSICS_ACCEL_LOSS_SCALE = 20.0                                    # Hệ số chia chuẩn hóa phần dư gia tốc góc trong physics loss để đưa độ lớn về cùng thang với các loss khác
PHYSICS_MIN_MP_KG = 1e-4                                           # Ngưỡng khối lượng tải tối thiểu (0.1 g) dùng làm mẫu số an toàn tránh chia cho 0 khi không tải

PHYSICS_DEFAULTS = {
    "weight": PHYSICS_LOSS_WEIGHT,                                 # Trọng số mục tiêu của physics regularizer sau khi hoàn tất ramp-up
    "max_angle_rad": PHYSICS_MAX_ANGLE_RAD,                        # Truyền ngưỡng góc lắc an toàn vào hàm tính physics loss
    "max_rate_rads": PHYSICS_MAX_RATE_RADS,                        # Truyền ngưỡng vận tốc góc an toàn vào hàm tính physics loss
    "max_accel_rads2": PHYSICS_MAX_ACCEL_RADS2,                    # Truyền ngưỡng gia tốc góc an toàn vào hàm tính physics loss
    "accel_loss_scale": PHYSICS_ACCEL_LOSS_SCALE,                  # Truyền hệ số chuẩn hóa phần dư gia tốc góc
    "min_mp_kg": PHYSICS_MIN_MP_KG,                                # Truyền ngưỡng khối lượng tối thiểu chống lỗi số học
}
# ==============================================================================
# 1. TIỆN ÍCH CƠ BẢN, JSON RFC 8259, RNG, LR SCHEDULER & GIẢI CHUẨN HÓA
# ==============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state: Optional[Dict[str, Any]]) -> None:
    if not rng_state:
        return
    try:
        if rng_state.get("python") is not None:
            random.setstate(rng_state["python"])
        if rng_state.get("numpy") is not None:
            np.random.set_state(rng_state["numpy"])
        if rng_state.get("torch") is not None:
            torch.set_rng_state(rng_state["torch"].cpu())
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])
    except Exception as exc:
        print(f"[WARN] Không thể khôi phục đầy đủ RNG state ({exc}), tiếp tục với RNG hiện tại.")


def _sanitize_for_json(obj: Any) -> Any:
    """Chuyển đổi scalar/mảng NumPy & Tensor và thay NaN/Inf bằng None (chuẩn RFC 8259)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _sanitize_for_json(obj.detach().cpu().tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def unnormalize_x(
    x_norm: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    x_clip: float = 0.0,
    x_clip_mode: str = "hard",
    soft_clip_knee_ratio: float = 0.7,
) -> np.ndarray:
    """
    Giải chuẩn hóa X từ không gian Z-score đã clip/nén biên (hard / tanh / soft_tanh)
    về đúng không gian vật lý.
    """
    z = np.asarray(x_norm, dtype=np.float64).copy()
    x_mean_arr = np.asarray(x_mean, dtype=np.float64)
    x_std_arr = np.asarray(x_std, dtype=np.float64)

    if x_clip > 0.0:
        if x_clip_mode == "soft_tanh":
            knee = x_clip * soft_clip_knee_ratio
            margin = max(x_clip - knee, 1e-8)
            abs_z = np.abs(z)
            mask = abs_z > knee
            if np.any(mask):
                u = np.clip((abs_z[mask] - knee) / margin, 0.0, 1.0 - 1e-6)
                z[mask] = np.sign(z[mask]) * (knee + margin * np.arctanh(u))
        elif x_clip_mode == "tanh":
            u = np.clip(z / x_clip, -(1.0 - 1e-6), 1.0 - 1e-6)
            z = x_clip * np.arctanh(u)
        elif x_clip_mode == "hard":
            pass
        else:
            raise ValueError(f"Unsupported x_clip_mode: {x_clip_mode}")

    return z * x_std_arr + x_mean_arr


def select_matched_dilations(window_len: int, kernel_size: int = 3) -> Tuple[List[int], int]:
    """
    Chọn dãy dilation cho Causal TCN (2 conv/block) sao cho:
        RF = 1 + 2 * (kernel_size - 1) * sum(dilations) <= window_len
    """
    step_per_d = 2 * (kernel_size - 1)
    max_sum_d = max(1, (window_len - 1) // step_per_d)
    dils: List[int] = []
    cur_sum = 0
    d = 1
    while cur_sum + d <= max_sum_d:
        dils.append(d)
        cur_sum += d
        d *= 2
    rem = max_sum_d - cur_sum
    if rem > 0 and (len(dils) == 0 or rem >= max(1, dils[-1] // 2)):
        dils.append(rem)
    rf = 1 + step_per_d * sum(dils)
    return dils, rf


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    total_epochs: int,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Hợp nhất Linear Warmup + Cosine Annealing vào một LambdaLR duy nhất,
    đồng bộ mượt mà cả khi --resume với --epochs thay đổi.
    """
    min_ratio = min(1.0, max(0.0, float(min_lr) / max(float(base_lr), 1e-12)))
    warmup = max(0, int(warmup_epochs))
    total = max(1, int(total_epochs))

    def lr_lambda(step_idx: int) -> float:
        if warmup > 0 and step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        if warmup > 0:
            cos_total = max(1, total - warmup)
            progress = min(1.0, float(step_idx - (warmup - 1)) / float(cos_total))
        else:
            cos_total = max(1, total - 1)
            progress = min(1.0, float(step_idx) / float(cos_total))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)


def compute_horizon_weights(horizons: Sequence[int], center_horizon: int, sigma: float) -> np.ndarray:
    """Tạo trọng số ưu tiên quanh deployment horizon (chuẩn hóa trung bình bằng 1.0)."""
    h_arr = np.asarray(horizons, dtype=np.float64)
    if sigma <= 0.0:
        w = np.ones_like(h_arr)
    else:
        w = np.exp(-0.5 * ((h_arr - float(center_horizon)) / float(sigma)) ** 2)
    w = w / np.mean(w)
    return w.astype(np.float32)


class ModelEMA:
    """Exponential Moving Average của trọng số model (cập nhật mỗi optimizer step)."""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY):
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
        for k, v_ema in self.ema.state_dict().items():
            v = msd[k].detach()
            if v_ema.dtype.is_floating_point:
                v_ema.mul_(d).add_(v, alpha=1.0 - d)
            else:
                v_ema.copy_(v)

    def state_dict(self) -> Dict[str, Any]:
        return {"updates": self.updates, "decay": self.decay, "module": self.ema.state_dict()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.updates = int(state.get("updates", 0))
        self.decay = float(state.get("decay", self.decay))
        self.ema.load_state_dict(state["module"])


# ==============================================================================
# 2. KIẾN TRÚC MẠNG DUAL-RATE CAUSAL TCN v3
#    (Gated Dual-Rate Fusion + Physics-Context FiLM + Hook-Offset Bottleneck
#     + Base-Residual Multi-Horizon Torque Head)
# ==============================================================================
class ChannelLayerNorm1d(nn.Module):
    """LayerNorm chỉ chuẩn hóa theo kênh C tại từng bước thời gian t (thuần nhân quả)."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        return self.ln(x_t)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.norm1 = ChannelLayerNorm1d(out_ch)
        self.act1 = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.norm2 = ChannelLayerNorm1d(out_ch)
        self.act2 = nn.SiLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.norm1(self.conv1(x))))
        h = self.drop2(self.act2(self.norm2(self.conv2(h))))
        res = self.downsample(x) if self.downsample is not None else x
        return h + res


class CausalTCNEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        dilations: Sequence[int],
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        blocks = []
        c_in = in_ch
        for d in dilations:
            blocks.append(TemporalBlock(c_in, hidden_ch, kernel_size, d, dropout))
            c_in = hidden_ch
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x[:, :, -1]


class DualRateCausalTCNv3(nn.Module):
    """
    Mạng Dual-Rate Causal TCN v3:
      - Gated Dual-Rate Fusion kết hợp nhánh nhanh (125 Hz) và nhánh chậm (25 Hz, 5s).
      - Physics-Context FiLM (khởi tạo đồng nhất) điều biến theo [mp_hat_ratio, L_declared_ratio].
      - Hook-Offset Auxiliary Bottleneck ước lượng [lx, ly] từ 5s nhánh chậm (hs).
      - Torque Head dạng Base (H=0) + Residual (Delta tau_h) cho các horizon > 0.
    """

    def __init__(
        self,
        in_dim: int,
        fast_dilations: Sequence[int],
        slow_dilations: Sequence[int],
        fast_ch: int = FAST_CHANNELS,
        slow_ch: int = SLOW_CHANNELS,
        fusion_dim: int = FUSION_DIM,
        kernel_size: int = KERNEL_SIZE,
        dropout: float = DROPOUT,
        horizons: Sequence[int] = HORIZONS,
        mp_idx: int = 17,
        l_idx: int = 18,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.fast_dilations = list(fast_dilations)
        self.slow_dilations = list(slow_dilations)
        self.fast_ch = int(fast_ch)
        self.slow_ch = int(slow_ch)
        self.fusion_dim = int(fusion_dim)
        self.kernel_size = int(kernel_size)
        self.horizons = tuple(sorted(int(h) for h in horizons))
        if 0 not in self.horizons:
            raise ValueError(f"Horizons phải chứa H=0 làm base, nhận {self.horizons}")
        self.h0_idx = self.horizons.index(0)
        self.mp_idx = int(mp_idx)
        self.l_idx = int(l_idx)
        self.ctx_idx = [self.mp_idx, self.l_idx]

        self.fast_encoder = CausalTCNEncoder(self.in_dim, self.fast_ch, self.fast_dilations, self.kernel_size, dropout)
        self.slow_encoder = CausalTCNEncoder(self.in_dim, self.slow_ch, self.slow_dilations, self.kernel_size, dropout)

        # Gated Dual-Rate Fusion + Physics-Context FiLM (identity-initialized)
        self.fast_proj = nn.Linear(self.fast_ch, self.fusion_dim)
        self.slow_proj = nn.Linear(self.slow_ch, self.fusion_dim)
        self.fusion_gate = nn.Linear(self.fast_ch + self.slow_ch, self.fusion_dim)
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)
        self.physics_film = nn.Sequential(
            nn.Linear(2, 32),
            nn.SiLU(),
            nn.Linear(32, 2 * self.fusion_dim),
        )
        nn.init.zeros_(self.physics_film[-1].weight)
        nn.init.zeros_(self.physics_film[-1].bias)
        self.fusion_act = nn.SiLU()
        self.fusion_drop = nn.Dropout(dropout)

        # Hook-Offset Auxiliary Bottleneck (5s slow history -> normalized [lx, ly])
        self.offset_head = nn.Sequential(
            nn.Linear(self.slow_ch, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

        # Payload State Bottleneck (normalized [alpha_psi, beta_psi, d_alpha_psi, d_beta_psi])
        self.payload_head = nn.Sequential(
            nn.Linear(self.fusion_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 4),
        )

        # Structured Base (H=0) + Residual (H>0) Torque Head
        self.torque_trunk = nn.Sequential(
            nn.Linear(self.fusion_dim + 4 + 2, 64),
            nn.SiLU(),
        )
        self.torque_base_head = nn.Linear(64, 2)
        self.n_residual_horizons = len(self.horizons) - 1
        if self.n_residual_horizons > 0:
            self.torque_res_head = nn.Linear(64, self.n_residual_horizons * 2)
        else:
            self.torque_res_head = None

    def extract_physics_context(self, x_fast: torch.Tensor) -> torch.Tensor:
        return torch.stack([x_fast[:, self.mp_idx, -1], x_fast[:, self.l_idx, -1]], dim=-1)

    def forward_heads(
        self,
        hf: torch.Tensor,
        hs: torch.Tensor,
        phys_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.fusion_gate(torch.cat([hf, hs], dim=-1)))
        fused = gate * self.fast_proj(hf) + (1.0 - gate) * self.slow_proj(hs)
        fused_norm = self.fusion_norm(fused)

        film = self.physics_film(phys_ctx)
        delta_gamma, beta = torch.split(film, self.fusion_dim, dim=-1)
        backbone_feat = self.fusion_drop(self.fusion_act((1.0 + delta_gamma) * fused_norm + beta))

        payload_pred = self.payload_head(backbone_feat)
        offset_pred = self.offset_head(hs)

        torque_feat = self.torque_trunk(torch.cat([backbone_feat, payload_pred, offset_pred], dim=-1))
        tau_base = self.torque_base_head(torque_feat).unsqueeze(1)  # (B, 1, 2)
        if self.torque_res_head is not None:
            tau_res = self.torque_res_head(torque_feat).view(-1, self.n_residual_horizons, 2)
            tau_non_base = tau_base + tau_res
            if self.h0_idx == 0:
                tau_pred = torch.cat([tau_base, tau_non_base], dim=1)
            else:
                parts = [tau_non_base[:, : self.h0_idx, :], tau_base, tau_non_base[:, self.h0_idx :, :]]
                tau_pred = torch.cat(parts, dim=1)
        else:
            tau_pred = tau_base
        return tau_pred, payload_pred, offset_pred

    def forward(
        self,
        x_fast: torch.Tensor,
        x_slow: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = self.fast_encoder(x_fast)
        hs = self.slow_encoder(x_slow)
        phys_ctx = self.extract_physics_context(x_fast)
        return self.forward_heads(hf, hs, phys_ctx)


# ==============================================================================
# 3. SUY LUẬN STREAMING O(1) (PYTORCH & INCREMENTAL ONNX WRAPPER)
# ==============================================================================
class StreamingCausalConv1d:
    def __init__(self, conv_layer: CausalConv1d):
        self.weight = conv_layer.conv.weight.detach()
        self.bias = conv_layer.conv.bias.detach() if conv_layer.conv.bias is not None else None
        self.in_ch = self.weight.shape[1]
        self.k = conv_layer.kernel_size
        self.d = conv_layer.dilation
        self.buf_len = (self.k - 1) * self.d + 1
        self.buf: Optional[torch.Tensor] = None

    def reset(self, device: torch.device, dtype: torch.dtype) -> None:
        self.buf = torch.zeros((self.in_ch, self.buf_len), device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        if self.buf_len > 1:
            self.buf[:, :-1] = self.buf[:, 1:].clone()
        self.buf[:, -1] = x_t
        taps = self.buf[:, 0 :: self.d]
        out = torch.einsum("ock,ck->o", self.weight, taps)
        if self.bias is not None:
            out = out + self.bias
        return out


class StreamingTemporalBlock:
    def __init__(self, blk: TemporalBlock):
        self.conv1 = StreamingCausalConv1d(blk.conv1)
        self.norm1 = blk.norm1
        self.act1 = blk.act1
        self.conv2 = StreamingCausalConv1d(blk.conv2)
        self.norm2 = blk.norm2
        self.act2 = blk.act2
        if blk.downsample is not None:
            self.ds_w = blk.downsample.weight.detach().squeeze(-1)
            self.ds_b = blk.downsample.bias.detach() if blk.downsample.bias is not None else None
        else:
            self.ds_w = None
            self.ds_b = None

    def reset(self, device: torch.device, dtype: torch.dtype) -> None:
        self.conv1.reset(device, dtype)
        self.conv2.reset(device, dtype)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1.step(self.conv1.step(x_t)))
        h = self.act2(self.norm2.step(self.conv2.step(h)))
        if self.ds_w is not None:
            res = self.ds_w @ x_t
            if self.ds_b is not None:
                res = res + self.ds_b
        else:
            res = x_t
        return h + res


class StreamingEncoder:
    def __init__(self, enc: CausalTCNEncoder):
        self.blocks = [StreamingTemporalBlock(b) for b in enc.blocks]

    def reset(self, device: torch.device, dtype: torch.dtype) -> None:
        for b in self.blocks:
            b.reset(device, dtype)

    def step(self, x_t: torch.Tensor) -> torch.Tensor:
        h = x_t
        for b in self.blocks:
            h = b.step(h)
        return h


class StreamingDualRateTCN:
    def __init__(self, model: DualRateCausalTCNv3, fast_len: int, slow_len: int, slow_stride: int = 5):
        model.eval()
        self.model = model
        self.fast_len = int(fast_len)
        self.slow_len = int(slow_len)
        self.slow_stride = int(slow_stride)
        self.fast_stream = StreamingEncoder(model.fast_encoder)
        self.slow_streams = [StreamingEncoder(model.slow_encoder) for _ in range(self.slow_stride)]
        self.tick = 0

    @torch.no_grad()
    def reset(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> None:
        if device is None:
            device = next(self.model.parameters()).device
        self.fast_stream.reset(device, dtype)
        for s in self.slow_streams:
            s.reset(device, dtype)
        zero_x = torch.zeros(self.model.in_dim, device=device, dtype=dtype)
        for _ in range(self.fast_len):
            self.fast_stream.step(zero_x)
        for s in self.slow_streams:
            for _ in range(self.slow_len):
                s.step(zero_x)
        self.tick = 0

    @torch.no_grad()
    def step(self, x_t: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        mask = getattr(self.model, "input_mask", None)
        x_enc = x_t if mask is None else x_t * mask  # V3: masked sample for the encoders, unmasked for the physics context
        hf = self.fast_stream.step(x_enc).unsqueeze(0)
        phase = self.tick % self.slow_stride
        hs = self.slow_streams[phase].step(x_enc).unsqueeze(0)
        self.tick += 1
        phys_ctx = x_t[list(self.model.ctx_idx)].unsqueeze(0)
        outs = self.model.forward_heads(hf, hs, phys_ctx)
        return tuple(o[0] for o in outs)


class IncrementalStreamingONNXWrapper(nn.Module):
    """
    Wrapper ONNX 1-step O(1) thực sự:
      - Duy trì ring-buffer riêng cho từng lớp CausalConv1d trong fast_encoder và slow_encoder
        (tách theo slow_stride pha).
      - Ở mỗi tick 125 Hz, chỉ cập nhật ring-buffer 1 bước và nhân các tap dilation (kernel_size=3),
        không bao giờ chạy lại batched Conv1d trên toàn cửa sổ 64/125.
    """

    def __init__(self, model: DualRateCausalTCNv3, fast_len: int, slow_len: int, slow_stride: int):
        super().__init__()
        self.model = model
        self.fast_len = int(fast_len)
        self.slow_len = int(slow_len)
        self.slow_stride = int(slow_stride)

        self.fast_specs: List[Dict[str, int]] = []
        self.slow_specs: List[Dict[str, int]] = []

        def register_encoder_params(enc: CausalTCNEncoder, prefix: str, specs: List[Dict[str, int]]) -> None:
            for b_idx, blk in enumerate(enc.blocks):
                for c_idx, conv_layer in enumerate((blk.conv1, blk.conv2)):
                    w = conv_layer.conv.weight.detach()  # (C_out, C_in, K)
                    c_out, c_in, k = w.shape
                    d = conv_layer.dilation
                    buf_len = (k - 1) * d + 1
                    w_flat_t = w.reshape(c_out, c_in * k).t().contiguous()
                    self.register_buffer(f"{prefix}_b{b_idx}_c{c_idx}_w", w_flat_t)
                    if conv_layer.conv.bias is not None:
                        self.register_buffer(f"{prefix}_b{b_idx}_c{c_idx}_b", conv_layer.conv.bias.detach())
                    else:
                        self.register_buffer(f"{prefix}_b{b_idx}_c{c_idx}_b", torch.zeros(c_out, dtype=w.dtype))
                    specs.append(
                        {
                            "block": b_idx,
                            "conv": c_idx,
                            "in_ch": int(c_in),
                            "out_ch": int(c_out),
                            "k": int(k),
                            "d": int(d),
                            "buf_len": int(buf_len),
                        }
                    )
                if blk.downsample is not None:
                    ds_w_t = blk.downsample.weight.detach().squeeze(-1).t().contiguous()
                    self.register_buffer(f"{prefix}_b{b_idx}_ds_w", ds_w_t)
                    if blk.downsample.bias is not None:
                        self.register_buffer(f"{prefix}_b{b_idx}_ds_b", blk.downsample.bias.detach())
                    else:
                        self.register_buffer(
                            f"{prefix}_b{b_idx}_ds_b",
                            torch.zeros(ds_w_t.shape[1], dtype=ds_w_t.dtype),
                        )

        register_encoder_params(model.fast_encoder, "fast", self.fast_specs)
        register_encoder_params(model.slow_encoder, "slow", self.slow_specs)
        self.register_buffer("ctx_index", torch.tensor(list(model.ctx_idx), dtype=torch.long))
        self.num_fast_bufs = len(self.fast_specs)
        self.num_slow_bufs = len(self.slow_specs)

    def _conv_step(
        self,
        x_t: torch.Tensor,
        buf: torch.Tensor,
        prefix: str,
        spec: Dict[str, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        buf_len = spec["buf_len"]
        if buf_len > 1:
            buf_next = torch.cat([buf[:, :, 1:], x_t.unsqueeze(-1)], dim=2)
        else:
            buf_next = x_t.unsqueeze(-1)
        taps = buf_next[:, :, 0 :: spec["d"]]
        w_t = getattr(self, f"{prefix}_b{spec['block']}_c{spec['conv']}_w")
        b = getattr(self, f"{prefix}_b{spec['block']}_c{spec['conv']}_b")
        out = torch.matmul(taps.reshape(-1, spec["in_ch"] * spec["k"]), w_t) + b
        return out, buf_next

    def _run_encoder_step(
        self,
        x_t: torch.Tensor,
        enc: CausalTCNEncoder,
        prefix: str,
        specs: List[Dict[str, int]],
        bufs: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        h = x_t
        next_bufs: List[torch.Tensor] = []
        for b_idx, blk in enumerate(enc.blocks):
            s1 = specs[2 * b_idx]
            s2 = specs[2 * b_idx + 1]
            y1, next_b1 = self._conv_step(h, bufs[2 * b_idx], prefix, s1)
            h1 = blk.act1(blk.norm1.step(y1))
            y2, next_b2 = self._conv_step(h1, bufs[2 * b_idx + 1], prefix, s2)
            h2 = blk.act2(blk.norm2.step(y2))
            next_bufs.append(next_b1)
            next_bufs.append(next_b2)
            if blk.downsample is not None:
                ds_w_t = getattr(self, f"{prefix}_b{b_idx}_ds_w")
                ds_b = getattr(self, f"{prefix}_b{b_idx}_ds_b")
                res = torch.matmul(h, ds_w_t) + ds_b
            else:
                res = h
            h = h2 + res
        return h, next_bufs

    @torch.no_grad()
    def initial_states(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Tạo ring-buffer đã pre-warm bằng zero_x để cold-start khớp 100% batched padding."""
        if device is None:
            device = next(self.model.parameters()).device
        stream = StreamingDualRateTCN(self.model, self.fast_len, self.slow_len, self.slow_stride)
        stream.reset(device=device, dtype=dtype)

        fast_bufs: List[torch.Tensor] = []
        for blk in stream.fast_stream.blocks:
            fast_bufs.append(blk.conv1.buf.unsqueeze(0).expand(batch_size, -1, -1).contiguous())
            fast_bufs.append(blk.conv2.buf.unsqueeze(0).expand(batch_size, -1, -1).contiguous())

        slow_bufs: List[torch.Tensor] = []
        for b_idx in range(len(self.model.slow_encoder.blocks)):
            c1_per_phase = torch.stack(
                [stream.slow_streams[p].blocks[b_idx].conv1.buf for p in range(self.slow_stride)],
                dim=0,
            )
            c2_per_phase = torch.stack(
                [stream.slow_streams[p].blocks[b_idx].conv2.buf for p in range(self.slow_stride)],
                dim=0,
            )
            slow_bufs.append(c1_per_phase.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous())
            slow_bufs.append(c2_per_phase.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous())

        slow_phase = torch.zeros((), dtype=torch.long, device=device)
        return slow_phase, fast_bufs, slow_bufs

    def get_buffer_io_names(self) -> Tuple[List[str], List[str]]:
        in_names = ["x_t", "slow_phase"]
        in_names += [f"fast_buf_{i}" for i in range(self.num_fast_bufs)]
        in_names += [f"slow_buf_{i}" for i in range(self.num_slow_bufs)]
        head_names = list(getattr(self.model, "HEAD_OUTPUT_NAMES", ("tau_pred_norm", "payload_pred_norm", "offset_pred_norm")))
        out_names = head_names + ["slow_phase_next"]
        out_names += [f"fast_buf_{i}_next" for i in range(self.num_fast_bufs)]
        out_names += [f"slow_buf_{i}_next" for i in range(self.num_slow_bufs)]
        return in_names, out_names

    def forward(
        self,
        x_t: torch.Tensor,
        slow_phase: torch.Tensor,
        *all_bufs: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        fast_bufs = all_bufs[: self.num_fast_bufs]
        slow_bufs = all_bufs[self.num_fast_bufs :]

        mask = getattr(self.model, "input_mask", None)
        x_enc = x_t if mask is None else x_t * mask.view(1, -1)  # V3: encoders see the masked sample

        hf, fast_next_bufs = self._run_encoder_step(
            x_enc, self.model.fast_encoder, "fast", self.fast_specs, fast_bufs
        )

        active_slow_bufs = [sb[:, slow_phase, :, :] for sb in slow_bufs]
        hs, active_slow_next = self._run_encoder_step(
            x_enc, self.model.slow_encoder, "slow", self.slow_specs, active_slow_bufs
        )
        phase_mask = (
            torch.arange(self.slow_stride, device=slow_phase.device) == slow_phase
        ).view(1, self.slow_stride, 1, 1)
        slow_next_bufs = [
            torch.where(phase_mask, cur_next.unsqueeze(1), orig_sb)
            for cur_next, orig_sb in zip(active_slow_next, slow_bufs)
        ]
        next_phase = torch.remainder(slow_phase + 1, self.slow_stride)

        phys_ctx = torch.index_select(x_t, 1, self.ctx_index)
        heads = self.model.forward_heads(hf, hs, phys_ctx)
        return (*heads, next_phase, *fast_next_bufs, *slow_next_bufs)


class DeploymentSafetyWrapper:
    def __init__(
        self,
        horizon: int = DEPLOYMENT_HORIZON,
        horizons: Sequence[int] = HORIZONS,
        fade_in_seconds: float = DEPLOYMENT_FADE_IN_SECONDS,
        tau_max_nm: float = DEPLOYMENT_TAU_MAX_NM,
        slew_nm_per_s: float = DEPLOYMENT_TAU_SLEW_NM_PER_S,
        max_swing_rad: float = DEPLOYMENT_MAX_SWING_RAD,
    ):
        if int(horizon) not in horizons:
            raise ValueError(f"Deployment horizon {horizon} not in model horizons {tuple(horizons)}")
        self.horizon_index = tuple(horizons).index(int(horizon))
        self.horizon = int(horizon)
        self.fade_in_seconds = float(fade_in_seconds)
        self.tau_max_nm = float(tau_max_nm)
        self.slew_nm_per_s = float(slew_nm_per_s)
        self.max_swing_rad = float(max_swing_rad)
        self.elapsed_s = 0.0
        self.previous_tau: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.elapsed_s = 0.0
        self.previous_tau = None

    def apply(
        self,
        tau_pred_horizons: np.ndarray,
        swing_pred: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        tau_values = np.asarray(tau_pred_horizons, dtype=np.float64)
        swing_values = np.asarray(swing_pred, dtype=np.float64)
        if tau_values.ndim != 2 or tau_values.shape[1] != 2:
            raise ValueError(f"Expected torque predictions shaped (horizons, 2), got {tau_values.shape}")
        if self.horizon_index >= len(tau_values):
            raise ValueError(f"Deployment horizon index out of range: {self.horizon_index}")
        selected = tau_values[self.horizon_index].copy()
        if swing_values.ndim != 1 or swing_values.size < 2:
            raise ValueError(f"Expected payload prediction with at least two angles, got {swing_values.shape}")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {dt}")
        unsafe = (
            not np.isfinite(selected).all()
            or not np.isfinite(swing_values).all()
            or np.max(np.abs(swing_values[:2])) > self.max_swing_rad
        )
        self.elapsed_s += dt
        if unsafe:
            target = np.zeros_like(selected)
        else:
            fade = min(1.0, self.elapsed_s / max(self.fade_in_seconds, dt))
            target = np.clip(selected * fade, -self.tau_max_nm, self.tau_max_nm)

        if self.previous_tau is None:
            self.previous_tau = np.zeros_like(target)
        max_delta = self.slew_nm_per_s * dt
        output = self.previous_tau + np.clip(target - self.previous_tau, -max_delta, max_delta)
        self.previous_tau = output
        return output.copy()

    def apply_smc_attitude(
        self, tau_pred_horizons: np.ndarray, payload_pred: np.ndarray, dt: float
    ) -> Dict[str, float]:
        """Map safe compensation to attitude SMC; yaw is explicitly untouched."""
        roll_pitch = self.apply(tau_pred_horizons, payload_pred, dt)
        return {
            "tau_comp_x": float(roll_pitch[0]),
            "tau_comp_y": float(roll_pitch[1]),
            "tau_comp_z": 0.0,
        }


def count_analytical_macs(model: DualRateCausalTCNv3, fast_len: int, slow_len: int) -> Tuple[int, int]:
    def enc_macs(enc: CausalTCNEncoder, seq_len: int) -> Tuple[int, int]:
        m_batch, m_step = 0, 0
        for blk in enc.blocks:
            for c in (blk.conv1.conv, blk.conv2.conv):
                mac_t = c.in_channels * c.out_channels * c.kernel_size[0]
                m_batch += mac_t * seq_len
                m_step += mac_t
            if blk.downsample is not None:
                mac_t = blk.downsample.in_channels * blk.downsample.out_channels
                m_batch += mac_t * seq_len
                m_step += mac_t
        return m_batch, m_step

    fb, fs = enc_macs(model.fast_encoder, fast_len)
    sb, ss = enc_macs(model.slow_encoder, slow_len)
    head_macs = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and not name.startswith(("fast_encoder", "slow_encoder")):
            head_macs += m.in_features * m.out_features
    return fb + sb + head_macs, fs + ss + head_macs


# ==============================================================================
# 4. NẠP DỮ LIỆU LÊN GPU (SQRT-BALANCED SAMPLING) & PHYSICS LOSS CHÍNH XÁC
# ==============================================================================
class GPUResidentEpisodeStore:
    def __init__(
        self,
        episodes_x: List[np.ndarray],
        episodes_y: List[np.ndarray],
        fast_len: int,
        slow_len: int,
        slow_stride: int,
        horizons: Sequence[int],
        device: torch.device,
        episodes_taut: Optional[List[np.ndarray]] = None,
        episodes_in3: Optional[List[np.ndarray]] = None,
        episodes_physics_state: Optional[List[np.ndarray]] = None,
        episodes_traj_type: Optional[List[int]] = None,
        physical_params: Optional[Dict[str, float]] = None,
        x_norm_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.fast_len = int(fast_len)
        self.slow_len = int(slow_len)
        self.slow_stride = int(slow_stride)
        self.horizons = tuple(int(h) for h in horizons)
        self.max_h = max(self.horizons)
        self.min_steady_t = max(self.fast_len - 1, (self.slow_len - 1) * self.slow_stride)
        self.device = device

        phys_p = physical_params or DEFAULT_PHYSICAL_PARAMS
        pad_left = self.min_steady_t
        in_dim = episodes_x[0].shape[1]
        out_dim = episodes_y[0].shape[1]

        chunks_x: List[np.ndarray] = []
        chunks_y: List[np.ndarray] = []
        chunks_taut: List[np.ndarray] = []
        chunks_in3: List[np.ndarray] = []
        chunks_state: List[np.ndarray] = []
        chunks_traj: List[np.ndarray] = []
        chunks_physics_valid: List[np.ndarray] = []

        steady_gidx: List[np.ndarray] = []
        cold_gidx: List[np.ndarray] = []
        steady_ep_ranges: List[Tuple[int, int]] = []
        cold_ep_ranges: List[Tuple[int, int]] = []
        steady_cursor = 0
        cold_cursor = 0
        cursor = 0

        if episodes_taut is None:
            episodes_taut = [np.ones(len(y), dtype=np.bool_) for y in episodes_y]
        if episodes_traj_type is None:
            episodes_traj_type = [0 for _ in episodes_y]
        if episodes_in3 is None:
            episodes_in3 = []
            for x in episodes_x:
                if x_norm_cfg is not None:
                    raw_x = unnormalize_x(
                        x,
                        x_norm_cfg["x_mean"],
                        x_norm_cfg["x_std"],
                        x_clip=float(x_norm_cfg.get("x_clip", 0.0)),
                        x_clip_mode=str(x_norm_cfg.get("x_clip_mode", "hard")),
                        soft_clip_knee_ratio=float(x_norm_cfg.get("soft_clip_knee_ratio", 0.7)),
                    )
                    mp_idx = int(x_norm_cfg.get("mp_idx", in_dim - 2))
                    l_idx = int(x_norm_cfg.get("l_idx", in_dim - 1))
                else:
                    raw_x = x
                    mp_idx = in_dim - 2
                    l_idx = in_dim - 1
                mq_val = float(phys_p.get("mq", DEFAULT_PHYSICAL_PARAMS["mq"]))
                l_ref_val = float(phys_p.get("L_ref", DEFAULT_PHYSICAL_PARAMS["L_ref"]))
                min_l_val = float(phys_p.get("min_rope_length", DEFAULT_PHYSICAL_PARAMS["min_rope_length"]))
                episodes_in3.append(
                    np.asarray(
                        [
                            mq_val,
                            max(0.0, mq_val * float(np.median(raw_x[:, mp_idx]))),
                            float(phys_p.get("lx_nom", 0.0)),
                            float(phys_p.get("ly_nom", 0.0)),
                            float(phys_p.get("lz", 0.05)),
                            max(min_l_val, l_ref_val * float(np.median(raw_x[:, l_idx]))),
                            float(phys_p.get("g", 9.81)),
                            float(phys_p.get("Ixx", 0.0227)),
                            float(phys_p.get("Iyy", 0.0227)),
                            float(phys_p.get("Izz", 0.0420)),
                        ],
                        dtype=np.float32,
                    )
                )

        has_physics_state = episodes_physics_state is not None
        state_iter = episodes_physics_state if has_physics_state else [None] * len(episodes_x)

        for x_ep, y_ep, taut_ep, in3_ep, state_ep, traj_type in zip(
            episodes_x, episodes_y, episodes_taut, episodes_in3, state_iter, episodes_traj_type
        ):
            T = len(x_ep)
            if T <= self.max_h + 1:
                continue
            if len(taut_ep) != T or np.asarray(in3_ep).shape != (10,):
                raise ValueError("Mỗi episode phải có taut_mask dài T và vector in3 có đúng 10 phần tử.")
            x_pad = np.zeros((pad_left + T, in_dim), dtype=np.float32)
            y_pad = np.zeros((pad_left + T, out_dim), dtype=np.float32)
            x_pad[pad_left:] = x_ep
            y_pad[pad_left:] = y_ep
            chunks_x.append(x_pad)
            chunks_y.append(y_pad)

            taut_pad = np.zeros(pad_left + T, dtype=np.bool_)
            taut_pad[pad_left:] = np.asarray(taut_ep, dtype=np.bool_)
            chunks_taut.append(taut_pad)

            in3_pad = np.zeros((pad_left + T, 10), dtype=np.float32)
            in3_pad[pad_left:] = np.asarray(in3_ep, dtype=np.float32)
            chunks_in3.append(in3_pad)

            traj_pad = np.zeros(pad_left + T, dtype=np.int64)
            traj_pad[pad_left:] = int(traj_type)
            chunks_traj.append(traj_pad)

            if has_physics_state:
                if state_ep is None or state_ep.shape != (T, 24):
                    raise ValueError(f"physics_state phải có shape ({T}, 24)")
                state_pad = np.zeros((pad_left + T, 24), dtype=np.float32)
                state_pad[pad_left:] = state_ep
                chunks_state.append(state_pad)
                row_nonzero = np.any(state_ep != 0.0, axis=1) & np.all(np.isfinite(state_ep), axis=1)
                phys_valid = np.zeros(pad_left + T, dtype=np.bool_)
                phys_valid[pad_left:] = row_nonzero
                chunks_physics_valid.append(phys_valid)
            else:
                chunks_physics_valid.append(np.zeros(pad_left + T, dtype=np.bool_))

            max_t = T - 1 - self.max_h
            cold_end = min(self.min_steady_t, max_t + 1)
            if cold_end > 0:
                c_arr = np.arange(cursor + pad_left, cursor + pad_left + cold_end, dtype=np.int64)
                cold_gidx.append(c_arr)
                cold_ep_ranges.append((cold_cursor, len(c_arr)))
                cold_cursor += len(c_arr)
            if max_t >= self.min_steady_t:
                s_arr = np.arange(
                    cursor + pad_left + self.min_steady_t, cursor + pad_left + max_t + 1, dtype=np.int64
                )
                steady_gidx.append(s_arr)
                steady_ep_ranges.append((steady_cursor, len(s_arr)))
                steady_cursor += len(s_arr)
            cursor += pad_left + T

        self.X = torch.from_numpy(np.concatenate(chunks_x, axis=0)).to(device=device, dtype=torch.float32)
        self.Y = torch.from_numpy(np.concatenate(chunks_y, axis=0)).to(device=device, dtype=torch.float32)
        self.P = torch.from_numpy(np.concatenate(chunks_in3, axis=0)).to(device=device, dtype=torch.float32)
        self.traj_type = torch.from_numpy(np.concatenate(chunks_traj, axis=0)).to(device=device, dtype=torch.long)
        self.taut = torch.from_numpy(np.concatenate(chunks_taut, axis=0)).to(device=device)
        self.physics_valid = (
            torch.from_numpy(np.concatenate(chunks_physics_valid, axis=0)).to(device=device) & self.taut
        )
        self.S: Optional[torch.Tensor] = (
            torch.from_numpy(np.concatenate(chunks_state, axis=0)).to(device=device, dtype=torch.float32)
            if has_physics_state
            else None
        )

        self.steady_idx = torch.from_numpy(
            np.concatenate(steady_gidx, axis=0) if steady_gidx else np.empty(0, dtype=np.int64)
        ).to(device=device)
        self.cold_idx = torch.from_numpy(
            np.concatenate(cold_gidx, axis=0) if cold_gidx else np.empty(0, dtype=np.int64)
        ).to(device=device)

        self.steady_ep_starts = torch.tensor(
            [r[0] for r in steady_ep_ranges], device=device, dtype=torch.long
        )
        self.steady_ep_lens = torch.tensor(
            [r[1] for r in steady_ep_ranges], device=device, dtype=torch.long
        )
        self.cold_ep_starts = torch.tensor(
            [r[0] for r in cold_ep_ranges], device=device, dtype=torch.long
        )
        self.cold_ep_lens = torch.tensor(
            [r[1] for r in cold_ep_ranges], device=device, dtype=torch.long
        )

        self.fast_offsets = torch.arange(-(self.fast_len - 1), 1, device=device, dtype=torch.long)
        self.slow_offsets = torch.arange(
            -(self.slow_len - 1) * self.slow_stride, 1, self.slow_stride, device=device, dtype=torch.long
        )
        self.h_offsets = torch.tensor(self.horizons, device=device, dtype=torch.long)

    def fetch_batch(
        self, g_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fast_pos = g_indices.unsqueeze(1) + self.fast_offsets.unsqueeze(0)
        slow_pos = g_indices.unsqueeze(1) + self.slow_offsets.unsqueeze(0)
        tau_pos = g_indices.unsqueeze(1) + self.h_offsets.unsqueeze(0)

        x_fast = self.X[fast_pos].transpose(1, 2).contiguous()
        x_slow = self.X[slow_pos].transpose(1, 2).contiguous()
        y_tau = self.Y[tau_pos, :2]
        y_payload = self.Y[g_indices, 2:6]
        y_offset = self.P[g_indices, 2:4]
        return x_fast, x_slow, y_tau, y_payload, y_offset

    def fetch_physics_batch(
        self, g_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return physics_state (B, 24), taut/state mask (B,), and per-sample in3 (B, 10)."""
        if self.S is None:
            raise RuntimeError("Store không chứa physics_state; không thể tính physics loss.")
        return self.S[g_indices], self.physics_valid[g_indices], self.P[g_indices]

    def _sample_pool_balanced(
        self,
        pool_idx: torch.Tensor,
        ep_starts: torch.Tensor,
        ep_lens: torch.Tensor,
        n_samples: int,
        alpha: float,
    ) -> torch.Tensor:
        if n_samples <= 0 or len(pool_idx) == 0:
            return torch.empty(0, device=self.device, dtype=torch.long)
        if abs(alpha - 1.0) < 1e-6 or len(ep_lens) == 0:
            sel = torch.randint(0, len(pool_idx), (n_samples,), device=self.device)
            return pool_idx[sel]
        weights = ep_lens.float().pow(alpha)
        ep_choices = torch.multinomial(weights, num_samples=n_samples, replacement=True)
        chosen_lens = ep_lens[ep_choices]
        local_off = (torch.rand(n_samples, device=self.device) * chosen_lens.float()).long()
        local_off = torch.minimum(local_off, chosen_lens - 1)
        return pool_idx[ep_starts[ep_choices] + local_off]

    def sample_epoch_indices(
        self,
        num_samples: int,
        cold_start_prob: float,
        alpha: float = EPISODE_SAMPLING_ALPHA,
    ) -> torch.Tensor:
        """Lấy mẫu cân bằng theo episode p_e ~ N_e^alpha (mặc định alpha=0.5)."""
        if cold_start_prob <= 0.0 or len(self.cold_idx) == 0:
            return self._sample_pool_balanced(
                self.steady_idx, self.steady_ep_starts, self.steady_ep_lens, num_samples, alpha
            )
        n_cold = int(round(num_samples * cold_start_prob))
        n_steady = num_samples - n_cold
        s_sel = self._sample_pool_balanced(
            self.steady_idx, self.steady_ep_starts, self.steady_ep_lens, n_steady, alpha
        )
        c_sel = self._sample_pool_balanced(
            self.cold_idx, self.cold_ep_starts, self.cold_ep_lens, n_cold, alpha
        )
        combined = torch.cat([s_sel, c_sel], dim=0)
        perm = torch.randperm(len(combined), device=self.device)
        return combined[perm]


def load_payload_dynamics():
    """Nạp quad_payload_dynamics từ dynamics_torch.py nằm cùng thư mục dự án."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    try:
        from dynamics_torch import quad_payload_dynamics
        return quad_payload_dynamics, "dynamics_torch"
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Không tìm thấy module 'dynamics_torch.py' trong {TRAINING_DIR}. "
            "Physics-informed training và sanity check yêu cầu dynamics_torch.py."
        ) from exc


def cardan_unit_vec_and_rate_torch(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    d_alpha: torch.Tensor,
    d_beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chuyển (alpha, beta, d_alpha, d_beta) sang (e, de) khả vi."""
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    cb, sb = torch.cos(beta), torch.sin(beta)
    e = torch.stack([ca * sb, -sa, ca * cb], dim=-1)
    de = torch.stack(
        [
            -sa * sb * d_alpha + ca * cb * d_beta,
            -ca * d_alpha,
            -sa * cb * d_alpha - ca * sb * d_beta,
        ],
        dim=-1,
    )
    return e, de


def cardan_from_unit_vec_and_rate_torch(
    e: torch.Tensor,
    de: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nghịch đảo khả vi từ (e, de) sang (alpha, beta, d_alpha, d_beta)."""
    ex, ey, ez = e[..., 0], e[..., 1], e[..., 2]
    dex, dey, dez = de[..., 0], de[..., 1], de[..., 2]

    ey_clip = ey.clamp(-0.999999, 0.999999)
    alpha = -torch.asin(ey_clip)
    beta = torch.atan2(ex, ez)

    ca_safe = torch.cos(alpha).clamp_min(1e-4)
    denom_xz = (ex.square() + ez.square()).clamp_min(1e-6)
    d_alpha = -dey / ca_safe
    d_beta = (ez * dex - ex * dez) / denom_xz
    return alpha, beta, d_alpha, d_beta


def yaw_free_to_inertial_swing_torch(
    swing_psi: torch.Tensor,
    psi: torch.Tensor,
    d_psi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chuyển đổi khả vi chính xác tuyệt đối trạng thái thanh treo từ hệ Yaw-Free
    sang hệ Quán tính NED:
        e_I = R_z(psi) e_psi
        de_I = R_z(psi) (de_psi + [0, 0, d_psi]^T x e_psi)
    """
    alpha_psi = swing_psi[..., 0]
    beta_psi = swing_psi[..., 1]
    d_alpha_psi = swing_psi[..., 2]
    d_beta_psi = swing_psi[..., 3]

    e_psi, de_psi = cardan_unit_vec_and_rate_torch(alpha_psi, beta_psi, d_alpha_psi, d_beta_psi)
    cpsi, spsi = torch.cos(psi), torch.sin(psi)

    e_I = torch.stack(
        [
            cpsi * e_psi[..., 0] - spsi * e_psi[..., 1],
            spsi * e_psi[..., 0] + cpsi * e_psi[..., 1],
            e_psi[..., 2],
        ],
        dim=-1,
    )
    # omega_z x e_psi = [-d_psi * e_psi_y, d_psi * e_psi_x, 0]
    de_psi_rot = torch.stack(
        [
            de_psi[..., 0] - d_psi * e_psi[..., 1],
            de_psi[..., 1] + d_psi * e_psi[..., 0],
            de_psi[..., 2],
        ],
        dim=-1,
    )
    de_I = torch.stack(
        [
            cpsi * de_psi_rot[..., 0] - spsi * de_psi_rot[..., 1],
            spsi * de_psi_rot[..., 0] + cpsi * de_psi_rot[..., 1],
            de_psi_rot[..., 2],
        ],
        dim=-1,
    )
    return cardan_from_unit_vec_and_rate_torch(e_I, de_I)


def inertial_to_yaw_free_swing_torch(
    swing_I: torch.Tensor,
    psi: torch.Tensor,
    d_psi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chuyển đổi khả vi chính xác từ hệ Quán tính NED sang Yaw-Free."""
    alpha_I = swing_I[..., 0]
    beta_I = swing_I[..., 1]
    d_alpha_I = swing_I[..., 2]
    d_beta_I = swing_I[..., 3]

    e_I, de_I = cardan_unit_vec_and_rate_torch(alpha_I, beta_I, d_alpha_I, d_beta_I)
    cpsi, spsi = torch.cos(psi), torch.sin(psi)

    e_psi = torch.stack(
        [
            cpsi * e_I[..., 0] + spsi * e_I[..., 1],
            -spsi * e_I[..., 0] + cpsi * e_I[..., 1],
            e_I[..., 2],
        ],
        dim=-1,
    )
    de_I_rot = torch.stack(
        [
            cpsi * de_I[..., 0] + spsi * de_I[..., 1],
            -spsi * de_I[..., 0] + cpsi * de_I[..., 1],
            de_I[..., 2],
        ],
        dim=-1,
    )
    de_psi = torch.stack(
        [
            de_I_rot[..., 0] + d_psi * e_psi[..., 1],
            de_I_rot[..., 1] - d_psi * e_psi[..., 0],
            de_I_rot[..., 2],
        ],
        dim=-1,
    )
    return cardan_from_unit_vec_and_rate_torch(e_psi, de_psi)


def physics_swing_acceleration_loss(
    swing_pred_norm: torch.Tensor,
    physics_state: torch.Tensor,
    in3_phys: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    physics_valid: torch.Tensor,
    quad_payload_dynamics,
    physical_limits: Dict[str, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ràng buộc gia tốc góc lắc theo phương trình Euler-Lagrange của dynamics_torch.py:
      - Chuyển đổi khả vi Yaw-Free -> Inertial NED dùng (psi, d_psi) từ physics_state.
      - Khai thác đặc tính cấu trúc B_{6:8,:} == 0 và M_{6:8,6:8} = diag(mp*l^2, mp*l^2*cos^2(alpha_I))
        để tính trực tiếp ddq_{6:8} = -M_{6:8,6:8}^{-1} (M_{6:8,0:6} ddq_{0:6} + C_{6:8,:} dq + G_{6:8})
        và so với ddq_{6:8} trong physics_state (SavGol smoothed).
    """
    device_type = swing_pred_norm.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        y_mean_f = y_mean.float()
        y_std_f = y_std.float()
        state_f = physics_state.float()
        in3_f = in3_phys.float()

        swing_psi_phys = swing_pred_norm.float() * y_std_f[2:6] + y_mean_f[2:6]
        swing_finite = torch.isfinite(swing_psi_phys).all(dim=1)
        swing_psi_phys = torch.nan_to_num(swing_psi_phys, nan=0.0, posinf=0.0, neginf=0.0)

        angle_limit = PHYSICS_DEFAULTS["max_angle_rad"]
        rate_limit = PHYSICS_DEFAULTS["max_rate_rads"]
        swing_psi_clamped = torch.stack(
            [
                swing_psi_phys[:, 0].clamp(-angle_limit, angle_limit),
                swing_psi_phys[:, 1].clamp(-angle_limit, angle_limit),
                swing_psi_phys[:, 2].clamp(-rate_limit, rate_limit),
                swing_psi_phys[:, 3].clamp(-rate_limit, rate_limit),
            ],
            dim=-1,
        )

        state_finite = torch.isfinite(state_f).all(dim=1)
        state_clean = torch.nan_to_num(state_f, nan=0.0, posinf=0.0, neginf=0.0)
        q_gt = state_clean[:, 0:8]
        dq_gt = state_clean[:, 8:16]
        ddq_uav = state_clean[:, 16:22]
        target_swing_accel = state_clean[:, 22:24]

        alpha_I_pred, beta_I_pred, d_alpha_I_pred, d_beta_I_pred = yaw_free_to_inertial_swing_torch(
            swing_psi_clamped, q_gt[:, 5], dq_gt[:, 5]
        )
        alpha_I_pred = alpha_I_pred.clamp(-angle_limit, angle_limit)

        q_state = torch.cat(
            [q_gt[:, 0:6], alpha_I_pred.unsqueeze(-1), beta_I_pred.unsqueeze(-1)], dim=-1
        )
        dq_state = torch.cat(
            [dq_gt[:, 0:6], d_alpha_I_pred.unsqueeze(-1), d_beta_I_pred.unsqueeze(-1)], dim=-1
        )

        min_l = float(physical_limits.get("min_rope_length", 0.2))
        max_l = float(physical_limits.get("max_rope_length", 3.0))
        physical_valid = (
            torch.isfinite(in3_f).all(dim=1)
            & (in3_f[:, 0] > 0.0)
            & (in3_f[:, 1] > PHYSICS_DEFAULTS["min_mp_kg"])
            & (in3_f[:, 5] >= min_l * 0.5)
            & (in3_f[:, 5] <= max_l * 1.5)
            & (in3_f[:, 6] > 0.0)
            & (torch.cos(alpha_I_pred).abs() > 1e-3)
        )
        in3 = torch.nan_to_num(in3_f, nan=0.0, posinf=0.0, neginf=0.0).clone()
        in3[:, 0] = in3[:, 0].clamp(0.1, 100.0)
        in3[:, 1] = in3[:, 1].clamp(PHYSICS_DEFAULTS["min_mp_kg"], 10.0)
        in3[:, 2:5] = in3[:, 2:5].clamp(-1.0, 1.0)
        in3[:, 5] = in3[:, 5].clamp(min_l, max_l)
        in3[:, 6] = in3[:, 6].clamp(1.0, 20.0)
        in3[:, 7:10] = in3[:, 7:10].clamp(1e-5, 10.0)

        mass_matrix, coriolis, gravity, _ = quad_payload_dynamics(q_state, dq_state, in3)
        rhs_68 = -(
            torch.bmm(mass_matrix[:, 6:8, :6], ddq_uav.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(coriolis[:, 6:8, :], dq_state.unsqueeze(-1)).squeeze(-1)
            + gravity[:, 6:8]
        )
        mp = in3[:, 1]
        l = in3[:, 5]
        ca = torch.cos(alpha_I_pred)
        m66 = (mp * l.square()).clamp_min(1e-6)
        m77 = (mp * l.square() * ca.square()).clamp_min(1e-6)
        raw_pred_accel = torch.stack([rhs_68[:, 0] / m66, rhs_68[:, 1] / m77], dim=-1)

        pred_finite = torch.isfinite(raw_pred_accel).all(dim=1)
        accel_limit = PHYSICS_DEFAULTS["max_accel_rads2"]
        predicted_swing_accel = torch.nan_to_num(
            raw_pred_accel, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(-accel_limit, accel_limit)
        target_swing_accel = target_swing_accel.clamp(-accel_limit, accel_limit)

        valid = physics_valid & physical_valid & state_finite & swing_finite & pred_finite
        normalized_error = (
            predicted_swing_accel - target_swing_accel
        ) / PHYSICS_DEFAULTS["accel_loss_scale"]
        per_sample = F.smooth_l1_loss(
            normalized_error, torch.zeros_like(normalized_error), reduction="none"
        ).mean(dim=1)
        physics_loss = (per_sample * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
        return physics_loss, valid.sum()


@torch.no_grad()
def offline_physics_sanity_check(ds: Dict[str, Any], device: torch.device, max_episodes: int = 3) -> Dict[str, Any]:
    """
    Kiểm định offline trên float64:
      1. Tái tạo tau_comp thô từ physics_state & in3.
      2. Kiểm chứng phép chuyển đổi Yaw-Free <-> Inertial NED (1e-16 roundtrip).
      3. Kiểm chứng B_{6:8,:} == 0, M_{6:8,6:8} = diag(mp*l^2, mp*l^2*cos^2(alpha_I))
         và tính trực tiếp ddq_{6:8} so với solve 8x8.
    """
    dynamics_fn, dynamics_source = load_payload_dynamics()
    phys_meta = ds["physical_params"]
    tau_mode = ds["window_config"].get("tau_mode", "residual")

    in3_nominal = torch.tensor(
        [
            phys_meta["mq"],
            phys_meta["mp_nom"],
            phys_meta["lx_nom"],
            phys_meta["ly_nom"],
            phys_meta["lz"],
            1.0,
            phys_meta["g"],
            phys_meta["Ixx"],
            phys_meta["Iyy"],
            phys_meta["Izz"],
        ],
        device=device,
        dtype=torch.float64,
    )
    offset_ids = [
        idx
        for idx, in3 in enumerate(ds["train_in3"])
        if np.hypot(float(in3[2]), float(in3[3])) > 1e-4
        and ds["train_physics_state"][idx].shape[1] == 24
        and np.any(ds["train_physics_state"][idx])
    ][:max_episodes]
    if not offset_ids:
        raise ValueError(
            "Physics sanity check yêu cầu ít nhất một episode train có lx hoặc ly khác 0 "
            "và physics_state đã lưu; hãy preprocess dataset mới."
        )

    max_tau_error = 0.0
    max_yaw_angle_error = 0.0
    max_roundtrip_error = 0.0
    max_b68_norm = 0.0
    max_m68_struct_error = 0.0
    max_direct_vs_solve_error = 0.0
    sign_checks = 0

    for ep_id in offset_ids:
        state = torch.from_numpy(ds["train_physics_state"][ep_id]).to(device=device, dtype=torch.float64)
        q_state, dq_state, ddq_state = state[:, :8], state[:, 8:16], state[:, 16:24]
        in3 = torch.from_numpy(ds["train_in3"][ep_id]).to(device=device, dtype=torch.float64)
        in3 = in3.unsqueeze(0).expand(len(state), -1).contiguous()
        mass, coriolis, gravity, actuation = dynamics_fn(q_state, dq_state, in3)

        max_b68_norm = max(max_b68_norm, float(actuation[:, 6:8, :].abs().max().item()))
        mp = in3[:, 1]
        l = in3[:, 5]
        ca = torch.cos(q_state[:, 6])
        m66_exp = mp * l.square()
        m77_exp = mp * l.square() * ca.square()
        struct_err = max(
            float((mass[:, 6, 6] - m66_exp).abs().max().item()),
            float((mass[:, 7, 7] - m77_exp).abs().max().item()),
            float(mass[:, 6, 7].abs().max().item()),
            float(mass[:, 7, 6].abs().max().item()),
        )
        max_m68_struct_error = max(max_m68_struct_error, struct_err)

        # Direct ddq_{6:8} vs exact 8x8 solve when Bu = Q[:, :6] and ddq_{0:6} matches
        rhs_68 = -(
            torch.bmm(mass[:, 6:8, :6], ddq_state[:, :6].unsqueeze(-1)).squeeze(-1)
            + torch.bmm(coriolis[:, 6:8, :], dq_state.unsqueeze(-1)).squeeze(-1)
            + gravity[:, 6:8]
        )
        ddq_68_direct = torch.stack([rhs_68[:, 0] / m66_exp, rhs_68[:, 1] / m77_exp], dim=-1)
        ddq_consistent = torch.cat([ddq_state[:, :6], ddq_68_direct], dim=-1)
        q_consistent = (
            torch.bmm(mass, ddq_consistent.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(coriolis, dq_state.unsqueeze(-1)).squeeze(-1)
            + gravity
        )
        # q_consistent[:, 6:8] is identically 0; solve M * x = (q_consistent - C*dq - G) -> ddq_consistent
        rhs_consistent = q_consistent - torch.bmm(coriolis, dq_state.unsqueeze(-1)).squeeze(-1) - gravity
        ddq_solved = torch.linalg.solve(mass, rhs_consistent.unsqueeze(-1)).squeeze(-1)
        max_direct_vs_solve_error = max(
            max_direct_vs_solve_error,
            float((ddq_solved[:, 6:8] - ddq_68_direct).abs().max().item()),
        )

        # Tau reconstruction check
        q_full = (
            torch.bmm(mass, ddq_state.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(coriolis, dq_state.unsqueeze(-1)).squeeze(-1)
            + gravity
        )
        if tau_mode == "residual":
            nominal = in3.clone()
            nominal[:, 1] = in3_nominal[1]
            nominal[:, 2] = in3_nominal[2]
            nominal[:, 3] = in3_nominal[3]
            mass_nom, coriolis_nom, gravity_nom, _ = dynamics_fn(q_state, dq_state, nominal)
            q_nom = (
                torch.bmm(mass_nom, ddq_state.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(coriolis_nom, dq_state.unsqueeze(-1)).squeeze(-1)
                + gravity_nom
            )
            generalized_load = q_full[:, 3:6] - q_nom[:, 3:6]
        elif tau_mode == "full":
            generalized_load = q_full[:, 3:6]
        else:
            raise ValueError(f"tau_mode dataset không hỗ trợ: {tau_mode}")
        w_t = actuation[:, 3:6, 1:4]
        recomputed = torch.linalg.solve(w_t, generalized_load.unsqueeze(-1)).squeeze(-1)
        target = torch.from_numpy(ds["train_tau_raw"][ep_id]).to(device=device, dtype=torch.float64)
        max_tau_error = max(
            max_tau_error,
            float((recomputed[:, :2] - target[:, :2]).abs().max().item()),
        )

        # Differentiable Yaw-Free <-> Inertial NED check
        swing_I = torch.stack([q_state[:, 6], q_state[:, 7], dq_state[:, 6], dq_state[:, 7]], dim=-1)
        a_psi, b_psi, da_psi, db_psi = inertial_to_yaw_free_swing_torch(
            swing_I, q_state[:, 5], dq_state[:, 5]
        )
        swing_psi_calc = torch.stack([a_psi, b_psi, da_psi, db_psi], dim=-1)
        a_I_rt, b_I_rt, da_I_rt, db_I_rt = yaw_free_to_inertial_swing_torch(
            swing_psi_calc, q_state[:, 5], dq_state[:, 5]
        )
        rt_err = max(
            float((a_I_rt - swing_I[:, 0]).abs().max().item()),
            float((b_I_rt - swing_I[:, 1]).abs().max().item()),
            float((da_I_rt - swing_I[:, 2]).abs().max().item()),
            float((db_I_rt - swing_I[:, 3]).abs().max().item()),
        )
        max_roundtrip_error = max(max_roundtrip_error, rt_err)

        y_sw = torch.from_numpy(ds["train"][1][ep_id][:, 2:6]).to(device=device, dtype=torch.float64)
        max_yaw_angle_error = max(
            max_yaw_angle_error,
            float((swing_psi_calc[:, :2] - y_sw[:, :2]).abs().max().item()),
        )
        sign_checks += 1

    print(
        f"[PHYSICS SANITY] dynamics={dynamics_source} | offset episodes={sign_checks} | "
        f"tau_err={max_tau_error:.3e} Nm | yaw_angle_err={max_yaw_angle_error:.3e} rad | "
        f"yaw_roundtrip={max_roundtrip_error:.3e} | max|B68|={max_b68_norm:.1e} | "
        f"M68_struct_err={max_m68_struct_error:.3e} | ddq68_direct_vs_solve={max_direct_vs_solve_error:.3e}"
    )
    if (
        max_tau_error > 5e-3
        or max_yaw_angle_error > 5e-3
        or max_b68_norm > 1e-12
        or max_m68_struct_error > 1e-12
        or max_direct_vs_solve_error > 1e-10
    ):
        raise ValueError(
            "Offline physics sanity check failed: kiểm tra dynamics_torch.py, dấu lx/ly và quy ước alpha/beta."
        )
    return {
        "dynamics_source": dynamics_source,
        "episodes_checked": sign_checks,
        "max_tau_reconstruction_error_nm": max_tau_error,
        "max_yaw_free_angle_error_rad": max_yaw_angle_error,
        "max_yaw_roundtrip_error": max_roundtrip_error,
        "max_b68_norm": max_b68_norm,
        "max_m68_struct_error": max_m68_struct_error,
        "max_direct_vs_solve_error_rads2": max_direct_vs_solve_error,
    }


def load_dataset_splits(npz_path: Path, json_path: Optional[Path]) -> Dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    meta: Dict[str, Any] = {}
    if json_path is not None and json_path.is_file():
        meta = json.loads(json_path.read_text(encoding="utf-8"))

    def extract_ep_ids(key_ep: str, key_ids: str, key_idx: str) -> List[int]:
        for k in (key_ep, key_ids):
            if k in data:
                return [int(i) for i in data[k]]
        if key_idx in data:
            arr = data[key_idx]
            if arr.ndim == 2 and arr.shape[1] >= 1:
                return sorted(int(i) for i in np.unique(arr[:, 0]))
        return []

    train_ids = extract_ep_ids("train_ep_ids", "train_ids", "train_indices")
    val_ids = extract_ep_ids("val_ep_ids", "val_ids", "val_indices")
    test_ids = extract_ep_ids("test_ep_ids", "test_ids", "test_indices")

    if not train_ids:
        all_ids = sorted(int(k.split("_")[1]) for k in data.files if k.startswith("X_"))
        n = len(all_ids)
        n_tr = int(0.7 * n)
        n_va = int(0.15 * n)
        train_ids = all_ids[:n_tr]
        val_ids = all_ids[n_tr : n_tr + n_va]
        test_ids = all_ids[n_tr + n_va :]

    # Single Source of Truth for physical_params and window_config from norm_stats.json
    physical_params = dict(DEFAULT_PHYSICAL_PARAMS)
    physical_params.update(meta.get("physical_params", {}))

    window_config = dict(DEFAULT_WINDOW_CONFIG)
    window_config.update(meta.get("window_config", {}))
    fast_len = int(data["fast_len"]) if "fast_len" in data else int(window_config["fast_len"])
    slow_len = int(data["slow_len"]) if "slow_len" in data else int(window_config["slow_len"])
    slow_stride = int(data["slow_stride"]) if "slow_stride" in data else int(window_config["slow_stride"])
    window_config["fast_len"] = fast_len
    window_config["slow_len"] = slow_len
    window_config["slow_stride"] = slow_stride

    x_mean = data["x_mean"].astype(np.float32)
    x_std = data["x_std"].astype(np.float32)
    y_mean = data["y_mean"].astype(np.float32) if "y_mean" in data else np.zeros(6, dtype=np.float32)
    y_std = data["y_std"].astype(np.float32)

    feature_names = list(meta.get("input_features", []))
    if "tau_z_norm" in feature_names:
        raise ValueError("Dataset cũ còn tau_z_norm trong input; hãy chạy lại preprocess_dataset_v2.py.")
    if feature_names and "rate_r" not in feature_names:
        raise ValueError("Dataset input_features phải giữ lại rate_r; hãy chạy lại preprocess_dataset_v2.py.")

    in_dim_guess = int(x_mean.shape[0])
    mp_idx = feature_names.index("mp_hat_ratio") if "mp_hat_ratio" in feature_names else (in_dim_guess - 2)
    l_idx = feature_names.index("L_declared_ratio") if "L_declared_ratio" in feature_names else (in_dim_guess - 1)

    meta_episodes = {
        int(item["episode_id"]): item
        for item in meta.get("episodes_meta", [])
        if "episode_id" in item
    }

    def gather(
        ids: List[int],
    ) -> Tuple[
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        List[int],
    ]:
        xs = [data[f"X_{i}"].astype(np.float32) for i in ids]
        ys = [data[f"Y_{i}"].astype(np.float32) for i in ids]
        tauts: List[np.ndarray] = []
        in3_values: List[np.ndarray] = []
        physics_states: List[np.ndarray] = []
        raw_taus: List[np.ndarray] = []
        traj_types: List[int] = []
        for ep_id, y in zip(ids, ys):
            taut_key = f"taut_mask_{ep_id}"
            in3_key = f"in3_{ep_id}"
            episode_meta = meta_episodes.get(ep_id, {})
            if taut_key in data:
                tauts.append(data[taut_key].astype(np.bool_))
            else:
                tauts.append(np.ones(len(y), dtype=np.bool_))
            if in3_key in data:
                in3_values.append(data[in3_key].astype(np.float32))
            elif "in3" in episode_meta:
                in3_values.append(np.asarray(episode_meta["in3"], dtype=np.float32))
            else:
                in3_values.append(np.zeros(10, dtype=np.float32))
                tauts[-1] = np.zeros(len(y), dtype=np.bool_)
            state_key = f"physics_state_{ep_id}"
            tau_key = f"tau_comp_raw_{ep_id}"
            physics_states.append(
                data[state_key].astype(np.float32)
                if state_key in data
                else np.zeros((len(y), 24), dtype=np.float32)
            )
            raw_taus.append(
                data[tau_key].astype(np.float32)
                if tau_key in data
                else np.zeros((len(y), 2), dtype=np.float32)
            )
            traj_types.append(int(episode_meta.get("trajectory_type", 0)))
        return xs, ys, tauts, in3_values, physics_states, raw_taus, traj_types

    tr_x, tr_y, tr_taut, tr_in3, tr_state, tr_tau_raw, tr_traj = gather(train_ids)
    va_x, va_y, va_taut, va_in3, va_state, va_tau_raw, va_traj = gather(val_ids)
    te_x, te_y, te_taut, te_in3, te_state, te_tau_raw, te_traj = gather(test_ids)

    if any(y.ndim != 2 or y.shape[1] != 6 for y in tr_y + va_y + te_y):
        raise ValueError(
            "Dataset schema không tương thích: cần Y=(N, 6) theo "
            "[tau_comp_x, tau_comp_y, alpha_psi, beta_psi, d_alpha_psi, d_beta_psi]."
        )
    if y_mean.shape != (6,) or y_std.shape != (6,):
        raise ValueError(f"norm_stats phải có đúng 6 target; nhận mean={y_mean.shape}, std={y_std.shape}.")

    if "active_target_mask" in data:
        active_targets = [int(v) for v in data["active_target_mask"]]
    elif "active_targets" in data:
        active_targets = [int(v) for v in data["active_targets"]]
    elif "active_target_mask" in meta.get("diagnostics", {}):
        active_targets = [int(v) for v in meta["diagnostics"]["active_target_mask"]]
    elif "active_targets" in meta:
        active_targets = [int(v) for v in meta["active_targets"]]
    else:
        max_abs = np.max([np.max(np.abs(y), axis=0) for y in tr_y], axis=0)
        active_targets = [1 if v > 1e-6 else 0 for v in max_abs]

    # Offset scale from train episodes in3[:, 2:4] (lx, ly)
    tr_offsets = np.stack([in3[2:4] for in3 in tr_in3], axis=0) if tr_in3 else np.zeros((1, 2), dtype=np.float32)
    offset_rms = float(np.sqrt(np.mean(tr_offsets.astype(np.float64) ** 2)))
    offset_scale = max(0.05, round(offset_rms, 4))

    l_ref = float(physical_params["L_ref"])
    x_clip = float(window_config.get("x_clip", 0.0))
    x_clip_mode = str(window_config.get("x_clip_mode", "hard"))
    soft_knee = float(window_config.get("soft_clip_knee_ratio", 0.7))

    def episode_L_values(xs: List[np.ndarray]) -> np.ndarray:
        vals = []
        for x in xs:
            l_unnorm = unnormalize_x(
                x[:, l_idx],
                x_mean[l_idx],
                x_std[l_idx],
                x_clip=x_clip,
                x_clip_mode=x_clip_mode,
                soft_clip_knee_ratio=soft_knee,
            )
            vals.append(float(np.median(l_unnorm * l_ref)))
        return np.array(vals, dtype=np.float32)

    l_audit = {
        "train": episode_L_values(tr_x),
        "val": episode_L_values(va_x),
        "test": episode_L_values(te_x),
    }

    physics_state_available = bool(
        all(s.ndim == 2 and s.shape[1] == 24 and np.any(s != 0.0) for s in tr_state)
    )

    return {
        "train": (tr_x, tr_y),
        "val": (va_x, va_y),
        "test": (te_x, te_y),
        "train_taut": tr_taut,
        "val_taut": va_taut,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "test_taut": te_taut,
        "train_in3": tr_in3,
        "val_in3": va_in3,
        "test_in3": te_in3,
        "train_physics_state": tr_state,
        "val_physics_state": va_state,
        "test_physics_state": te_state,
        "train_tau_raw": tr_tau_raw,
        "train_traj_type": tr_traj,
        "val_traj_type": va_traj,
        "test_traj_type": te_traj,
        "physics_metadata_available": bool(
            all(
                np.asarray(v).shape == (10,)
                and np.isfinite(v).all()
                and v[0] > 0.0
                and v[5] > 0.0
                and v[6] > 0.0
                for v in tr_in3
            )
        ),
        "physics_state_available": physics_state_available,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "offset_scale": float(offset_scale),
        "fast_len": fast_len,
        "slow_len": slow_len,
        "slow_stride": slow_stride,
        "active_targets": active_targets,
        "l_audit": l_audit,
        "physical_params": physical_params,
        "window_config": window_config,
        "feature_names": feature_names,
        "mp_idx": mp_idx,
        "l_idx": l_idx,
        "meta": meta,
    }


def print_dataset_audit(ds: Dict[str, Any]) -> None:
    print("=" * 78)
    print("[DATASET AUDIT] Kiểm tra tham số từ norm_stats.json, phân bố L & hook offset")
    win = ds["window_config"]
    phys = ds["physical_params"]
    print(
        f"  - Window Config  : fs={win['fs_hz']} Hz | fast_len={win['fast_len']} | "
        f"slow_len={win['slow_len']} (stride={win['slow_stride']}) | "
        f"clip={win['x_clip']} ({win['x_clip_mode']}, knee={win['soft_clip_knee_ratio']})"
    )
    print(
        f"  - Physical Params: mq={phys['mq']} kg | lz={phys['lz']} m | g={phys['g']} | "
        f"I=({phys['Ixx']}, {phys['Iyy']}, {phys['Izz']}) | L_ref={phys['L_ref']} | "
        f"offset_scale={ds['offset_scale']:.4f} m"
    )
    for split_name in ("train", "val", "test"):
        arr = ds["l_audit"][split_name]
        if len(arr) == 0:
            continue
        q10, q50, q90 = np.percentile(arr, [10, 50, 90])
        bins = [0.0, 0.8, 1.2, 1.8, 2.5, 10.0]
        hist, _ = np.histogram(arr, bins=bins)
        print(
            f"  - {split_name:5s} ({len(arr):3d} eps): L [m] min={arr.min():.2f} | "
            f"p10={q10:.2f} | med={q50:.2f} | p90={q90:.2f} | max={arr.max():.2f} | "
            f"bins(<0.8,0.8-1.2,1.2-1.8,1.8-2.5,>2.5)={hist.tolist()}"
        )
    all_L = np.concatenate([ds["l_audit"]["train"], ds["l_audit"]["val"], ds["l_audit"]["test"]])
    if all_L.max() < 1.5:
        print(
            "  [WARN] Không có episode dây dài (L >= 1.5 m)! Kiểm tra bộ lọc độ cao trong preprocess_dataset_v2.py."
        )
    print(f"  - Active targets : {ds['active_targets']} (2 torque + 4 payload targets)")
    print(f"  - y_std (phys)   : {[round(float(v), 5) for v in ds['y_std']]}")
    print("=" * 78)


# ==============================================================================
# 5. ĐÁNH GIÁ ĐƠN VỊ, OFFSET, COLD-START & PHÂN TẦNG TEST (L, OFFSET, MP, TRAJ)
# ==============================================================================
def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


@torch.no_grad()
def evaluate_store(
    model: DualRateCausalTCNv3,
    store: GPUResidentEpisodeStore,
    y_mean_t: torch.Tensor,
    y_std_t: torch.Tensor,
    offset_scale: float,
    active_tau: Sequence[int],
    sample_rate_hz: float,
    horizon_weights: Optional[np.ndarray] = None,
    batch_size: int = EVAL_BATCH_SIZE,
    eval_stride: int = 4,
    mode: str = "steady",
    indices_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    model.eval()
    idx_pool = indices_override if indices_override is not None else (
        store.steady_idx if mode == "steady" else store.cold_idx
    )
    if len(idx_pool) == 0:
        return {}
    eval_idx = idx_pool[::eval_stride]

    tau_true_list, tau_pred_list = [], []
    sw_true_list, sw_pred_list = [], []
    off_true_list, off_pred_list = [], []

    tau_mean = y_mean_t[:2].view(1, 1, 2)
    tau_std = y_std_t[:2].view(1, 1, 2)
    sw_mean = y_mean_t[2:6].view(1, 4)
    sw_std = y_std_t[2:6].view(1, 4)
    step_ms = 1000.0 / float(sample_rate_hz)

    for start in range(0, len(eval_idx), batch_size):
        g_idx = eval_idx[start : start + batch_size]
        xf, xs, y_tau_phys, y_sw_phys, y_off_phys = store.fetch_batch(g_idx)
        tau_norm, sw_norm, off_norm = model(xf, xs)

        tau_phys = tau_norm * tau_std + tau_mean
        sw_phys = sw_norm * sw_std + sw_mean
        off_phys = off_norm * float(offset_scale)

        tau_true_list.append(y_tau_phys.cpu().numpy())
        tau_pred_list.append(tau_phys.cpu().numpy())
        sw_true_list.append(y_sw_phys.cpu().numpy())
        sw_pred_list.append(sw_phys.cpu().numpy())
        off_true_list.append(y_off_phys.cpu().numpy())
        off_pred_list.append(off_phys.cpu().numpy())

    tau_true = np.concatenate(tau_true_list, axis=0)
    tau_pred = np.concatenate(tau_pred_list, axis=0)
    sw_true = np.concatenate(sw_true_list, axis=0)
    sw_pred = np.concatenate(sw_pred_list, axis=0)
    off_true = np.concatenate(off_true_list, axis=0)
    off_pred = np.concatenate(off_pred_list, axis=0)

    angle_rmse_rad = float(np.sqrt(np.mean((sw_true[:, :2] - sw_pred[:, :2]) ** 2)))
    rate_rmse_rads = float(np.sqrt(np.mean((sw_true[:, 2:4] - sw_pred[:, 2:4]) ** 2)))
    swing_metrics = {
        "alpha_rmse_rad": float(np.sqrt(np.mean((sw_true[:, 0] - sw_pred[:, 0]) ** 2))),
        "beta_rmse_rad": float(np.sqrt(np.mean((sw_true[:, 1] - sw_pred[:, 1]) ** 2))),
        "angle_rmse_rad": angle_rmse_rad,
        "angle_rmse_deg": float(np.degrees(angle_rmse_rad)),
        "angle_r2_alpha": compute_r2(sw_true[:, 0], sw_pred[:, 0]),
        "angle_r2_beta": compute_r2(sw_true[:, 1], sw_pred[:, 1]),
        "d_alpha_rmse_rads": float(np.sqrt(np.mean((sw_true[:, 2] - sw_pred[:, 2]) ** 2))),
        "d_beta_rmse_rads": float(np.sqrt(np.mean((sw_true[:, 3] - sw_pred[:, 3]) ** 2))),
        "rate_rmse_rads": rate_rmse_rads,
        "rate_r2_d_alpha": compute_r2(sw_true[:, 2], sw_pred[:, 2]),
        "rate_r2_d_beta": compute_r2(sw_true[:, 3], sw_pred[:, 3]),
        "zero_baseline_angle_rmse_rad": float(np.sqrt(np.mean(sw_true[:, :2] ** 2))),
        "zero_baseline_rate_rmse_rads": float(np.sqrt(np.mean(sw_true[:, 2:4] ** 2))),
    }

    offset_err_m = off_true - off_pred
    offset_metrics = {
        "lx_rmse_mm": float(np.sqrt(np.mean(offset_err_m[:, 0] ** 2)) * 1000.0),
        "ly_rmse_mm": float(np.sqrt(np.mean(offset_err_m[:, 1] ** 2)) * 1000.0),
        "offset_rmse_mm": float(np.sqrt(np.mean(offset_err_m ** 2)) * 1000.0),
        "offset_mae_mm": float(np.mean(np.abs(offset_err_m)) * 1000.0),
        "r2_lx": compute_r2(off_true[:, 0], off_pred[:, 0]),
        "r2_ly": compute_r2(off_true[:, 1], off_pred[:, 1]),
    }

    active_axes = [i for i in range(2) if active_tau[i] == 1]
    horizon_metrics: Dict[int, Dict[str, Any]] = {}
    h0_idx = model.horizons.index(0) if 0 in model.horizons else 0
    tau_h0_true = tau_true[:, h0_idx, :]

    for hi, h_step in enumerate(model.horizons):
        yt = tau_true[:, hi, active_axes]
        yp = tau_pred[:, hi, active_axes]
        rmse_nm = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae_nm = float(np.mean(np.abs(yt - yp)))
        abs_error = np.abs(yt - yp)
        zero_rmse_nm = float(np.sqrt(np.mean(yt ** 2)))
        persist_rmse_nm = float(np.sqrt(np.mean((yt - tau_h0_true[:, active_axes]) ** 2)))

        per_axis: Dict[str, float] = {}
        axis_names = ("x", "y")
        for ax in active_axes:
            per_axis[f"rmse_{axis_names[ax]}_nm"] = float(
                np.sqrt(np.mean((tau_true[:, hi, ax] - tau_pred[:, hi, ax]) ** 2))
            )
            per_axis[f"r2_{axis_names[ax]}"] = compute_r2(tau_true[:, hi, ax], tau_pred[:, hi, ax])

        horizon_metrics[h_step] = {
            "delay_ms": round(h_step * step_ms, 1),
            "rmse_active_nm": rmse_nm,
            "mae_active_nm": mae_nm,
            "median_abs_error_nm": float(np.median(abs_error)),
            "p90_abs_error_nm": float(np.percentile(abs_error, 90)),
            "rmse_mae_ratio": float(rmse_nm / max(mae_nm, 1e-12)),
            "zero_baseline_rmse_nm": zero_rmse_nm,
            "persistence_h0_rmse_nm": persist_rmse_nm,
            "reduction_vs_zero_pct": round(100.0 * (1.0 - rmse_nm / max(zero_rmse_nm, 1e-12)), 2),
            **per_axis,
        }

    rmses = np.array([horizon_metrics[h]["rmse_active_nm"] for h in model.horizons], dtype=np.float64)
    mean_tau_rmse_nm = float(np.mean(rmses))
    if horizon_weights is not None and len(horizon_weights) == len(rmses):
        hw = np.asarray(horizon_weights, dtype=np.float64)
        weighted_tau_rmse_nm = float(np.sum(rmses * hw) / np.sum(hw))
    else:
        weighted_tau_rmse_nm = mean_tau_rmse_nm

    return {
        "n_samples": int(len(eval_idx)),
        "mean_tau_rmse_nm": mean_tau_rmse_nm,
        "weighted_tau_rmse_nm": weighted_tau_rmse_nm,
        "horizons": horizon_metrics,
        "swing": swing_metrics,
        "offset": offset_metrics,
    }


def print_eval_report(title: str, res: Dict[str, Any], horizons: Sequence[int]) -> None:
    if not res:
        print(f"[{title}] Không có mẫu để đánh giá.")
        return
    sw = res["swing"]
    off = res["offset"]
    print(f"\n--- {title} (N={res['n_samples']:,}) ---")
    print(
        f"  Swing Angle : RMSE={sw['angle_rmse_rad']:.4f} rad ({sw['angle_rmse_deg']:.2f} deg) "
        f"[ZeroBase={sw['zero_baseline_angle_rmse_rad']:.4f} rad] | "
        f"R2(alpha)={sw['angle_r2_alpha']:.4f}, R2(beta)={sw['angle_r2_beta']:.4f}"
    )
    print(
        f"  Swing Rate  : RMSE={sw['rate_rmse_rads']:.4f} rad/s "
        f"[ZeroBase={sw['zero_baseline_rate_rmse_rads']:.4f} rad/s] | "
        f"R2(da)={sw['rate_r2_d_alpha']:.4f}, R2(db)={sw['rate_r2_d_beta']:.4f}"
    )
    print(
        f"  Hook Offset : RMSE={off['offset_rmse_mm']:.2f} mm (MAE={off['offset_mae_mm']:.2f} mm) | "
        f"R2(lx)={off['r2_lx']:.4f}, R2(ly)={off['r2_ly']:.4f}"
    )
    print("  Torque Multi-Horizon (active axes only):")
    print("    H  | ms   | RMSE | MAE | Med | P90 | R/M | ZeroBase | Lag0-Ref | vs Zero | R2_x | R2_y")
    for h in horizons:
        m = res["horizons"][h]
        r2x = m.get("r2_x", float("nan"))
        r2y = m.get("r2_y", float("nan"))
        print(
            f"    {h:2d} | {m['delay_ms']:4.1f} | {m['rmse_active_nm']:.5f} | {m['mae_active_nm']:.5f} | "
            f"{m['median_abs_error_nm']:.5f} | {m['p90_abs_error_nm']:.5f} | "
            f"{m['rmse_mae_ratio']:.2f} | {m['zero_baseline_rmse_nm']:.5f} | "
            f"{m['persistence_h0_rmse_nm']:.5f} | {m['reduction_vs_zero_pct']:6.2f}% | "
            f"{r2x:.4f} | {r2y:.4f}"
        )


@torch.no_grad()
def evaluate_test_strata(
    model: DualRateCausalTCNv3,
    store: GPUResidentEpisodeStore,
    y_mean_t: torch.Tensor,
    y_std_t: torch.Tensor,
    offset_scale: float,
    active_tau: Sequence[int],
    sample_rate_hz: float,
    horizon_weights: np.ndarray,
    eval_fn: Optional[Callable[[torch.Tensor, str], Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Báo cáo phân tầng tập test theo L, hook offset, khối lượng tải mp và trajectory_type 1..6."""
    results: Dict[str, Dict[str, Any]] = {"steady": {}, "cold": {}}
    length_groups = (
        ("L_0.5_1.0", 0.5, 1.0, False),
        ("L_1.0_1.5", 1.0, 1.5, False),
        ("L_1.5_2.0", 1.5, 2.0, True),
    )
    mp_groups = (
        ("mp_lt_0.4", 0.0, 0.4, False),
        ("mp_0.4_0.6", 0.4, 0.6, False),
        ("mp_ge_0.6", 0.6, 10.0, True),
    )
    for mode in ("steady", "cold"):
        pool = store.steady_idx if mode == "steady" else store.cold_idx
        if len(pool) == 0:
            continue
        physical = store.P[pool]
        mp_val = physical[:, 1]
        length = physical[:, 5]
        offset = torch.sqrt(physical[:, 2].square() + physical[:, 3].square())
        traj = store.traj_type[pool]

        masks: Dict[str, torch.Tensor] = {}
        for name, lower, upper, include_upper in length_groups:
            masks[name] = (length >= lower) & ((length <= upper) if include_upper else (length < upper))
        masks["offset_centered"] = offset <= 1e-4
        masks["offset_nonzero"] = offset > 1e-4
        masks["offset_gt_5cm"] = offset > 0.05
        for name, lower, upper, include_upper in mp_groups:
            masks[name] = (mp_val >= lower) & ((mp_val <= upper) if include_upper else (mp_val < upper))
        for t_id in range(1, 7):
            masks[f"traj_type_{t_id}"] = traj == t_id

        for group_name, mask in masks.items():
            idx = pool[mask]
            if len(idx):
                if eval_fn is not None:
                    results[mode][group_name] = eval_fn(idx, mode)
                    continue
                results[mode][group_name] = evaluate_store(
                    model,
                    store,
                    y_mean_t,
                    y_std_t,
                    offset_scale,
                    active_tau,
                    sample_rate_hz=sample_rate_hz,
                    horizon_weights=horizon_weights,
                    batch_size=EVAL_BATCH_SIZE,
                    eval_stride=TEST_EVAL_STRIDE,
                    mode=mode,
                    indices_override=idx,
                )
    return results


# ==============================================================================
# 6. LƯU / NẠP CHECKPOINT ĐẦY ĐỦ ĐỂ RESUME TRAINING
# ==============================================================================
def build_checkpoint_payload(
    model: DualRateCausalTCNv3,
    ema_model: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    total_epochs: int,
    best_val_score: float,
    best_val_rmse: float,
    best_epoch: int,
    bad_epochs: int,
    config_dict: Dict[str, Any],
    norm_dict: Dict[str, Any],
    val_metrics: Dict[str, Any],
    checkpoint_version: str = "3.0",
) -> Dict[str, Any]:
    return {
        "checkpoint_version": checkpoint_version,
        "epoch": int(epoch),
        "total_epochs": int(total_epochs),
        "best_val_score": float(best_val_score),
        "best_val_rmse": float(best_val_rmse),
        "best_epoch": int(best_epoch),
        "bad_epochs": int(bad_epochs),
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng_state": capture_rng_state(),
        "config": config_dict,
        "norm": norm_dict,
        "val_metrics": val_metrics,
    }


def save_checkpoint_atomic(payload: Dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


# ==============================================================================
# 7. KIỂM CHỨNG STREAMING O(1) & XUẤT ONNX
# ==============================================================================
@torch.no_grad()
def export_and_verify_streaming_onnx(
    model: DualRateCausalTCNv3,
    sample_episode_x: np.ndarray,
    fast_len: int,
    slow_len: int,
    slow_stride: int,
    out_dir: Path,
    tag: str = "v3",
) -> Dict[str, Any]:
    wrapper = IncrementalStreamingONNXWrapper(model, fast_len, slow_len, slow_stride).eval()
    stream = StreamingDualRateTCN(model, fast_len, slow_len, slow_stride)
    stream.reset(device=torch.device("cpu"), dtype=torch.float32)

    slow_phase, fast_bufs, slow_bufs = wrapper.initial_states(
        batch_size=1, device=torch.device("cpu"), dtype=torch.float32
    )
    init_phase, init_fast_bufs, init_slow_bufs = wrapper.initial_states(
        batch_size=1, device=torch.device("cpu"), dtype=torch.float32
    )

    n_steps = min(len(sample_episode_x), max(fast_len, (slow_len - 1) * slow_stride) + 120)
    if n_steps == 0:
        raise ValueError("Không có mẫu episode để kiểm định streaming ONNX.")
    n_head = len(getattr(model, "HEAD_OUTPUT_NAMES", ("a", "b", "c")))  # V3: 3 heads, or 4 with the uncertainty head

    max_torch_diff = 0.0
    cur_phase = slow_phase
    cur_bufs: List[torch.Tensor] = [*fast_bufs, *slow_bufs]
    for t in range(n_steps):
        x_t = torch.from_numpy(sample_episode_x[t]).float().view(1, -1)
        expected = stream.step(x_t[0])
        outputs = wrapper(x_t, cur_phase, *cur_bufs)
        cur_phase = outputs[n_head]
        cur_bufs = list(outputs[n_head + 1:])
        max_torch_diff = max(max_torch_diff, *[float((a[0] - e).abs().max()) for a, e in zip(outputs[:n_head], expected)])
    if max_torch_diff >= 1e-5:
        raise AssertionError(f"PyTorch O(1) incremental streaming equivalence failed: {max_torch_diff:.3e}")

    in_names, out_names = wrapper.get_buffer_io_names()
    dyn_axes = {name: {0: "batch"} for name in in_names + out_names if "slow_phase" not in name}
    dummy_x = torch.from_numpy(sample_episode_x[0]).float().view(1, -1)
    dummy_args = (dummy_x, init_phase, *init_fast_bufs, *init_slow_bufs)

    onnx_path = out_dir / f"dual_rate_tcn_{tag}_streaming.onnx"
    init_npz_path = out_dir / f"dual_rate_tcn_{tag}_streaming_init.npz"
    init_payload: Dict[str, np.ndarray] = {"slow_phase": init_phase.cpu().numpy()}
    for i, b in enumerate(init_fast_bufs):
        init_payload[f"fast_buf_{i}"] = b.cpu().numpy()
    for i, b in enumerate(init_slow_bufs):
        init_payload[f"slow_buf_{i}"] = b.cpu().numpy()
    np.savez(init_npz_path, **init_payload)

    torch.onnx.export(
        wrapper,
        dummy_args,
        str(onnx_path),
        input_names=in_names,
        output_names=out_names,
        opset_version=17,
        dynamic_axes=dyn_axes,
    )

    max_onnx_diff: Optional[float] = None
    ort_ms_per_tick: Optional[float] = None
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        print("[WARN] ONNX Runtime chưa cài; đã xuất O(1) streaming graph nhưng chưa chạy ORT equivalence gate.")
    else:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        t_phase = init_phase.clone()
        t_bufs: List[torch.Tensor] = [b.clone() for b in init_fast_bufs + init_slow_bufs]
        ort_feed_bufs = [b.numpy().copy() for b in t_bufs]
        ort_phase = init_phase.numpy().copy()

        max_onnx_diff = 0.0
        for t in range(n_steps):
            x_t = torch.from_numpy(sample_episode_x[t]).float().view(1, -1)
            torch_outputs = wrapper(x_t, t_phase, *t_bufs)
            t_phase = torch_outputs[n_head]
            t_bufs = list(torch_outputs[n_head + 1:])

            feed = {"x_t": x_t.numpy(), "slow_phase": ort_phase}
            for idx, name in enumerate(in_names[2:]):
                feed[name] = ort_feed_bufs[idx]
            ort_outputs = session.run(None, feed)
            for expected, actual in zip(torch_outputs, ort_outputs):
                max_onnx_diff = max(
                    max_onnx_diff,
                    float(np.max(np.abs(expected.detach().cpu().numpy() - actual))),
                )
            ort_phase = ort_outputs[n_head]
            ort_feed_bufs = list(ort_outputs[n_head + 1:])

        if max_onnx_diff >= 1e-5:
            raise AssertionError(f"ONNX Runtime O(1) streaming equivalence failed: {max_onnx_diff:.3e}")

        # Benchmark ORT 1-thread latency
        feed = {"x_t": dummy_x.numpy(), "slow_phase": init_phase.numpy().copy()}
        for idx, name in enumerate(in_names[2:]):
            feed[name] = init_payload[name].copy()
        t_ort = time.perf_counter()
        for i in range(CPU_BENCHMARK_STEPS):
            feed["x_t"] = sample_episode_x[i % n_steps].astype(np.float32).reshape(1, -1)
            ort_out = session.run(None, feed)
            feed["slow_phase"] = ort_out[n_head]
            for idx, name in enumerate(in_names[2:]):
                feed[name] = ort_out[n_head + 1 + idx]
        ort_ms_per_tick = (time.perf_counter() - t_ort) * 1000.0 / CPU_BENCHMARK_STEPS

    print(
        f"[ONNX O(1) STREAMING] Exported {onnx_path} (init: {init_npz_path.name}) | "
        f"torch max|diff|={max_torch_diff:.3e} | "
        f"ORT max|diff|={f'{max_onnx_diff:.3e}' if max_onnx_diff is not None else 'not-run'} | "
        f"ORT 1-thread={f'{ort_ms_per_tick:.3f} ms/tick' if ort_ms_per_tick is not None else 'n/a'}"
    )
    return {
        "path": str(onnx_path),
        "init_states_path": str(init_npz_path),
        "num_state_buffers": int(len(in_names) - 2),
        "torch_max_diff": max_torch_diff,
        "onnxruntime_max_diff": max_onnx_diff,
        "ort_1thread_stream_ms": ort_ms_per_tick,
    }


@torch.no_grad()
def verify_streaming_and_benchmark(
    model: DualRateCausalTCNv3,
    sample_episode_x: np.ndarray,
    fast_len: int,
    slow_len: int,
    slow_stride: int,
    sample_rate_hz: float,
    out_dir: Path,
    tag: str = "v3",
) -> Dict[str, Any]:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    stream = StreamingDualRateTCN(
        model_cpu, fast_len=fast_len, slow_len=slow_len, slow_stride=slow_stride
    )
    stream.reset(device=torch.device("cpu"), dtype=torch.float32)

    T = min(len(sample_episode_x), max(fast_len, (slow_len - 1) * slow_stride) + 120)
    ep_t = torch.from_numpy(sample_episode_x[:T]).float()
    min_t = max(fast_len - 1, (slow_len - 1) * slow_stride)

    max_diff_cold = 0.0
    max_diff_steady = 0.0

    for t in range(T):
        outs_s = stream.step(ep_t[t])
        if t < 15 or t in (min_t - 1, min_t, min_t + 5, T - 1):
            f_idx = torch.arange(t - fast_len + 1, t + 1)
            xf = torch.zeros(fast_len, model_cpu.in_dim)
            vf = f_idx >= 0
            xf[vf] = ep_t[f_idx[vf]]

            s_idx = torch.arange(t - (slow_len - 1) * slow_stride, t + 1, slow_stride)
            xs = torch.zeros(slow_len, model_cpu.in_dim)
            vs = s_idx >= 0
            xs[vs] = ep_t[s_idx[vs]]

            outs_b = model_cpu(xf.T.unsqueeze(0), xs.T.unsqueeze(0))
            diff = max((s_ - b_[0]).abs().max().item() for s_, b_ in zip(outs_s, outs_b))
            if t < min_t:
                max_diff_cold = max(max_diff_cold, diff)
            else:
                max_diff_steady = max(max_diff_steady, diff)

    if max(max_diff_cold, max_diff_steady) >= 1e-5:
        raise AssertionError(
            "PyTorch batched/streaming equivalence failed: "
            f"cold={max_diff_cold:.3e}, steady={max_diff_steady:.3e}"
        )

    macs_batch, macs_stream = count_analytical_macs(model_cpu, fast_len, slow_len)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    stream.reset(device=torch.device("cpu"), dtype=torch.float32)
    t0 = time.perf_counter()
    n_bench = CPU_BENCHMARK_STEPS
    for i in range(n_bench):
        stream.step(ep_t[i % T])
    host_ms_per_tick = (time.perf_counter() - t0) * 1000.0 / n_bench
    torch.set_num_threads(prev_threads)

    print("\n" + "=" * 78)
    print("[STREAMING & COMPUTE VERIFICATION]")
    print(f"  - Equivalence max|diff| (cold-start t < {min_t}) : {max_diff_cold:.2e}")
    print(f"  - Equivalence max|diff| (steady-state t >= {min_t}): {max_diff_steady:.2e}")
    print(
        f"  - Batched   : {macs_batch/1e6:.3f} M MACs ({2*macs_batch/1e6:.3f} MFLOPs/tick) -> "
        f"@{sample_rate_hz:g}Hz: {2*macs_batch*sample_rate_hz/1e9:.3f} GFLOP/s"
    )
    print(
        f"  - Streaming : {macs_stream/1e6:.3f} M MACs ({2*macs_stream/1e6:.3f} MFLOPs/tick) -> "
        f"@{sample_rate_hz:g}Hz: {2*macs_stream*sample_rate_hz/1e9:.3f} GFLOP/s "
        f"({macs_batch/macs_stream:.1f}x lighter)"
    )
    print(
        f"  - Host PyTorch 1-thread streaming latency: {host_ms_per_tick:.3f} ms/tick "
        f"(LƯU Ý: cần đo thực tế bằng C++/ONNX Runtime trên Raspberry Pi 4)"
    )
    print("=" * 78)

    onnx_path = out_dir / f"dual_rate_tcn_{tag}_batched.onnx"
    try:
        dummy_f = torch.zeros(1, model_cpu.in_dim, fast_len)
        dummy_s = torch.zeros(1, model_cpu.in_dim, slow_len)
        torch.onnx.export(
            model_cpu,
            (dummy_f, dummy_s),
            str(onnx_path),
            input_names=["x_fast", "x_slow"],
            output_names=list(getattr(model_cpu, "HEAD_OUTPUT_NAMES", ("tau_pred_norm", "payload_pred_norm", "offset_pred_norm"))),
            opset_version=17,
            dynamic_axes={"x_fast": {0: "batch"}, "x_slow": {0: "batch"}},
        )
        print(f"[ONNX] Đã xuất: {onnx_path}")
    except Exception as exc:
        print(f"[WARN] Không thể xuất batched ONNX ({exc}). Checkpoint PyTorch vẫn hợp lệ đầy đủ.")

    streaming_onnx_info = export_and_verify_streaming_onnx(
        model_cpu, sample_episode_x, fast_len, slow_len, slow_stride, out_dir, tag
    )
    return {
        "max_diff_cold": max_diff_cold,
        "max_diff_steady": max_diff_steady,
        "macs_batch": macs_batch,
        "macs_stream": macs_stream,
        "host_1thread_stream_ms": host_ms_per_tick,
        "streaming_onnx": streaming_onnx_info,
    }


# ==============================================================================
# 9. V4 CONFIGURATION (new in v4; everything above this line is the v3 code base)
# ==============================================================================
V4_OUTPUT_DIR = OUTPUT_DIR        # set in the USER CONFIGURATION block at the top of the file
V4_EPOCHS = RUN_EPOCHS            # set in the USER CONFIGURATION block; the cosine schedule must be able to finish (run 1 stopped at epoch 62/120 with lr still 5e-4)
V4_LEARNING_RATE = 1.0e-3
V4_PATIENCE = 40
V4_PHYSICS_RAMP_EPOCHS = 3

V4_W_STATE = 1.0                  # supervised loss on [alpha, beta, d_alpha, d_beta] (primary target)
V4_W_TAU = 0.5                    # multi-horizon attitude compensation torque (tau_comp_x, tau_comp_y)
V4_W_DAMP = 0.2                   # multi-horizon swing-damping acceleration reference (a_damp_x, a_damp_y)
V4_W_SLOPE = 0.15                 # torque slope consistency across horizons
V4_W_OFFSET = 0.0                 # optional supervision of the hook-offset latent (lx, ly); 0 = latent trained only through tau
V4_W_PHYS_ACC = 0.3               # swing-row Euler-Lagrange residual evaluated at the predicted swing state
V4_W_PHYS_TAU = 0.1               # tau decoded from the predicted state through W^-1 (Q_full - Q_nom)
V4_W_PHYS_DAMP = 0.1              # swing-damping reference evaluated at the predicted state through dynamics_torch
V4_W_KINEMATIC = 0.1              # d(angle)/dt consistency between two predictions KIN_LAG steps apart
V4_KINEMATIC_LAG_STEPS = 4        # 4 steps = 32 ms at 125 Hz
V4_KINEMATIC_BATCH_FRACTION = 0.25
V4_ACCEL_LOSS_SCALE = 5.0         # rad/s^2, normalisation of the swing-acceleration residual
V4_W_TAU_SCORE = 0.5              # checkpoint score: weight of tau RMSE
V4_W_DAMP_SCORE = 0.25            # checkpoint score: weight of a_damp RMSE
V4_COLD_SCORE_WEIGHT = 0.25
V4_SWING_OVERSAMPLE = 0.25        # fraction of each epoch drawn from rows with swing > V4_LARGE_SWING_DEG (rows are ~9% of data)
V4_LARGE_SWING_DEG = 20.0
V4_W_STATE_LARGE = 1.0            # state-loss weight = min(1 + k * amp / 45deg, cap) per sample (amp = max(|alpha|,|beta|))
V4_W_STATE_LARGE_CAP = 3.0
V4_ROBUST_SCORE_MIX = 0.5         # checkpoint score angle/rate term = (1-mix)*RMSE + mix*RMSE winsorised at P99

# ---- V3 configuration (new) ----------------------------------------------------------------
V3_W_UNC = 0.1                    # weight of the Gaussian NLL of the uncertainty head (0 disables the head)
V3_UNC_LOGVAR_MIN = -9.0          # clamp of the predicted log-variance (normalised units)
V3_UNC_LOGVAR_MAX = 3.0
V3_UNC_ERR_CLIP = 5.0             # |normalised error| clip inside the NLL (large-swing outliers must not inflate sigma everywhere)
V3_UNC_HIDDEN = 32
V3_UNC_INIT_LOGVAR = -2.0         # initial log-variance bias
V3_UNC_NAMES = ("alpha_psi", "beta_psi", "tau_comp_x", "tau_comp_y")
V3_MASK_FEATURES_DEFAULT = MASK_FEATURES   # set in the USER CONFIGURATION block at the top of the file (the earlier default was ("sp_roll", "sp_pitch"))
V3_SPEED_BIN_EDGES_MS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
V3_SPEED_BIN_MIN_ROWS = 200
V3_CAL_STRIDE = 4                 # row stride of the calibration / speed-binned passes
V3_OOD_PERCENTILES = (99.0, 99.9)  # soft / hard thresholds on the OOD score s = max_i |x_norm_i| / q_i (validation split)
V3_OOD_MIN_HARD_OVER_SOFT = 1.1  # the gain ramp must have a finite width: hard >= soft * this
V3_OOD_TRAIN_PERCENTILE = 99.9    # q_i = this percentile of |x_norm_i| over TRAIN steady rows (per-channel range of the training data)
V3_OOD_SCALE_FLOOR = 1.0          # q_i is floored at this value (channels that never leave +-1 sigma must not blow up the score)
V3_OOD_SCALE_MAX_ROWS = 200_000   # rows used for the train percentile
V3_GATE_SIGMA_PERCENTILES = (90.0, 99.9)  # sigma_tau gate: full gain below the first, zero above the second (validation)
V3_PHYS_STATE_DQ_COLS = (8, 10)   # physics_state columns holding d(x), d(y) (NED world velocity)

# Swing-damping reference (see swing_damping_accel_ned): desired swing dynamics
#   ddq_s* = -wn^2 q_s - 2 zeta wn dq_s,   wn = kappa * sqrt(g / L)
# kappa = 1 keeps the natural pendulum frequency and only adds critical damping.
DAMP_KAPPA = 1.0
DAMP_ZETA = 1.0
DAMP_ACCEL_MAX_MS2 = 2.5          # soft saturation (tanh) = horizontal acceleration authority of the UAV
DAMP_DET_MIN = 1e-5               # |det(M_{swing,xy})| below this -> sample is excluded from the loss

DEPLOYMENT_DAMP_ACCEL_MAX_MS2 = 2.0
DEPLOYMENT_DAMP_SLEW_MS3 = 20.0

COMP_NAMES = ("tau_comp_x", "tau_comp_y", "a_damp_psi_x", "a_damp_psi_y")
SWING_NAMES = ("alpha_psi", "beta_psi", "d_alpha_psi", "d_beta_psi")
ROD_PRIOR_ID = "alpha=-asin(ey);beta=asin(ex)"
CTX_FEATURE_NAMES = (
    "mp_hat_ratio", "L_declared_ratio", "T_psi_x_norm", "T_psi_y_norm", "T_psi_z_norm", "att_roll", "att_pitch",
)


# ==============================================================================
# 10. V4 PHYSICS UTILITIES (all differentiable, built on dynamics_torch.quad_payload_dynamics)
# ==============================================================================
def _atanh(u: torch.Tensor) -> torch.Tensor:
    """atanh via log1p (aten::atanh is not exportable to ONNX opset 17); |u| must be < 1."""
    return 0.5 * (torch.log1p(u) - torch.log1p(-u))


def unnormalize_x_torch(
    z: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    x_clip: float,
    x_clip_mode: str,
    soft_clip_knee_ratio: float,
) -> torch.Tensor:
    """Torch twin of unnormalize_x(): inverts soft_tanh / tanh clipping, then z * std + mean."""
    if x_clip > 0.0:
        if x_clip_mode == "soft_tanh":
            knee = x_clip * soft_clip_knee_ratio
            margin = max(x_clip - knee, 1e-8)
            abs_z = z.abs()
            u = ((abs_z - knee) / margin).clamp(0.0, 1.0 - 1e-6)
            z_soft = torch.sign(z) * (knee + margin * _atanh(u))
            z = torch.where(abs_z > knee, z_soft, z)
        elif x_clip_mode == "tanh":
            z = x_clip * _atanh((z / x_clip).clamp(-(1.0 - 1e-6), 1.0 - 1e-6))
        elif x_clip_mode != "hard":
            raise ValueError(f"Unsupported x_clip_mode: {x_clip_mode}")
    return z * std + mean


def sanitize_in3_for_dynamics(in3: torch.Tensor, limits: Dict[str, float]) -> torch.Tensor:
    """Clamp per-sample physical parameters [mq, mp, lx, ly, lz, l, g, Ixx, Iyy, Izz] into safe ranges."""
    min_l = float(limits.get("min_rope_length", 0.2))
    max_l = float(limits.get("max_rope_length", 3.0))
    out = torch.nan_to_num(in3, nan=0.0, posinf=0.0, neginf=0.0).clone()
    out[:, 0] = out[:, 0].clamp(0.1, 100.0)
    out[:, 1] = out[:, 1].clamp(PHYSICS_DEFAULTS["min_mp_kg"], 10.0)
    out[:, 2:5] = out[:, 2:5].clamp(-1.0, 1.0)
    out[:, 5] = out[:, 5].clamp(min_l, max_l)
    out[:, 6] = out[:, 6].clamp(1.0, 20.0)
    out[:, 7:10] = out[:, 7:10].clamp(1e-5, 10.0)
    return out


def in3_is_physical(in3: torch.Tensor, limits: Dict[str, float]) -> torch.Tensor:
    min_l = float(limits.get("min_rope_length", 0.2))
    max_l = float(limits.get("max_rope_length", 3.0))
    return (
        torch.isfinite(in3).all(dim=1)
        & (in3[:, 0] > 0.0)
        & (in3[:, 1] > PHYSICS_DEFAULTS["min_mp_kg"])
        & (in3[:, 5] >= min_l * 0.5)
        & (in3[:, 5] <= max_l * 1.5)
        & (in3[:, 6] > 0.0)
    )


def rotate_ned_xy_to_yaw_free(a_ned: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """a_psi = R_z(-psi) a_ned for horizontal vectors (same convention as yaw_free_to_inertial_swing_torch)."""
    c, s = torch.cos(psi), torch.sin(psi)
    return torch.stack([c * a_ned[..., 0] + s * a_ned[..., 1], -s * a_ned[..., 0] + c * a_ned[..., 1]], dim=-1)


def swing_damping_desired_accel(
    q_swing: torch.Tensor,
    dq_swing: torch.Tensor,
    gravity: torch.Tensor,
    rope_len: torch.Tensor,
    kappa: float,
    zeta: float,
) -> torch.Tensor:
    """Desired swing acceleration ddq_s* = -wn^2 q_s - 2 zeta wn dq_s with wn = kappa sqrt(g/L)."""
    wn = kappa * torch.sqrt(gravity / rope_len)
    return -(wn * wn).unsqueeze(-1) * q_swing - (2.0 * zeta * wn).unsqueeze(-1) * dq_swing


def swing_damping_accel_ned(
    mass: torch.Tensor,
    coriolis: torch.Tensor,
    gravity_vec: torch.Tensor,
    q_swing: torch.Tensor,
    dq_swing: torch.Tensor,
    dq_state: torch.Tensor,
    gravity: torch.Tensor,
    rope_len: torch.Tensor,
    kappa: float,
    zeta: float,
    a_max: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Swing-dynamics inversion (feedback linearisation of the payload rows 6:8 of dynamics_torch).

    Euler-Lagrange swing rows:  M_ss ddq_s + M_sx a_xy + (M_s,rest ddq_rest) + C_s dq + G_s = 0.
    Impose ddq_s = ddq_s* (critically damped) and solve the 2x2 system for the horizontal UAV
    acceleration a_xy (NED, vertical/attitude accelerations taken as zero):

        a_xy = -M_sx^{-1} ( M_ss ddq_s* + C_s dq + G_s ),   M_sx = M[6:8, 0:2]

    For a point-mass rod pendulum det(M_sx) = mp^2 l^2 cos^2(alpha) cos(beta).
    Returns (a_ned (...,2) soft-saturated to +-a_max, ok-mask (...,)). The 2x2 inverse is closed form
    so that gradients stay finite when a sample is ill-conditioned (those samples are masked out).
    """
    c_dq_s = torch.bmm(coriolis[:, 6:8, :], dq_state.unsqueeze(-1)).squeeze(-1)
    s_des = swing_damping_desired_accel(q_swing, dq_swing, gravity, rope_len, kappa, zeta)
    m_ss = torch.stack([mass[:, 6, 6], mass[:, 7, 7]], dim=-1)
    rhs = -(m_ss * s_des + c_dq_s + gravity_vec[:, 6:8])
    a, b, c, d = mass[:, 6, 0], mass[:, 6, 1], mass[:, 7, 0], mass[:, 7, 1]
    det = a * d - b * c
    eps = det.new_tensor(DAMP_DET_MIN)
    ok = det.abs() > eps
    det_safe = torch.where(ok, det, torch.where(det < 0.0, -eps, eps))
    a_ned = torch.stack(
        [(d * rhs[:, 0] - b * rhs[:, 1]) / det_safe, (-c * rhs[:, 0] + a * rhs[:, 1]) / det_safe], dim=-1
    )
    if a_max is not None:
        a_ned = a_max * torch.tanh(a_ned / a_max)
    return a_ned, ok & torch.isfinite(a_ned).all(dim=-1)


def combined_cog_offset_body(
    swing_psi: torch.Tensor,
    in3: torch.Tensor,
    roll: torch.Tensor,
    pitch: torch.Tensor,
) -> torch.Tensor:
    """
    Horizontal shift (m, body x/y) of the combined UAV+payload centre of gravity from the UAV CoG:
        d_cog = mp / (mq + mp) * (r_hook + l e_B),  e_B = rod direction in body frame.
    Diagnostic only (not a training target): it quantifies how far the CoG moves at large swing.
    swing_psi: (...,4) yaw-free [alpha, beta, ., .]; yaw-free and body frames differ only by roll/pitch.
    """
    al, be = swing_psi[..., 0], swing_psi[..., 1]
    e_psi = torch.stack([torch.cos(al) * torch.sin(be), -torch.sin(al), torch.cos(al) * torch.cos(be)], dim=-1)
    cp, sp, cr, sr = torch.cos(pitch), torch.sin(pitch), torch.cos(roll), torch.sin(roll)
    x1 = cp * e_psi[..., 0] - sp * e_psi[..., 2]
    z1 = sp * e_psi[..., 0] + cp * e_psi[..., 2]
    e_b = torch.stack([x1, cr * e_psi[..., 1] + sr * z1, -sr * e_psi[..., 1] + cr * z1], dim=-1)
    mq, mp, l = in3[..., 0], in3[..., 1], in3[..., 5]
    r_hook = torch.stack([in3[..., 2], in3[..., 3], in3[..., 4]], dim=-1)
    shift = (mp / (mq + mp).clamp_min(1e-6)).unsqueeze(-1) * (r_hook + l.unsqueeze(-1) * e_b)
    return shift[..., :2]


def physics_consistency_v4(
    swing_pred_norm: torch.Tensor,
    physics_state: torch.Tensor,
    in3_phys: torch.Tensor,
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    dyn_fn,
    nominal_in3: torch.Tensor,
    tau_mode: str,
    limits: Dict[str, float],
    damp_cfg: Dict[str, float],
) -> Dict[str, torch.Tensor]:
    """
    One dynamics_torch evaluation at the PREDICTED swing state (yaw-free -> inertial NED through psi, dpsi of
    the ground-truth UAV state) that yields three physical read-outs, all differentiable w.r.t. the prediction:

      acc_pred   (B,2) rad/s^2  swing acceleration implied by the swing rows of the Euler-Lagrange equation
                                (measured UAV accelerations as input) -> compare with acc_target
      tau_dec    (B,2) N.m      attitude torque decoded as W^-1 (Q_full - Q_nom)[3:6]  (the dataset label recipe)
      damp_psi   (B,2) m/s^2    swing-damping horizontal acceleration reference, yaw-free frame

    Per-sample validity masks are returned instead of reduced losses so train and eval share the code path.
    """
    with torch.autocast(device_type=swing_pred_norm.device.type, enabled=False):
        ym, ys = y_mean.float(), y_std.float()
        al_lim, rt_lim = PHYSICS_DEFAULTS["max_angle_rad"], PHYSICS_DEFAULTS["max_rate_rads"]
        acc_lim = PHYSICS_DEFAULTS["max_accel_rads2"]

        sw = swing_pred_norm.float() * ys[2:6] + ym[2:6]
        finite_sw = torch.isfinite(sw).all(dim=1)
        sw = torch.nan_to_num(sw, nan=0.0, posinf=0.0, neginf=0.0)
        sw = torch.stack(
            [sw[:, 0].clamp(-al_lim, al_lim), sw[:, 1].clamp(-al_lim, al_lim),
             sw[:, 2].clamp(-rt_lim, rt_lim), sw[:, 3].clamp(-rt_lim, rt_lim)], dim=-1,
        )
        st = physics_state.float()
        finite_st = torch.isfinite(st).all(dim=1)
        st = torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
        q_gt, dq_gt = st[:, 0:8], st[:, 8:16]
        ddq_u = st[:, 16:22]
        ddq_sw_gt = st[:, 22:24]
        ddq = torch.cat([ddq_u, ddq_sw_gt], dim=-1)

        a_i, b_i, da_i, db_i = yaw_free_to_inertial_swing_torch(sw, q_gt[:, 5], dq_gt[:, 5])
        a_i = a_i.clamp(-al_lim, al_lim)
        q_state = torch.cat([q_gt[:, 0:6], a_i.unsqueeze(-1), b_i.unsqueeze(-1)], dim=-1)
        dq_state = torch.cat([dq_gt[:, 0:6], da_i.unsqueeze(-1), db_i.unsqueeze(-1)], dim=-1)

        in3_raw = in3_phys.float()
        base_ok = in3_is_physical(in3_raw, limits) & (torch.cos(a_i).abs() > 1e-3) & finite_sw & finite_st
        in3 = sanitize_in3_for_dynamics(in3_raw, limits)

        mass, cor, grav, act = dyn_fn(q_state, dq_state, in3)
        c_dq = torch.bmm(cor, dq_state.unsqueeze(-1)).squeeze(-1)

        # (1) swing rows -> implied swing acceleration
        r68 = torch.bmm(mass[:, 6:8, :6], ddq_u.unsqueeze(-1)).squeeze(-1) + c_dq[:, 6:8] + grav[:, 6:8]
        m_ss = torch.stack([mass[:, 6, 6], mass[:, 7, 7]], dim=-1).clamp_min(1e-6)
        acc_raw = -r68 / m_ss
        acc_ok = torch.isfinite(acc_raw).all(dim=1)
        acc_pred = torch.nan_to_num(acc_raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(-acc_lim, acc_lim)
        acc_target = ddq_sw_gt.clamp(-acc_lim, acc_lim)

        # (2) attitude torque decoded from the predicted state (label recipe of preprocess_dataset_v2)
        q_full = torch.bmm(mass, ddq.unsqueeze(-1)).squeeze(-1) + c_dq + grav
        if tau_mode == "residual":
            nom = in3.clone()
            nom[:, 1] = nominal_in3[1].float()
            nom[:, 2] = nominal_in3[2].float()
            nom[:, 3] = nominal_in3[3].float()
            m_n, c_n, g_n, _ = dyn_fn(q_state, dq_state, nom)
            q_nom = (
                torch.bmm(m_n, ddq.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(c_n, dq_state.unsqueeze(-1)).squeeze(-1) + g_n
            )
            load = q_full[:, 3:6] - q_nom[:, 3:6]
        else:
            load = q_full[:, 3:6]
        sol, info = torch.linalg.solve_ex(act[:, 3:6, 1:4], load.unsqueeze(-1))
        tau_raw = sol.squeeze(-1)[:, :2]
        tau_ok = (info == 0) & torch.isfinite(tau_raw).all(dim=1)
        tau_dec = torch.nan_to_num(tau_raw, nan=0.0, posinf=0.0, neginf=0.0)

        # (3) swing-damping horizontal acceleration reference at the predicted state
        a_ned, damp_ok = swing_damping_accel_ned(
            mass, cor, grav, q_state[:, 6:8], dq_state[:, 6:8], dq_state, in3[:, 6], in3[:, 5],
            float(damp_cfg["kappa"]), float(damp_cfg["zeta"]), float(damp_cfg["a_max"]),
        )
        damp_psi = rotate_ned_xy_to_yaw_free(torch.nan_to_num(a_ned, nan=0.0), q_gt[:, 5])

        return {
            "acc_pred": acc_pred, "acc_target": acc_target, "acc_valid": base_ok & acc_ok,
            "tau_dec": tau_dec, "tau_valid": base_ok & tau_ok,
            "damp_psi": damp_psi, "damp_valid": base_ok & damp_ok,
        }


def masked_mean_loss(per_elem: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """per_elem (B,k) -> mean over k, then masked mean over the batch; zero (with grad path) if nothing valid."""
    per = per_elem.mean(dim=1) if per_elem.dim() > 1 else per_elem
    v = valid.float()
    return (per * v).sum() / v.sum().clamp_min(1.0)


@torch.no_grad()
def compute_damping_labels(
    store: "GPUResidentEpisodeStoreV4",
    dyn_fn,
    limits: Dict[str, float],
    damp_cfg: Dict[str, float],
    chunk: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row swing-damping acceleration label (yaw-free frame, m/s^2) from the ground-truth state, float64."""
    n = store.X.shape[0]
    labels = torch.zeros((n, 2), dtype=torch.float32, device=store.device)
    valid = torch.zeros(n, dtype=torch.bool, device=store.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pv = store.physics_valid[s:e]
        if not bool(pv.any()):
            continue
        st = torch.nan_to_num(store.S[s:e].double(), nan=0.0, posinf=0.0, neginf=0.0)
        in3_raw = store.P[s:e].double()
        in3 = sanitize_in3_for_dynamics(in3_raw, limits)
        q, dq = st[:, 0:8], st[:, 8:16]
        mass, cor, grav, _ = dyn_fn(q, dq, in3)
        a_ned, ok = swing_damping_accel_ned(
            mass, cor, grav, q[:, 6:8], dq[:, 6:8], dq, in3[:, 6], in3[:, 5],
            float(damp_cfg["kappa"]), float(damp_cfg["zeta"]), float(damp_cfg["a_max"]),
        )
        a_psi = rotate_ned_xy_to_yaw_free(a_ned, q[:, 5])
        good = pv & ok & in3_is_physical(in3_raw, limits) & (torch.cos(q[:, 6]).abs() > 1e-3)
        labels[s:e] = torch.nan_to_num(a_psi, nan=0.0).float() * good.unsqueeze(-1).float()
        valid[s:e] = good
    return labels, valid


class GPUResidentEpisodeStoreV4(GPUResidentEpisodeStore):
    """v3 store + per-row swing-damping labels derived from dynamics_torch (needs physics_state)."""

    def __init__(self, *args, dyn_fn=None, limits: Optional[Dict[str, float]] = None,
                 damp_cfg: Optional[Dict[str, float]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        n = self.X.shape[0]
        # source-episode position of every steady episode (same filters as the base constructor), for per-episode reports
        self.steady_ep_src = [i for i, x in enumerate(args[0])
                              if len(x) > self.max_h + 1 and (len(x) - 1 - self.max_h) >= self.min_steady_t]
        if dyn_fn is not None and self.S is not None:
            t0 = time.perf_counter()
            self.A, self.A_valid = compute_damping_labels(
                self, dyn_fn, limits or DEFAULT_PHYSICAL_PARAMS, damp_cfg or default_damp_cfg()
            )
            self.label_seconds = time.perf_counter() - t0
        else:
            self.A = torch.zeros((n, 2), dtype=torch.float32, device=self.device)
            self.A_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.label_seconds = 0.0

    def build_large_swing_pool(self, deg: float) -> int:
        """Steady rows whose label swing max(|alpha|,|beta|) exceeds `deg`; returns the pool size."""
        amp = torch.maximum(self.Y[self.steady_idx, 2].abs(), self.Y[self.steady_idx, 3].abs())
        self.large_idx = self.steady_idx[amp > math.radians(deg)]
        return int(self.large_idx.numel())

    def sample_epoch_indices(self, num_samples: int, cold_start_prob: float, alpha: float = EPISODE_SAMPLING_ALPHA,
                             large_frac: float = 0.0) -> torch.Tensor:
        """v3 episode-balanced sampling, with `large_frac` of the draws taken uniformly from the large-swing pool."""
        pool = getattr(self, "large_idx", None)
        n_large = int(round(num_samples * large_frac)) if (pool is not None and pool.numel() > 0) else 0
        base = super().sample_epoch_indices(num_samples - n_large, cold_start_prob, alpha)
        if n_large == 0:
            return base
        extra = pool[torch.randint(0, pool.numel(), (n_large,), device=self.device)]
        out = torch.cat([base, extra], dim=0)
        return out[torch.randperm(len(out), device=self.device)]

    def fetch_batch_v4(self, g: torch.Tensor):
        """(x_fast, x_slow, y_comp (B,H,4) physical, y_swing (B,4), y_offset (B,2), y_comp_mask (B,H) for damp)."""
        xf, xs, y_tau, y_sw, y_off = self.fetch_batch(g)
        pos = g.unsqueeze(1) + self.h_offsets.unsqueeze(0)
        y_comp = torch.cat([y_tau, self.A[pos]], dim=-1)
        return xf, xs, y_comp, y_sw, y_off, self.A_valid[pos]

    def fetch_windows(self, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fast_pos = g.unsqueeze(1) + self.fast_offsets.unsqueeze(0)
        slow_pos = g.unsqueeze(1) + self.slow_offsets.unsqueeze(0)
        return self.X[fast_pos].transpose(1, 2).contiguous(), self.X[slow_pos].transpose(1, 2).contiguous()


def default_damp_cfg() -> Dict[str, float]:
    return {"kappa": DAMP_KAPPA, "zeta": DAMP_ZETA, "a_max": DAMP_ACCEL_MAX_MS2}


@torch.no_grad()
def v4_physics_sanity_check(ds: Dict[str, Any], dyn_fn, device: torch.device, damp_cfg: Dict[str, float],
                            max_episodes: int = 4) -> Dict[str, Any]:
    """
    float64 checks of the new v4 physics:
      1. Swing-damping inversion identity: injecting a_xy (unsaturated) into the swing rows reproduces ddq_s*.
      2. Conditioning of M[6:8, 0:2] against det = mp^2 l^2 cos^2(alpha) cos(beta).
    """
    max_identity, max_det_err, min_det, sat_frac, n_rows = 0.0, 0.0, float("inf"), 0.0, 0
    ep_ids = [i for i, s in enumerate(ds["train_physics_state"]) if np.any(s)][:max_episodes]
    if not ep_ids:
        raise ValueError("v4 physics sanity check needs at least one train episode with physics_state.")
    limits = ds["physical_params"]
    for ep in ep_ids:
        st = torch.from_numpy(ds["train_physics_state"][ep]).to(device=device, dtype=torch.float64)
        in3 = torch.from_numpy(ds["train_in3"][ep]).to(device=device, dtype=torch.float64)
        in3 = sanitize_in3_for_dynamics(in3.unsqueeze(0).expand(len(st), -1).contiguous(), limits)
        q, dq = st[:, 0:8], st[:, 8:16]
        mass, cor, grav, _ = dyn_fn(q, dq, in3)
        a_ned, ok = swing_damping_accel_ned(
            mass, cor, grav, q[:, 6:8], dq[:, 6:8], dq, in3[:, 6], in3[:, 5],
            damp_cfg["kappa"], damp_cfg["zeta"], None,
        )
        ddq_u = torch.zeros((len(st), 6), dtype=torch.float64, device=device)
        ddq_u[:, 0:2] = a_ned
        c_dq = torch.bmm(cor, dq.unsqueeze(-1)).squeeze(-1)
        r68 = torch.bmm(mass[:, 6:8, :6], ddq_u.unsqueeze(-1)).squeeze(-1) + c_dq[:, 6:8] + grav[:, 6:8]
        m_ss = torch.stack([mass[:, 6, 6], mass[:, 7, 7]], dim=-1)
        s_des = swing_damping_desired_accel(q[:, 6:8], dq[:, 6:8], in3[:, 6], in3[:, 5],
                                            damp_cfg["kappa"], damp_cfg["zeta"])
        max_identity = max(max_identity, float((-r68 / m_ss - s_des)[ok].abs().max().item()))
        det = mass[:, 6, 0] * mass[:, 7, 1] - mass[:, 6, 1] * mass[:, 7, 0]
        det_exp = in3[:, 1] ** 2 * in3[:, 5] ** 2 * torch.cos(q[:, 6]) ** 2 * torch.cos(q[:, 7])
        max_det_err = max(max_det_err, float((det - det_exp).abs().max().item()))
        min_det = min(min_det, float(det.abs().min().item()))
        sat_frac += float((a_ned.abs() > damp_cfg["a_max"]).float().mean().item()) * len(st)
        n_rows += len(st)
    out = {
        "max_damping_identity_error_rads2": max_identity,
        "max_det_structure_error": max_det_err,
        "min_abs_det": min_det,
        "unsaturated_exceeds_a_max_fraction": sat_frac / max(n_rows, 1),
        "episodes_checked": len(ep_ids),
    }
    print(
        f"[V4 PHYSICS SANITY] damping identity err={max_identity:.2e} rad/s^2 | det structure err={max_det_err:.2e} | "
        f"min|det|={min_det:.2e} | |a|>a_max fraction={out['unsaturated_exceeds_a_max_fraction']:.3f}"
    )
    if max_identity > 1e-6 or max_det_err > 1e-6:
        raise ValueError("v4 physics sanity check failed: dynamics_torch swing/UAV coupling block is not as expected.")
    return out


# ==============================================================================
# 11. V4 MODEL: DUAL-RATE CAUSAL TCN WITH PHYSICS PRIOR + STRUCTURED CoG-TORQUE HEAD
# ==============================================================================
def rod_direction_prior(e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rod angles from the unit rod-force direction e = T_psi/|T_psi| (yaw-free), with e = (cos a sin b, -sin a, cos a cos b).
    alpha0 = -asin(e_y).  beta0 = asin(e_x).
    The exact inverse beta = atan2(e_x, e_z) was used in the first v4 run; on the test split e_z < 0 on 2.1% of rows
    (large swing / acceleration transients where T_psi is not collinear with the rod), which wraps beta0 to ~+-180 deg
    (RMSE 24 deg, corr 0.42 vs label). asin(e_x) is bounded and keeps the same sign convention (RMSE 6.7 deg, corr 0.79,
    median abs error 0.5 deg); it only under-estimates beta slightly when |alpha| is large.
    """
    alpha0 = -torch.asin(e[:, 1].clamp(-0.999999, 0.999999))
    beta0 = torch.asin(e[:, 0].clamp(-0.999999, 0.999999))
    return alpha0, beta0


class PhysicsInformedPayloadTCN(nn.Module):
    """
    Same dual-rate TCN backbone / gated fusion / FiLM as v3, with three physics-structured parts that only
    read the CURRENT sample (so the O(1) streaming wrapper stays exact):

      1. Rod-direction prior. The dataset input T_psi = mq (a - g) + u1 R e3 is the rod force acting on the
         UAV, i.e. it points along the rod (e = T/|T|, alpha0 = -asin(e_y), beta0 = asin(e_x); see rod_direction_prior).
         It enters the state head as a feature and as a learnable skip on [alpha, beta]; the TCN learns the
         residual (large swing, noise, rates).
      2. Structured compensation torque. A massless rod transmits torque to the UAV only through the hook:
             tau_comp ~ -(r_hook x T_B)_xy = mq g ( lz [T_By, -T_Bx] + T_Bz [-oy, ox] ),  T_B in body frame, T/(mq g).
         first term  = swing lever term (horizontal rod force acting at lz below the CoG, grows with swing angle)
         second term = static CoG / hook-offset term (vertical rod force acting at the lateral offset (ox, oy))
         (ox, oy) is a latent estimated from the 5 s slow branch; two learnable gains start at 1. The TCN adds
         the dynamic remainder (payload inertia, motor lag) at every horizon.
      3. Swing-damping acceleration reference head (a_damp_psi_x/y) sharing the same trunk/horizons, supervised
         with the dynamics_torch swing-inversion label (swing_damping_accel_ned).

    forward_heads returns (comp (B,H,4), state (B,4), offset_latent (B,2)), all normalised.
    """

    @property
    def HEAD_OUTPUT_NAMES(self):  # noqa: N802 (name is read by the ONNX helpers)
        base = ("comp_pred_norm", "payload_pred_norm", "offset_pred_norm")
        return base + ("unc_logvar_norm",) if self.with_unc else base

    def __init__(
        self,
        in_dim: int,
        fast_dilations: Sequence[int],
        slow_dilations: Sequence[int],
        fast_ch: int,
        slow_ch: int,
        fusion_dim: int,
        kernel_size: int,
        dropout: float,
        horizons: Sequence[int],
        ctx_idx: Sequence[int],
        x_mean: np.ndarray,
        x_std: np.ndarray,
        x_clip: float,
        x_clip_mode: str,
        soft_clip_knee_ratio: float,
        sw_mean: np.ndarray,
        sw_std: np.ndarray,
        tau_mean: np.ndarray,
        tau_std: np.ndarray,
        offset_scale: float,
        mq: float,
        gravity: float,
        lz: float,
        input_mask: Optional[np.ndarray] = None,
        with_unc: bool = False,
        deploy_idx: int = 0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.with_unc = bool(with_unc)
        self.deploy_idx = int(deploy_idx)
        self.horizons = tuple(sorted(int(h) for h in horizons))
        if self.horizons[0] != 0:
            raise ValueError(f"Horizons must start at 0, got {self.horizons}")
        self.h0_idx = 0
        self.ctx_idx = [int(i) for i in ctx_idx]
        if len(self.ctx_idx) != len(CTX_FEATURE_NAMES):
            raise ValueError(f"ctx_idx must list {CTX_FEATURE_NAMES}")
        self.mp_idx, self.l_idx = self.ctx_idx[0], self.ctx_idx[1]
        self.fusion_dim = int(fusion_dim)
        self.n_comp = len(COMP_NAMES)
        self.x_clip, self.x_clip_mode, self.knee_ratio = float(x_clip), str(x_clip_mode), float(soft_clip_knee_ratio)
        self.offset_scale = float(offset_scale)
        self.mq_g = float(mq) * float(gravity)
        self.lz = float(lz)

        def buf(name: str, arr) -> None:
            self.register_buffer(name, torch.as_tensor(np.asarray(arr), dtype=torch.float32))

        buf("ctx_mean", np.asarray(x_mean)[self.ctx_idx])
        buf("ctx_std", np.asarray(x_std)[self.ctx_idx])
        buf("sw_mean", sw_mean)
        buf("sw_std", sw_std)
        buf("tau_mean", tau_mean)
        buf("tau_std", tau_std)
        mask_np = np.ones(self.in_dim, dtype=np.float32) if input_mask is None else np.asarray(input_mask, dtype=np.float32)
        if mask_np.shape != (self.in_dim,):
            raise ValueError(f"input_mask must have shape ({self.in_dim},), got {mask_np.shape}")
        buf("input_mask", mask_np)  # 1 = channel visible to the TCN encoders, 0 = ablated (context features are read unmasked)

        self.fast_encoder = CausalTCNEncoder(self.in_dim, fast_ch, fast_dilations, kernel_size, dropout)
        self.slow_encoder = CausalTCNEncoder(self.in_dim, slow_ch, slow_dilations, kernel_size, dropout)
        self.fast_proj = nn.Linear(fast_ch, self.fusion_dim)
        self.slow_proj = nn.Linear(slow_ch, self.fusion_dim)
        self.fusion_gate = nn.Linear(fast_ch + slow_ch, self.fusion_dim)
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)
        self.physics_film = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2 * self.fusion_dim))
        nn.init.zeros_(self.physics_film[-1].weight)
        nn.init.zeros_(self.physics_film[-1].bias)
        self.fusion_act = nn.SiLU()
        self.fusion_drop = nn.Dropout(dropout)

        # physics features: [alpha0_n, beta0_n, |T|/(mq g), T_Bx, T_By, T_Bz]
        self.n_phys_feat = 6
        self.state_head = nn.Sequential(nn.Linear(self.fusion_dim + 2, 64), nn.SiLU(), nn.Linear(64, 4))
        self.prior_skip = nn.Parameter(torch.tensor(0.5))
        self.offset_head = nn.Sequential(nn.Linear(slow_ch, 32), nn.SiLU(), nn.Linear(32, 2))
        self.k_lever = nn.Parameter(torch.tensor(1.0))
        self.k_cog = nn.Parameter(torch.tensor(1.0))

        self.comp_trunk = nn.Sequential(nn.Linear(self.fusion_dim + 4 + 2 + self.n_phys_feat, 64), nn.SiLU())
        self.comp_base = nn.Linear(64, self.n_comp)
        self.n_res = len(self.horizons) - 1
        self.comp_res = nn.Linear(64, self.n_res * self.n_comp) if self.n_res > 0 else None
        for lyr in (self.comp_base, self.comp_res):
            if lyr is not None:
                nn.init.zeros_(lyr.weight)
                nn.init.zeros_(lyr.bias)
        if self.with_unc:
            # log-variance (normalised units) of [alpha, beta, tau_x, tau_y @ deploy horizon]; fed with DETACHED features so that
            # the NLL cannot distort the representation used by the estimator / compensator
            self.unc_head = nn.Sequential(nn.Linear(self.fusion_dim + 4, V3_UNC_HIDDEN), nn.SiLU(), nn.Linear(V3_UNC_HIDDEN, len(V3_UNC_NAMES)))
            nn.init.zeros_(self.unc_head[-1].weight)
            nn.init.constant_(self.unc_head[-1].bias, V3_UNC_INIT_LOGVAR)

    # ------------------------------------------------------------------ physics features
    def extract_physics_context(self, x_fast: torch.Tensor) -> torch.Tensor:
        return x_fast[:, self.ctx_idx, -1]

    def physics_features(self, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ctx (B,7) normalised -> (phys_feat (B,6), T_B (B,3) in units of mq g)."""
        raw = unnormalize_x_torch(ctx.float(), self.ctx_mean, self.ctx_std, self.x_clip, self.x_clip_mode, self.knee_ratio)
        t_psi = raw[:, 2:5]
        t_norm = t_psi.norm(dim=-1).clamp_min(1e-3)
        e = t_psi / t_norm.unsqueeze(-1)
        alpha0, beta0 = rod_direction_prior(e)
        prior_n = (torch.stack([alpha0, beta0], dim=-1) - self.sw_mean[:2]) / self.sw_std[:2]
        roll, pitch = raw[:, 5], raw[:, 6]
        cp, sp, cr, sr = torch.cos(pitch), torch.sin(pitch), torch.cos(roll), torch.sin(roll)
        x1 = cp * t_psi[:, 0] - sp * t_psi[:, 2]
        z1 = sp * t_psi[:, 0] + cp * t_psi[:, 2]
        t_b = torch.stack([x1, cr * t_psi[:, 1] + sr * z1, -sr * t_psi[:, 1] + cr * z1], dim=-1)
        return torch.cat([prior_n, t_norm.unsqueeze(-1), t_b], dim=-1), t_b

    def structured_tau_norm(self, t_b: torch.Tensor, off_n: torch.Tensor) -> torch.Tensor:
        """-(r_hook x T_B)_xy in N.m (see class doc), returned in normalised label units."""
        ox, oy = off_n[:, 0] * self.offset_scale, off_n[:, 1] * self.offset_scale
        lever = self.lz * torch.stack([t_b[:, 1], -t_b[:, 0]], dim=-1)
        cog = t_b[:, 2:3] * torch.stack([-oy, ox], dim=-1)
        tau_nm = self.mq_g * (self.k_lever * lever + self.k_cog * cog)
        return (tau_nm - self.tau_mean) / self.tau_std

    def forward_heads(self, hf: torch.Tensor, hs: torch.Tensor, ctx: torch.Tensor):
        gate = torch.sigmoid(self.fusion_gate(torch.cat([hf, hs], dim=-1)))
        fused = self.fusion_norm(gate * self.fast_proj(hf) + (1.0 - gate) * self.slow_proj(hs))
        d_gamma, beta = torch.split(self.physics_film(ctx[:, :2]), self.fusion_dim, dim=-1)
        feat = self.fusion_drop(self.fusion_act((1.0 + d_gamma) * fused + beta))

        with torch.autocast(device_type=ctx.device.type, enabled=False):
            phys_feat, t_b = self.physics_features(ctx)
        prior_n = phys_feat[:, :2].to(feat.dtype)

        state = self.state_head(torch.cat([feat, prior_n], dim=-1))
        state = state + F.pad(self.prior_skip * prior_n, (0, 2))
        off_n = self.offset_head(hs)

        trunk = self.comp_trunk(torch.cat([feat, state, off_n, phys_feat.to(feat.dtype)], dim=-1))
        with torch.autocast(device_type=ctx.device.type, enabled=False):
            tau_struct = self.structured_tau_norm(t_b, off_n.float())
        base = self.comp_base(trunk)
        base = base + F.pad(tau_struct.to(base.dtype), (0, self.n_comp - 2))
        base = base.unsqueeze(1)
        if self.comp_res is not None:
            comp = torch.cat([base, base + self.comp_res(trunk).view(-1, self.n_res, self.n_comp)], dim=1)
        else:
            comp = base
        if self.with_unc:
            logvar = self.unc_head(torch.cat([feat.detach(), state.detach()], dim=-1)).float()
            return comp, state, off_n, logvar.clamp(V3_UNC_LOGVAR_MIN, V3_UNC_LOGVAR_MAX)
        return comp, state, off_n

    def forward(self, x_fast: torch.Tensor, x_slow: torch.Tensor):
        # V3: the encoders see the masked sample; the physics context (T_psi, att, mp, L) is read from the unmasked x_fast.
        hf = self.fast_encoder(x_fast * self.input_mask.view(1, -1, 1))
        hs = self.slow_encoder(x_slow * self.input_mask.view(1, -1, 1))
        return self.forward_heads(hf, hs, self.extract_physics_context(x_fast))


class DeploymentSafetyWrapperV4(DeploymentSafetyWrapper):
    """v3 torque safety (fade-in, saturation, slew, swing-limit fallback) + the same envelope for a_damp."""

    def __init__(self, *args, damp_accel_max: float = DEPLOYMENT_DAMP_ACCEL_MAX_MS2,
                 damp_slew: float = DEPLOYMENT_DAMP_SLEW_MS3, **kwargs):
        super().__init__(*args, **kwargs)
        self.damp_accel_max = float(damp_accel_max)
        self.damp_slew = float(damp_slew)
        self.previous_a: Optional[np.ndarray] = None

    def reset(self) -> None:
        super().reset()
        self.previous_a = None

    def apply_v4(self, comp_pred_horizons: np.ndarray, swing_pred: np.ndarray, dt: float) -> Dict[str, float]:
        comp = np.asarray(comp_pred_horizons, dtype=np.float64)
        if comp.ndim != 2 or comp.shape[1] != len(COMP_NAMES):
            raise ValueError(f"Expected (horizons, {len(COMP_NAMES)}) predictions, got {comp.shape}")
        tau = self.apply(comp[:, :2], swing_pred, dt)  # advances elapsed_s once
        sel = comp[self.horizon_index, 2:4]
        sw = np.asarray(swing_pred, dtype=np.float64)
        unsafe = (not np.isfinite(sel).all()) or (not np.isfinite(sw).all()) or np.max(np.abs(sw[:2])) > self.max_swing_rad
        fade = min(1.0, self.elapsed_s / max(self.fade_in_seconds, dt))
        target = np.zeros(2) if unsafe else np.clip(sel * fade, -self.damp_accel_max, self.damp_accel_max)
        if self.previous_a is None:
            self.previous_a = np.zeros(2)
        step = self.damp_slew * dt
        self.previous_a = self.previous_a + np.clip(target - self.previous_a, -step, step)
        return {
            "tau_comp_x": float(tau[0]), "tau_comp_y": float(tau[1]), "tau_comp_z": 0.0,
            "a_damp_psi_x": float(self.previous_a[0]), "a_damp_psi_y": float(self.previous_a[1]),
        }


# ==============================================================================
# 12. V4 NORMALISATION BUNDLE, EVALUATION AND CHECKPOINT SCORE
# ==============================================================================
class V4Norms:
    """Device tensors for (de)normalising [tau, a_damp] and swing targets."""

    def __init__(self, ds: Dict[str, Any], a_mean: np.ndarray, a_std: np.ndarray, device: torch.device, offset_scale: float):
        self.y_mean = torch.tensor(ds["y_mean"], device=device, dtype=torch.float32)
        self.y_std = torch.tensor(np.maximum(ds["y_std"], 1e-6), device=device, dtype=torch.float32)
        self.sw_mean, self.sw_std = self.y_mean[2:6].view(1, 4), self.y_std[2:6].view(1, 4)
        self.a_mean = torch.tensor(a_mean, device=device, dtype=torch.float32)
        self.a_std = torch.tensor(np.maximum(a_std, 1e-3), device=device, dtype=torch.float32)
        self.comp_mean = torch.cat([self.y_mean[:2], self.a_mean]).view(1, 1, 4)
        self.comp_std = torch.cat([self.y_std[:2], self.a_std]).view(1, 1, 4)
        self.offset_scale = float(offset_scale)


def _horizon_tau_metrics(tau_true, tau_pred, horizons, active_axes, step_ms) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    h0_true = tau_true[:, 0, :][:, active_axes]
    for hi, h in enumerate(horizons):
        yt, yp = tau_true[:, hi, active_axes], tau_pred[:, hi, active_axes]
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
        zero = float(np.sqrt(np.mean(yt ** 2)))
        entry = {
            "delay_ms": round(h * step_ms, 1), "rmse_active_nm": rmse, "mae_active_nm": mae,
            "p90_abs_error_nm": float(np.percentile(np.abs(yt - yp), 90)),
            "zero_baseline_rmse_nm": zero,
            "persistence_h0_rmse_nm": float(np.sqrt(np.mean((yt - h0_true) ** 2))),
            "reduction_vs_zero_pct": round(100.0 * (1.0 - rmse / max(zero, 1e-12)), 2),
        }
        for ax in active_axes:
            nm = ("x", "y")[ax]
            entry[f"rmse_{nm}_nm"] = float(np.sqrt(np.mean((tau_true[:, hi, ax] - tau_pred[:, hi, ax]) ** 2)))
            entry[f"r2_{nm}"] = compute_r2(tau_true[:, hi, ax], tau_pred[:, hi, ax])
        out[h] = entry
    return out


def _horizon_damp_metrics(a_true, a_pred, mask, horizons, step_ms) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for hi, h in enumerate(horizons):
        m = mask[:, hi]
        if not m.any():
            out[h] = {"delay_ms": round(h * step_ms, 1), "n": 0}
            continue
        yt, yp = a_true[m, hi, :], a_pred[m, hi, :]
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        zero = float(np.sqrt(np.mean(yt ** 2)))
        out[h] = {
            "delay_ms": round(h * step_ms, 1), "n": int(m.sum()), "rmse_ms2": rmse, "zero_baseline_rmse_ms2": zero,
            "reduction_vs_zero_pct": round(100.0 * (1.0 - rmse / max(zero, 1e-12)), 2),
            "r2_x": compute_r2(yt[:, 0], yp[:, 0]), "r2_y": compute_r2(yt[:, 1], yp[:, 1]),
        }
    return out


@torch.no_grad()
def evaluate_store_v4(
    model: PhysicsInformedPayloadTCN,
    store: GPUResidentEpisodeStoreV4,
    nrm: V4Norms,
    active_tau: Sequence[int],
    sample_rate_hz: float,
    horizon_weights: Optional[np.ndarray],
    deploy_idx: int,
    batch_size: int = EVAL_BATCH_SIZE,
    eval_stride: int = 4,
    mode: str = "steady",
    indices_override: Optional[torch.Tensor] = None,
    phys: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model.eval()
    pool = indices_override if indices_override is not None else (store.steady_idx if mode == "steady" else store.cold_idx)
    if len(pool) == 0:
        return {}
    eval_idx = pool[::eval_stride]
    step_ms = 1000.0 / float(sample_rate_hz)
    tt, tp, at, ap, am = [], [], [], [], []
    st_, sp_, ot, op_ = [], [], [], []
    res: Dict[str, List[np.ndarray]] = {k: [] for k in
                                        ("acc", "acc_oracle", "tau_dec", "damp_dec", "cog_shift", "swing_abs")}
    for s in range(0, len(eval_idx), batch_size):
        g = eval_idx[s: s + batch_size]
        xf, xs, y_comp, y_sw, y_off, y_mask = store.fetch_batch_v4(g)
        comp_n, sw_n, off_n = model(xf, xs)[:3]
        comp = comp_n.float() * nrm.comp_std + nrm.comp_mean
        sw = sw_n.float() * nrm.sw_std + nrm.sw_mean
        tt.append(y_comp[..., :2].cpu().numpy()); tp.append(comp[..., :2].cpu().numpy())
        at.append(y_comp[..., 2:].cpu().numpy()); ap.append(comp[..., 2:].cpu().numpy()); am.append(y_mask.cpu().numpy())
        st_.append(y_sw.cpu().numpy()); sp_.append(sw.cpu().numpy())
        ot.append(y_off.cpu().numpy()); op_.append((off_n.float() * nrm.offset_scale).cpu().numpy())
        if phys is not None and store.S is not None:
            pst, pm, in3 = store.fetch_physics_batch(g)
            kw = dict(y_mean=nrm.y_mean, y_std=nrm.y_std, dyn_fn=phys["dyn_fn"], nominal_in3=phys["nominal_in3"],
                      tau_mode=phys["tau_mode"], limits=phys["limits"], damp_cfg=phys["damp_cfg"])
            pr = physics_consistency_v4(sw_n.float(), pst, in3, **kw)
            orc = physics_consistency_v4((y_sw - nrm.sw_mean) / nrm.sw_std, pst, in3, **kw)
            v_acc = (pr["acc_valid"] & pm).cpu().numpy()
            res["acc"].append((pr["acc_pred"] - pr["acc_target"]).cpu().numpy()[v_acc])
            res["acc_oracle"].append((orc["acc_pred"] - orc["acc_target"]).cpu().numpy()[(orc["acc_valid"] & pm).cpu().numpy()])
            v_tau = (pr["tau_valid"] & pm).cpu().numpy()
            res["tau_dec"].append((pr["tau_dec"] - y_comp[:, 0, :2]).cpu().numpy()[v_tau])
            v_d = (pr["damp_valid"] & y_mask[:, 0]).cpu().numpy()
            res["damp_dec"].append((pr["damp_psi"] - y_comp[:, 0, 2:4]).cpu().numpy()[v_d])
            ok_c = pm.cpu().numpy()
            cog = combined_cog_offset_body(y_sw, in3, pst[:, 3], pst[:, 4]).norm(dim=-1)
            res["cog_shift"].append(cog.cpu().numpy()[ok_c])
            res["swing_abs"].append(torch.maximum(y_sw[:, 0].abs(), y_sw[:, 1].abs()).cpu().numpy()[ok_c])

    tau_true, tau_pred = np.concatenate(tt), np.concatenate(tp)
    a_true, a_pred, a_mask = np.concatenate(at), np.concatenate(ap), np.concatenate(am)
    sw_true, sw_pred = np.concatenate(st_), np.concatenate(sp_)
    off_true, off_pred = np.concatenate(ot), np.concatenate(op_)

    e = sw_pred - sw_true
    swing = {}
    for i, n in enumerate(SWING_NAMES):
        swing[f"rmse_{n}"] = float(np.sqrt(np.mean(e[:, i] ** 2)))
        swing[f"r2_{n}"] = compute_r2(sw_true[:, i], sw_pred[:, i])
        swing[f"zero_baseline_rmse_{n}"] = float(np.sqrt(np.mean(sw_true[:, i] ** 2)))
    swing["angle_rmse_rad"] = float(np.sqrt(np.mean(e[:, :2] ** 2)))
    swing["angle_rmse_deg"] = float(np.degrees(swing["angle_rmse_rad"]))
    swing["rate_rmse_rads"] = float(np.sqrt(np.mean(e[:, 2:] ** 2)))
    # outlier-robust companions: the plain RMSE is dominated by the ~2% of rows with swing > 45 deg
    def _wins_rmse(x: np.ndarray) -> float:
        x2 = x.astype(np.float64) ** 2
        return float(np.sqrt(np.mean(np.minimum(x2, np.percentile(x2, 99.0)))))
    swing["angle_rmse_w99_rad"] = _wins_rmse(e[:, :2])
    swing["rate_rmse_w99_rads"] = _wins_rmse(e[:, 2:])
    swing["angle_mae_deg"] = float(np.degrees(np.mean(np.abs(e[:, :2]))))
    swing["angle_p90_abs_deg"] = float(np.degrees(np.percentile(np.abs(e[:, :2]), 90.0)))
    big = np.maximum(np.abs(sw_true[:, 0]), np.abs(sw_true[:, 1])) > np.radians(20.0)
    swing["angle_rmse_deg_swing_gt_20deg"] = (
        float(np.degrees(np.sqrt(np.mean(e[big, :2] ** 2)))) if big.any() else None
    )
    swing["fraction_swing_gt_20deg"] = float(big.mean())

    active_axes = [i for i in range(2) if active_tau[i] == 1]
    hor_tau = _horizon_tau_metrics(tau_true, tau_pred, model.horizons, active_axes, step_ms)
    rm = np.array([hor_tau[h]["rmse_active_nm"] for h in model.horizons])
    hw = np.asarray(horizon_weights, dtype=np.float64) if horizon_weights is not None else np.ones_like(rm)
    hor_damp = _horizon_damp_metrics(a_true, a_pred, a_mask, model.horizons, step_ms)
    dep_h = model.horizons[deploy_idx]
    out: Dict[str, Any] = {
        "n_samples": int(len(sw_true)),
        "mean_tau_rmse_nm": float(rm.mean()),
        "weighted_tau_rmse_nm": float((rm * hw).sum() / hw.sum()),
        "tau_rmse_deploy_nm": float(rm[deploy_idx]),
        "tau_reduction_vs_zero_deploy_pct": hor_tau[dep_h]["reduction_vs_zero_pct"],
        "damp_rmse_deploy_ms2": hor_damp[dep_h].get("rmse_ms2", float("nan")),
        "horizons": hor_tau, "damp_horizons": hor_damp, "swing": swing,
        "offset_latent": {
            "offset_rmse_mm": float(np.sqrt(np.mean((off_true - off_pred) ** 2)) * 1000.0),
            "r2_lx": compute_r2(off_true[:, 0], off_pred[:, 0]), "r2_ly": compute_r2(off_true[:, 1], off_pred[:, 1]),
        },
    }
    if res["acc"]:
        cat = {k: (np.concatenate(v) if v else np.zeros((0, 2))) for k, v in res.items() if k not in ("cog_shift", "swing_abs")}
        rms = lambda a: float(np.sqrt(np.mean(a ** 2))) if a.size else None  # noqa: E731
        cog, sab = np.concatenate(res["cog_shift"]), np.concatenate(res["swing_abs"])
        big_c = sab > np.radians(20.0)
        out["physics"] = {
            "swing_acc_residual_rmse_rads2_pred_state": rms(cat["acc"]),
            "swing_acc_residual_rmse_rads2_gt_state_floor": rms(cat["acc_oracle"]),
            "tau_decode_vs_label_rmse_nm": rms(cat["tau_dec"]),
            "damp_decode_vs_label_rmse_ms2": rms(cat["damp_dec"]),
            "combined_cog_shift_mean_mm": float(cog.mean() * 1000.0) if cog.size else None,
            "combined_cog_shift_mean_mm_swing_gt_20deg": float(cog[big_c].mean() * 1000.0) if big_c.any() else None,
        }
    return out


def print_eval_report_v4(title: str, res: Dict[str, Any], horizons: Sequence[int]) -> None:
    if not res:
        print(f"[{title}] no samples.")
        return
    sw = res["swing"]
    print(f"\n--- {title} (N={res['n_samples']:,}) ---")
    print(f"  Swing angle : RMSE={sw['angle_rmse_deg']:.2f} deg | R2(alpha)={sw['r2_alpha_psi']:.3f} R2(beta)={sw['r2_beta_psi']:.3f}"
          f" | >20deg swing: {sw['angle_rmse_deg_swing_gt_20deg']} deg ({100 * sw['fraction_swing_gt_20deg']:.1f}% samples)")
    print(f"  Swing rate  : RMSE={sw['rate_rmse_rads']:.3f} rad/s | R2(da)={sw['r2_d_alpha_psi']:.3f} R2(db)={sw['r2_d_beta_psi']:.3f}")
    ph = res.get("physics")
    if ph:
        print(f"  Dynamics    : swing-acc residual={ph['swing_acc_residual_rmse_rads2_pred_state']:.3f} rad/s^2 "
              f"(GT-state floor {ph['swing_acc_residual_rmse_rads2_gt_state_floor']:.3f}) | tau decode err="
              f"{ph['tau_decode_vs_label_rmse_nm']:.4f} Nm | a_damp decode err={ph['damp_decode_vs_label_rmse_ms2']:.3f} m/s^2")
    print("  Compensation torque [Nm] / swing-damping accel [m/s^2] per horizon:")
    print("    H  | ms   | tau RMSE | ZeroBase | vs Zero | R2_x   | R2_y   || a RMSE | ZeroBase | vs Zero | R2_x   | R2_y")
    for h in horizons:
        m, d = res["horizons"][h], res["damp_horizons"][h]
        if d.get("n", 0) == 0:
            continue
        print(f"    {h:2d} | {m['delay_ms']:4.1f} | {m['rmse_active_nm']:.5f} | {m['zero_baseline_rmse_nm']:.5f} | "
              f"{m['reduction_vs_zero_pct']:6.2f}% | {m.get('r2_x', float('nan')):.4f} | {m.get('r2_y', float('nan')):.4f} || "
              f"{d['rmse_ms2']:.4f} | {d['zero_baseline_rmse_ms2']:.4f} | {d['reduction_vs_zero_pct']:6.2f}% | "
              f"{d['r2_x']:.4f} | {d['r2_y']:.4f}")


def score_of_v4(m: Dict[str, Any], a_sig: float, r_sig: float, t_sig: float, d_sig: float, w_tau: float, w_damp: float,
                robust_mix: float = 0.0) -> float:
    sw = m["swing"]
    ang = (1.0 - robust_mix) * sw["angle_rmse_rad"] + robust_mix * sw.get("angle_rmse_w99_rad", sw["angle_rmse_rad"])
    rat = (1.0 - robust_mix) * sw["rate_rmse_rads"] + robust_mix * sw.get("rate_rmse_w99_rads", sw["rate_rmse_rads"])
    s = ang / a_sig + rat / r_sig + w_tau * m["weighted_tau_rmse_nm"] / t_sig
    d = m.get("damp_rmse_deploy_ms2", float("nan"))
    if w_damp > 0.0 and np.isfinite(d):
        s += w_damp * d / d_sig
    return float(s)


# ==============================================================================
# 13a. V4 REPORT FIGURES (training history + test-set analysis)
# ==============================================================================
HISTORY_JSON = "training_history_v3.json"
HISTORY_CSV = "training_history_v3.csv"


def history_row(epoch: int, lr: float, losses: Dict[str, float], vs: Dict[str, Any], vc: Dict[str, Any],
                score: float, seconds: float, skipped: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"epoch": epoch, "lr": lr, "seconds": seconds, "skipped_batches": skipped, "val_score": score}
    row.update({f"train_{k}": v for k, v in losses.items()})
    for tag, m in (("val", vs), ("cold", vc)):
        if not m:
            continue
        sw = m["swing"]
        row.update({
            f"{tag}_angle_rmse_deg": sw["angle_rmse_deg"], f"{tag}_rate_rmse_rads": sw["rate_rmse_rads"],
            f"{tag}_angle_w99_deg": float(np.degrees(sw["angle_rmse_w99_rad"])), f"{tag}_angle_mae_deg": sw["angle_mae_deg"],
            f"{tag}_angle_p90_deg": sw["angle_p90_abs_deg"],
            f"{tag}_rmse_alpha_rad": sw["rmse_alpha_psi"], f"{tag}_rmse_beta_rad": sw["rmse_beta_psi"],
            f"{tag}_r2_alpha": sw["r2_alpha_psi"], f"{tag}_r2_beta": sw["r2_beta_psi"],
            f"{tag}_tau_deploy_nm": m["tau_rmse_deploy_nm"], f"{tag}_tau_weighted_nm": m["weighted_tau_rmse_nm"],
            f"{tag}_tau_reduction_pct": m["tau_reduction_vs_zero_deploy_pct"], f"{tag}_damp_deploy_ms2": m["damp_rmse_deploy_ms2"],
        })
    return row


def save_history(history: List[Dict[str, Any]], out_dir: Path) -> None:
    (out_dir / HISTORY_JSON).write_text(json.dumps(_sanitize_for_json(history), indent=1, allow_nan=False), encoding="utf-8")
    keys: List[str] = []
    for r in history:
        keys += [k for k in r if k not in keys]
    lines = [",".join(keys)]
    for r in history:
        lines.append(",".join("" if r.get(k) is None else repr(r.get(k)) for k in keys))
    (out_dir / HISTORY_CSV).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 220, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })
    return plt


def _int_epoch_axis(ax) -> None:
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _save_fig(fig, fig_dir: Path, name: str) -> None:
    fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_training_history(history: List[Dict[str, Any]], best_epoch: int, fig_dir: Path) -> None:
    if not history:
        return
    plt = _plt()
    ep = np.array([r["epoch"] for r in history])

    def col(k):
        return np.array([np.nan if r.get(k) is None else r[k] for r in history], dtype=np.float64)

    def mark(ax):
        if best_epoch:
            ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch {best_epoch}")
        _int_epoch_axis(ax)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    ax = axs[0, 0]
    for k, lab in (("state", "state"), ("tau", "tau_comp"), ("damp", "a_damp"), ("slope", "slope")):
        ax.plot(ep, col(f"train_{k}"), label=lab)
    ax.set_yscale("log"); ax.set_title("Supervised training losses (normalised)"); ax.set_xlabel("epoch"); ax.legend(); _int_epoch_axis(ax)
    ax = axs[0, 1]
    for k, lab in (("acc", "swing-acc residual"), ("tphys", "tau decode"), ("dphys", "a_damp decode"), ("kin", "kinematic")):
        ax.plot(ep, col(f"train_{k}"), label=lab)
    ax.set_yscale("log"); ax.set_title("dynamics_torch / kinematic losses"); ax.set_xlabel("epoch"); ax.legend(); _int_epoch_axis(ax)
    ax = axs[1, 0]
    ax.plot(ep, col("lr"), color="C3"); ax.set_yscale("log"); ax.set_title("Learning rate (warm-up + cosine)"); ax.set_xlabel("epoch"); _int_epoch_axis(ax)
    ax = axs[1, 1]
    ax.plot(ep, col("val_score"), label="val score (steady + 0.25 cold)", color="C4"); mark(ax)
    ax.set_title("Checkpoint selection score (lower is better)"); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); _save_fig(fig, fig_dir, "fig01_training_losses")

    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    panels = (
        ("angle_rmse_deg", "Swing-angle RMSE [deg] (dashed: P99-winsorised)"), ("rate_rmse_rads", "Swing-rate RMSE [rad/s]"),
        ("tau_deploy_nm", "tau_comp RMSE @ deploy horizon [N.m]"), ("damp_deploy_ms2", "a_damp RMSE @ deploy horizon [m/s$^2$]"),
        ("r2_alpha", "R$^2$ of swing angles"), ("tau_reduction_pct", "tau RMSE reduction vs zero [%]"),
    )
    for ax, (k, title) in zip(axs.ravel(), panels):
        ax.plot(ep, col(f"val_{k}"), label="validation (steady)")
        if np.isfinite(col(f"cold_{k}")).any():
            ax.plot(ep, col(f"cold_{k}"), label="validation (cold start)", alpha=0.8)
        if k == "r2_alpha":
            ax.plot(ep, col("val_r2_beta"), label="beta (steady)", ls=":", color="C2")
            ax.legend(fontsize=8)
        if k == "angle_rmse_deg" and np.isfinite(col("val_angle_w99_deg")).any():
            ax.plot(ep, col("val_angle_w99_deg"), ls="--", color="C0", alpha=0.8)
            ax.plot(ep, col("cold_angle_w99_deg"), ls="--", color="C1", alpha=0.8)
        mark(ax); ax.set_title(title.replace("swing angles", "alpha (steady/cold) and beta"), fontsize=10); ax.set_xlabel("epoch")
        _int_epoch_axis(ax)
    axs[0, 0].legend()
    fig.tight_layout(); _save_fig(fig, fig_dir, "fig02_validation_curves")


@torch.no_grad()
def collect_predictions(model, store, nrm: V4Norms, idx: torch.Tensor, deploy_idx: int, batch_size: int = EVAL_BATCH_SIZE) -> Dict[str, np.ndarray]:
    model.eval()
    keys = ("sw_true", "sw_pred", "comp_true", "comp_pred", "damp_mask", "prior")
    out: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for s in range(0, len(idx), batch_size):
        g = idx[s: s + batch_size]
        xf, xs, y_comp, y_sw, _, y_mask = store.fetch_batch_v4(g)
        comp_n, sw_n = model(xf, xs)[:2]
        out["sw_true"].append(y_sw.cpu().numpy())
        out["sw_pred"].append((sw_n.float() * nrm.sw_std + nrm.sw_mean).cpu().numpy())
        out["comp_true"].append(y_comp[:, deploy_idx].cpu().numpy())
        out["comp_pred"].append((comp_n.float() * nrm.comp_std + nrm.comp_mean)[:, deploy_idx].cpu().numpy())
        out["damp_mask"].append(y_mask[:, deploy_idx].cpu().numpy())
        pf, _ = model.physics_features(model.extract_physics_context(xf))
        out["prior"].append((pf[:, :2].float() * nrm.sw_std[:, :2] + nrm.sw_mean[:, :2]).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def _density_scatter(ax, x, y, label, unit, max_pts=60000):
    if len(x) > max_pts:
        sel = np.random.default_rng(0).choice(len(x), max_pts, replace=False)
        x, y = x[sel], y[sel]
    lim = float(np.percentile(np.abs(np.concatenate([x, y])), 99.8)) * 1.05 + 1e-9
    ax.hexbin(x, y, gridsize=80, extent=(-lim, lim, -lim, lim), bins="log", mincnt=1, cmap="viridis")
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
    r2 = compute_r2(x, y)
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    ax.set_title(f"{label}\nR$^2$={r2:.3f}, RMSE={rmse:.4g} {unit}")
    ax.set_xlabel(f"ground truth [{unit}]"); ax.set_ylabel(f"prediction [{unit}]")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")


def plot_test_scatter(P: Dict[str, np.ndarray], horizon_ms: float, fig_dir: Path) -> None:
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(9, 9))
    sw_t, sw_p = P["sw_true"], P["sw_pred"]
    for ax, i, lab, unit, f in ((axs[0, 0], 0, "alpha (yaw-free)", "deg", 180 / np.pi), (axs[0, 1], 1, "beta (yaw-free)", "deg", 180 / np.pi),
                                (axs[1, 0], 2, "d_alpha", "deg/s", 180 / np.pi), (axs[1, 1], 3, "d_beta", "deg/s", 180 / np.pi)):
        _density_scatter(ax, sw_t[:, i] * f, sw_p[:, i] * f, lab, unit)
    fig.suptitle("Test set: swing state estimation (steady state)"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig03_test_scatter_swing_state")

    m = P["damp_mask"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 9))
    for ax, i, lab, unit, mask in ((axs[0, 0], 0, "tau_comp_x", "N.m", None), (axs[0, 1], 1, "tau_comp_y", "N.m", None),
                                   (axs[1, 0], 2, "a_damp_psi_x", "m/s$^2$", m), (axs[1, 1], 3, "a_damp_psi_y", "m/s$^2$", m)):
        t, p = P["comp_true"][:, i], P["comp_pred"][:, i]
        if mask is not None:
            t, p = t[mask], p[mask]
        _density_scatter(ax, t, p, lab, unit)
    fig.suptitle(f"Test set: compensation outputs at the deployment horizon (+{horizon_ms:.0f} ms)"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig04_test_scatter_compensation")


def plot_error_analysis(P: Dict[str, np.ndarray], fig_dir: Path) -> None:
    plt = _plt()
    e_ang = np.degrees(P["sw_pred"][:, :2] - P["sw_true"][:, :2])
    e_rate = np.degrees(P["sw_pred"][:, 2:] - P["sw_true"][:, 2:])
    e_tau = P["comp_pred"][:, :2] - P["comp_true"][:, :2]
    m = P["damp_mask"]
    e_a = (P["comp_pred"][:, 2:] - P["comp_true"][:, 2:])[m]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, e, title, unit in ((axs[0], e_ang, "Swing-angle error", "deg"), (axs[1], e_rate, "Swing-rate error", "deg/s"),
                               (axs[2], e_tau, "tau_comp error", "N.m"), (axs[3], e_a, "a_damp error", "m/s$^2$")):
        lim = float(np.percentile(np.abs(e), 99.5))
        for j, nm in enumerate(("x/alpha", "y/beta")):
            ax.hist(e[:, j], bins=120, range=(-lim, lim), alpha=0.55, density=True, label=f"{nm} (std {e[:, j].std():.3g})")
        ax.set_title(title); ax.set_xlabel(f"prediction - truth [{unit}]"); ax.legend(fontsize=8)
    fig.tight_layout(); _save_fig(fig, fig_dir, "fig05_test_error_histograms")

    swing = np.degrees(np.maximum(np.abs(P["sw_true"][:, 0]), np.abs(P["sw_true"][:, 1])))
    edges = np.array([0, 2, 5, 10, 15, 20, 30, 45, 90])
    centers, ang_rmse, rate_rmse, tau_rmse, tau_zero, counts = [], [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (swing >= lo) & (swing < hi)
        if s.sum() < 50:
            continue
        centers.append(f"{lo}-{hi}"); counts.append(int(s.sum()))
        ang_rmse.append(np.sqrt(np.mean(e_ang[s] ** 2))); rate_rmse.append(np.sqrt(np.mean(e_rate[s] ** 2)))
        tau_rmse.append(np.sqrt(np.mean(e_tau[s] ** 2))); tau_zero.append(np.sqrt(np.mean(P["comp_true"][s, :2] ** 2)))
    x = np.arange(len(centers))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    e_prior = np.degrees(P["prior"] - P["sw_true"][:, :2])
    prior_rmse = [np.sqrt(np.mean(e_prior[(swing >= lo) & (swing < hi)] ** 2)) for lo, hi in zip(edges[:-1], edges[1:])
                  if ((swing >= lo) & (swing < hi)).sum() >= 50]
    axs[0].bar(x - 0.2, ang_rmse, 0.4, color="C0", label="TCN"); axs[0].bar(x + 0.2, prior_rmse, 0.4, color="C7", label="rod prior only (T_psi)")
    axs[0].set_ylabel("angle RMSE [deg]"); axs[0].legend()
    axs[1].bar(x, rate_rmse, color="C1"); axs[1].set_ylabel("rate RMSE [deg/s]")
    axs[2].bar(x - 0.2, tau_rmse, 0.4, label="model", color="C2"); axs[2].bar(x + 0.2, tau_zero, 0.4, label="zero compensation", color="C7")
    axs[2].set_ylabel("tau_comp RMSE [N.m]"); axs[2].legend()
    for ax in axs:
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(centers, counts)], fontsize=8)
        ax.set_xlabel("max(|alpha|,|beta|) ground truth [deg]")
    fig.suptitle("Error vs swing amplitude (large-swing quality)"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig06_error_vs_swing_amplitude")


def plot_rod_prior_and_distribution(P: Dict[str, np.ndarray], stores: Dict[str, Any], large_deg: float, fig_dir: Path) -> None:
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, nm in enumerate(("alpha", "beta")):
        _density_scatter(axs[j], np.degrees(P["sw_true"][:, j]), np.degrees(P["prior"][:, j]), f"rod prior {nm} (from T_psi)", "deg")
        axs[j].set_xlabel("ground truth [deg]"); axs[j].set_ylabel("prior [deg]")
    swing = np.degrees(np.maximum(np.abs(P["sw_true"][:, 0]), np.abs(P["sw_true"][:, 1])))
    e_t = np.degrees(P["sw_pred"][:, :2] - P["sw_true"][:, :2]); e_p = np.degrees(P["prior"] - P["sw_true"][:, :2])
    edges = np.array([0, 2, 5, 10, 15, 20, 30, 45, 90]); labs, rt, rp = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (swing >= lo) & (swing < hi)
        if s.sum() >= 50:
            labs.append(f"{lo}-{hi}"); rt.append(np.median(np.abs(e_t[s]))); rp.append(np.median(np.abs(e_p[s])))
    x = np.arange(len(labs))
    axs[2].bar(x - 0.2, rt, 0.4, label="TCN", color="C0"); axs[2].bar(x + 0.2, rp, 0.4, label="rod prior only", color="C7")
    axs[2].set_xticks(x); axs[2].set_xticklabels(labs, fontsize=8); axs[2].set_ylabel("median |error| [deg]")
    axs[2].set_xlabel("max(|alpha|,|beta|) ground truth [deg]"); axs[2].legend(); axs[2].set_title("Median absolute angle error")
    fig.suptitle("Rod-direction prior from T_psi vs label (test, steady)"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig10_rod_prior_quality")

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4))
    bins = np.linspace(0, 90, 46)
    for name, st in stores.items():
        idx = st.steady_idx[:: max(1, len(st.steady_idx) // 400000)]
        amp = np.degrees(torch.maximum(st.Y[idx, 2].abs(), st.Y[idx, 3].abs()).cpu().numpy())
        ax.hist(amp, bins=bins, histtype="step", density=True, label=f"{name} (>{large_deg:g} deg: {100 * float((amp > large_deg).mean()):.1f}%)")
    ax.axvline(large_deg, color="gray", ls="--", lw=1); ax.set_yscale("log")
    ax.set_xlabel("max(|alpha|,|beta|) [deg]"); ax.set_ylabel("density"); ax.set_title("Swing-amplitude distribution (steady rows)"); ax.legend()
    fig.tight_layout(); _save_fig(fig, fig_dir, "fig11_swing_amplitude_distribution")


def plot_horizon_metrics(res: Dict[str, Any], horizons: Sequence[int], fs_hz: float, fig_dir: Path) -> None:
    plt = _plt()
    ms = [h * 1000.0 / fs_hz for h in horizons]
    th, dh = res["horizons"], res["damp_horizons"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(ms, [th[h]["rmse_active_nm"] for h in horizons], "o-", label="model")
    axs[0].plot(ms, [th[h]["zero_baseline_rmse_nm"] for h in horizons], "s--", label="zero compensation")
    axs[0].plot(ms, [th[h]["persistence_h0_rmse_nm"] for h in horizons], "^:", label="persistence of tau(t)")
    axs[0].set_ylabel("tau_comp RMSE [N.m]")
    axs[1].plot(ms, [th[h].get("r2_x", np.nan) for h in horizons], "o-", label="tau_x")
    axs[1].plot(ms, [th[h].get("r2_y", np.nan) for h in horizons], "s-", label="tau_y")
    axs[1].plot(ms, [dh[h].get("r2_x", np.nan) for h in horizons], "o--", label="a_damp_x")
    axs[1].plot(ms, [dh[h].get("r2_y", np.nan) for h in horizons], "s--", label="a_damp_y")
    axs[1].set_ylabel("R$^2$")
    axs[2].plot(ms, [dh[h].get("rmse_ms2", np.nan) for h in horizons], "o-", label="model")
    axs[2].plot(ms, [dh[h].get("zero_baseline_rmse_ms2", np.nan) for h in horizons], "s--", label="zero reference")
    axs[2].set_ylabel("a_damp RMSE [m/s$^2$]")
    for ax in axs:
        ax.set_xlabel("prediction horizon [ms]"); ax.legend()
    fig.suptitle("Test set: multi-horizon prediction quality (motor-lag compensation)"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig07_test_horizon_metrics")


def plot_strata(strata: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    groups = strata.get("steady", {})
    if not groups:
        return
    plt = _plt()
    names = list(groups)
    ang = [groups[n]["swing"]["angle_rmse_deg"] for n in names]
    rate = [groups[n]["swing"]["rate_rmse_rads"] for n in names]
    red = [groups[n]["tau_reduction_vs_zero_deploy_pct"] for n in names]
    r2 = [groups[n]["swing"]["r2_alpha_psi"] for n in names]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for ax, v, t, c in ((axs[0, 0], ang, "Swing-angle RMSE [deg]", "C0"), (axs[0, 1], rate, "Swing-rate RMSE [rad/s]", "C1"),
                        (axs[1, 0], red, "tau RMSE reduction vs zero @ deploy [%]", "C2"), (axs[1, 1], r2, "R$^2$ of alpha", "C4")):
        ax.bar(range(len(names)), v, color=c); ax.set_title(t)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=70, ha="right", fontsize=8)
    fig.suptitle("Test set (steady): stratified by rope length, payload mass, hook offset and trajectory type"); fig.tight_layout()
    _save_fig(fig, fig_dir, "fig08_test_strata")


@torch.no_grad()
def plot_episode_timeseries(model, store, nrm: V4Norms, deploy_idx: int, fs_hz: float, fig_dir: Path,
                            n_episodes: int = 3, max_seconds: float = 40.0) -> None:
    """Ground truth vs prediction on contiguous segments of test episodes (largest swing, median, smallest)."""
    if len(store.steady_ep_lens) == 0:
        return
    plt = _plt()
    starts, lens = store.steady_ep_starts.cpu().numpy(), store.steady_ep_lens.cpu().numpy()
    amp = []
    for s, n in zip(starts, lens):
        g = store.steady_idx[int(s): int(s) + int(n)]
        amp.append(float(store.Y[g[::25], 2:4].abs().max().item()))
    order = np.argsort(amp)
    picks = [order[-1], order[len(order) // 2], order[0]][:n_episodes]
    n_max = int(max_seconds * fs_hz)
    for rank, e in enumerate(picks):
        g = store.steady_idx[int(starts[e]): int(starts[e]) + min(int(lens[e]), n_max)]
        P = collect_predictions(model, store, nrm, g, deploy_idx)
        t = np.arange(len(g)) / fs_hz
        in3 = store.P[g[0]].cpu().numpy()
        fig, axs = plt.subplots(4, 2, figsize=(14, 10), sharex=True)
        d = 180 / np.pi
        spec = ((axs[0, 0], P["sw_true"][:, 0] * d, P["sw_pred"][:, 0] * d, "alpha [deg]"), (axs[0, 1], P["sw_true"][:, 1] * d, P["sw_pred"][:, 1] * d, "beta [deg]"),
                (axs[1, 0], P["sw_true"][:, 2] * d, P["sw_pred"][:, 2] * d, "d_alpha [deg/s]"), (axs[1, 1], P["sw_true"][:, 3] * d, P["sw_pred"][:, 3] * d, "d_beta [deg/s]"),
                (axs[2, 0], P["comp_true"][:, 0], P["comp_pred"][:, 0], "tau_comp_x [N.m]"), (axs[2, 1], P["comp_true"][:, 1], P["comp_pred"][:, 1], "tau_comp_y [N.m]"),
                (axs[3, 0], P["comp_true"][:, 2], P["comp_pred"][:, 2], "a_damp_psi_x [m/s$^2$]"), (axs[3, 1], P["comp_true"][:, 3], P["comp_pred"][:, 3], "a_damp_psi_y [m/s$^2$]"))
        for ax, yt, yp, lab in spec:
            ax.plot(t, yt, color="k", lw=1.2, label="ground truth"); ax.plot(t, yp, color="C3", lw=1.0, label="TCN prediction")
            ax.set_ylabel(lab)
        axs[0, 0].legend(ncol=2); axs[3, 0].set_xlabel("time [s]"); axs[3, 1].set_xlabel("time [s]")
        fig.suptitle(f"Test episode ({['largest swing', 'median swing', 'smallest swing'][rank]}): mp={in3[1]:.2f} kg, L={in3[5]:.2f} m, "
                     f"hook offset=({in3[2] * 1000:.0f}, {in3[3] * 1000:.0f}) mm; tau/a_damp at deploy horizon")
        fig.tight_layout(); _save_fig(fig, fig_dir, f"fig09_test_timeseries_{rank + 1}")


def make_report_figures(model, test_store, nrm: V4Norms, history: List[Dict[str, Any]], best_epoch: int,
                        steady_res: Dict[str, Any], strata: Dict[str, Dict[str, Any]], horizons: Sequence[int],
                        deploy_idx: int, fs_hz: float, out_dir: Path, stores: Optional[Dict[str, Any]] = None,
                        large_deg: float = V4_LARGE_SWING_DEG) -> Path:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_training_history(history, best_epoch, fig_dir)
    P = collect_predictions(model, test_store, nrm, test_store.steady_idx[::4], deploy_idx)
    plot_test_scatter(P, horizons[deploy_idx] * 1000.0 / fs_hz, fig_dir)
    plot_error_analysis(P, fig_dir)
    plot_rod_prior_and_distribution(P, stores or {"test": test_store}, large_deg, fig_dir)
    if steady_res:
        plot_horizon_metrics(steady_res, horizons, fs_hz, fig_dir)
    plot_strata(strata, fig_dir)
    plot_episode_timeseries(model, test_store, nrm, deploy_idx, fs_hz, fig_dir)
    print(f"[FIGURES] saved PNG+PDF to {fig_dir}")
    return fig_dir


EPISODE_REPORT_CSV = "episode_errors_v3.csv"


def episode_level_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Distribution of per-episode metrics (median / IQR / P90 / trimmed mean) and pooled RMSE without the worst episodes."""
    out: Dict[str, Any] = {"n_episodes": len(rows)}
    for k in ("angle_rmse_deg", "rate_rmse_degps", "tau_reduction_pct", "tau_rmse_nm"):
        v = np.sort(np.array([r[k] for r in rows], dtype=np.float64))
        keep = v[: max(1, int(np.floor(0.95 * len(v))))] if k != "tau_reduction_pct" else v[int(np.ceil(0.05 * len(v))):]
        out[k] = {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
                  "p90": float(np.percentile(v, 90)), "mean": float(v.mean()), "trimmed_mean_drop5pct": float(keep.mean())}
    by_sse = sorted(rows, key=lambda r: -r["sse_angle"])
    n_tot = sum(r["n_rows"] for r in rows)
    out["pooled_angle_rmse_deg_excl_worst_k"] = {}
    for k in (0, 1, 3, 5, 10):
        rest = by_sse[k:]
        n = sum(r["n_rows"] for r in rest)
        out["pooled_angle_rmse_deg_excl_worst_k"][str(k)] = float(np.degrees(np.sqrt(sum(r["sse_angle"] for r in rest) / max(2 * n, 1))))
    out["worst_episode_ids"] = [int(r["episode_id"]) for r in by_sse[:10]]
    out["n_rows_total"] = int(n_tot)
    return out


@torch.no_grad()
def analyze_test_episodes(model, store, nrm: V4Norms, ds: Dict[str, Any], deploy_idx: int, fs_hz: float, out_dir: Path,
                          stride: int = 2, large_deg: float = 45.0) -> Dict[str, Any]:
    """Per-episode error table (steady windows) -> CSV + console ranking + fig12. Shows where the global RMSE comes from."""
    src = getattr(store, "steady_ep_src", None)
    starts, lens = store.steady_ep_starts.cpu().numpy(), store.steady_ep_lens.cpu().numpy()
    if not src or len(src) != len(starts):
        print("[EPISODES] steady-episode map unavailable; skipped.")
        return {}
    rows: List[Dict[str, Any]] = []
    for k, (s0, n0) in enumerate(zip(starts, lens)):
        g = store.steady_idx[int(s0): int(s0) + int(n0): stride]
        if len(g) == 0:
            continue
        P = collect_predictions(model, store, nrm, g, deploy_idx)
        e_a = P["sw_pred"][:, :2] - P["sw_true"][:, :2]
        e_r = P["sw_pred"][:, 2:] - P["sw_true"][:, 2:]
        e_p = P["prior"] - P["sw_true"][:, :2]
        e_t = P["comp_pred"][:, :2] - P["comp_true"][:, :2]
        amp = np.degrees(np.max(np.abs(P["sw_true"][:, :2]), axis=1))
        big = amp > large_deg
        in3 = np.asarray(ds["test_in3"][src[k]], dtype=np.float64)
        tz = float(np.sqrt(np.mean(P["comp_true"][:, :2] ** 2)))
        rows.append({
            "episode_id": int(ds["test_ids"][src[k]]), "traj_type": int(ds["test_traj_type"][src[k]]),
            "mp_kg": float(in3[1]), "L_m": float(in3[5]), "hook_offset_mm": float(1000.0 * np.hypot(in3[2], in3[3])),
            "n_rows": int(len(g)), "max_swing_deg": float(amp.max()), "frac_swing_gt_large": float(big.mean()),
            "angle_rmse_deg": float(np.degrees(np.sqrt(np.mean(e_a ** 2)))),
            "prior_angle_rmse_deg": float(np.degrees(np.sqrt(np.mean(e_p ** 2)))),
            "rate_rmse_degps": float(np.degrees(np.sqrt(np.mean(e_r ** 2)))),
            "tau_rmse_nm": float(np.sqrt(np.mean(e_t ** 2))),
            "tau_reduction_pct": float(100.0 * (1.0 - np.sqrt(np.mean(e_t ** 2)) / max(tz, 1e-9))),
            "sse_angle": float(np.sum(e_a ** 2)), "sse_angle_large": float(np.sum(e_a[big] ** 2)),
        })
    if not rows:
        return {}
    tot = sum(r["sse_angle"] for r in rows)
    tot_big = sum(r["sse_angle_large"] for r in rows)
    for r in rows:
        r["sse_share"] = r["sse_angle"] / max(tot, 1e-12)
    order = sorted(rows, key=lambda r: -r["sse_share"])
    cum = np.cumsum([r["sse_share"] for r in order])
    keys = list(rows[0].keys())
    lines = [",".join(keys)] + [",".join(repr(r[k]) for k in keys) for r in order]
    (out_dir / EPISODE_REPORT_CSV).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[EPISODES] {len(rows)} test episodes | top-5 / top-10 / top-20 episodes carry {100 * cum[min(4, len(cum) - 1)]:.0f}% / "
          f"{100 * cum[min(9, len(cum) - 1)]:.0f}% / {100 * cum[min(19, len(cum) - 1)]:.0f}% of the squared angle error | "
          f"rows with swing > {large_deg:g} deg carry {100 * tot_big / max(tot, 1e-12):.0f}%")
    print("  rank  id  traj   mp[kg]  L[m]  off[mm]  maxSwing  frac>L  angRMSE  priorRMSE  tau-red%  share%")
    for i, r in enumerate(order[:12], 1):
        print(f"  {i:>4} {r['episode_id']:>4} {r['traj_type']:>4} {r['mp_kg']:7.3f} {r['L_m']:5.2f} {r['hook_offset_mm']:7.1f} "
              f"{r['max_swing_deg']:8.1f} {r['frac_swing_gt_large']:7.2f} {r['angle_rmse_deg']:8.2f} {r['prior_angle_rmse_deg']:9.2f} "
              f"{r['tau_reduction_pct']:8.1f} {100 * r['sse_share']:6.1f}")
    for t in sorted({r["traj_type"] for r in rows}):
        sel = [r for r in rows if r["traj_type"] == t]
        print(f"  traj_type {t}: {len(sel):>3} episodes, {100 * sum(r['sse_share'] for r in sel):5.1f}% of angle SSE, "
              f"episode-median angle RMSE {np.median([r['angle_rmse_deg'] for r in sel]):.2f} deg")
    summary = episode_level_summary(rows)
    print("[EPISODES] robust, episode-level metrics (each test episode counts once):")
    for k in ("angle_rmse_deg", "rate_rmse_degps", "tau_reduction_pct"):
        d = summary[k]
        print(f"  {k:<18} median={d['median']:.2f} IQR=[{d['p25']:.2f},{d['p75']:.2f}] p90={d['p90']:.2f} "
              f"mean={d['mean']:.2f} trimmed-mean(drop worst 5%)={d['trimmed_mean_drop5pct']:.2f}")
    print("  pooled angle RMSE [deg] after excluding the worst k episodes: " +
          ", ".join(f"k={k}: {v:.2f}" for k, v in summary["pooled_angle_rmse_deg_excl_worst_k"].items()))
    try:
        plt = _plt()
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        axs[0].plot(np.arange(1, len(cum) + 1), 100 * cum, "o-", ms=3)
        axs[0].set_xlabel("episodes sorted by contribution"); axs[0].set_ylabel("cumulative share of squared angle error [%]")
        axs[0].set_title("Where the angle error comes from (test, steady)")
        sc = axs[1].scatter([r["max_swing_deg"] for r in rows], [r["angle_rmse_deg"] for r in rows],
                            c=[r["traj_type"] for r in rows], cmap="tab10", s=[10 + 400 * r["sse_share"] * len(rows) ** 0.5 for r in rows], alpha=0.8)
        axs[1].set_xlabel("episode max swing [deg]"); axs[1].set_ylabel("episode angle RMSE [deg]")
        axs[1].set_title("Per-episode error (colour: trajectory type, size: error share)")
        fig.colorbar(sc, ax=axs[1], label="traj_type")
        fig.tight_layout()
        fig_dir = out_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
        _save_fig(fig, fig_dir, "fig12_error_by_episode")
    except Exception as exc:
        print(f"[WARN] fig12 failed: {type(exc).__name__}: {exc}")
    return summary



# ==============================================================================
# 12b. V3: SPEED-BINNED EVALUATION, UNCERTAINTY CALIBRATION, OOD / GATE STATISTICS
# ==============================================================================
def _rank(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(np.asarray(a)), _rank(np.asarray(b))
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def nll_unc_loss(logvar: torch.Tensor, st: torch.Tensor, y_sw_n: torch.Tensor, comp: torch.Tensor, y_comp_n: torch.Tensor,
                 dep_idx: int, act_t: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL, 0.5*(exp(-s)*e^2 + s), on the DETACHED normalised errors of [alpha, beta, tau_x, tau_y @ deploy horizon]."""
    e = torch.cat([(st[:, :2] - y_sw_n[:, :2]), (comp[:, dep_idx, :2] - y_comp_n[:, dep_idx, :2])], dim=-1).detach()
    e2 = e.pow(2).clamp(max=V3_UNC_ERR_CLIP ** 2)
    nll = 0.5 * (torch.exp(-logvar) * e2 + logvar)
    w = torch.cat([torch.ones(2, device=nll.device), act_t.view(-1)]).view(1, -1)
    return (nll * w).sum() / (nll.shape[0] * w.sum())


@torch.no_grad()
def collect_v3(model, store, nrm: V4Norms, idx: torch.Tensor, deploy_idx: int, unmasked: Sequence[int], ood_scale: np.ndarray,
               batch_size: int = EVAL_BATCH_SIZE) -> Dict[str, np.ndarray]:
    """Per-row predictions, labels, rod prior, horizontal speed, sigma (physical units) and max|x_norm| over the unmasked channels."""
    model.eval()
    keys = ("sw_true", "sw_pred", "tau_true", "tau_pred", "prior", "speed", "sigma", "err_n", "zmax")
    out: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    has_unc = bool(getattr(model, "with_unc", False))
    um = torch.as_tensor(list(unmasked), device=nrm.y_mean.device, dtype=torch.long)
    q_um = torch.as_tensor(np.asarray(ood_scale, dtype=np.float32), device=nrm.y_mean.device)[um]
    for s in range(0, len(idx), batch_size):
        g = idx[s: s + batch_size]
        xf, xs, y_comp, y_sw, _, _ = store.fetch_batch_v4(g)
        outs = model(xf, xs)
        comp_n, sw_n = outs[0].float(), outs[1].float()
        comp = comp_n * nrm.comp_std + nrm.comp_mean
        sw = sw_n * nrm.sw_std + nrm.sw_mean
        pf, _ = model.physics_features(model.extract_physics_context(xf))
        out["sw_true"].append(y_sw.cpu().numpy()); out["sw_pred"].append(sw.cpu().numpy())
        out["tau_true"].append(y_comp[:, deploy_idx, :2].cpu().numpy()); out["tau_pred"].append(comp[:, deploy_idx, :2].cpu().numpy())
        out["prior"].append((pf[:, :2].float() * nrm.sw_std[:, :2] + nrm.sw_mean[:, :2]).cpu().numpy())
        c0, c1 = V3_PHYS_STATE_DQ_COLS
        spd = store.S[g][:, c0:c1].norm(dim=-1) if store.S is not None else torch.zeros(len(g), device=g.device)
        out["speed"].append(spd.cpu().numpy())
        y_sw_n = (y_sw - nrm.sw_mean) / nrm.sw_std
        y_comp_n = (y_comp - nrm.comp_mean) / nrm.comp_std
        err_n = torch.cat([sw_n[:, :2] - y_sw_n[:, :2], comp_n[:, deploy_idx, :2] - y_comp_n[:, deploy_idx, :2]], dim=-1)
        out["err_n"].append(err_n.cpu().numpy())
        if has_unc:
            sig_n = torch.exp(0.5 * outs[3].float())
            scale = torch.cat([nrm.sw_std[0, :2], nrm.comp_std.view(4)[:2]])
            out["sigma"].append((sig_n * scale).cpu().numpy())
        else:
            out["sigma"].append(np.full((len(g), 4), np.nan, dtype=np.float32))
        out["zmax"].append((xf[:, um, -1].abs().float() / q_um).max(dim=1).values.cpu().numpy())  # OOD score s
    return {k: np.concatenate(v) for k, v in out.items()}


def print_speed_report(P: Dict[str, np.ndarray], train_speed_p95: Optional[float], title: str) -> List[Dict[str, Any]]:
    """H1: error vs horizontal speed (rows binned by |v_xy|). Includes the T_psi rod prior (it carries the drag error if uncorrected)."""
    spd = P["speed"]
    ea = np.degrees(P["sw_pred"][:, :2] - P["sw_true"][:, :2])
    ep = np.degrees(P["prior"] - P["sw_true"][:, :2])
    er = np.degrees(P["sw_pred"][:, 2:] - P["sw_true"][:, 2:])
    et = P["tau_pred"] - P["tau_true"]
    rows: List[Dict[str, Any]] = []
    edges = V3_SPEED_BIN_EDGES_MS
    print(f"\n--- {title}: error vs horizontal speed (train speed P95 = "
          f"{'n/a' if train_speed_p95 is None else f'{train_speed_p95:.2f} m/s'}) ---")
    print("  speed [m/s] |    n | ang RMSE [deg] (alpha/beta) | rod-prior RMSE | rate RMSE [deg/s] | tau RMSE [Nm] | zero | red%  | beyond-train")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (spd >= lo) & (spd < hi)
        if int(m.sum()) < V3_SPEED_BIN_MIN_ROWS:
            continue
        rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
        tz = rms(P["tau_true"][m])
        row = {"speed_lo": lo, "speed_hi": hi, "n": int(m.sum()), "angle_rmse_deg": rms(ea[m]),
               "alpha_rmse_deg": rms(ea[m, 0]), "beta_rmse_deg": rms(ea[m, 1]), "prior_rmse_deg": rms(ep[m]),
               "rate_rmse_degps": rms(er[m]), "tau_rmse_nm": rms(et[m]), "tau_zero_rmse_nm": tz,
               "tau_reduction_pct": 100.0 * (1.0 - rms(et[m]) / max(tz, 1e-9)),
               "beyond_train_p95": bool(train_speed_p95 is not None and lo >= train_speed_p95)}
        rows.append(row)
        print(f"  {lo:4.1f}-{hi:4.1f}   | {row['n']:>5} | {row['angle_rmse_deg']:6.2f} ({row['alpha_rmse_deg']:5.2f}/{row['beta_rmse_deg']:5.2f})"
              f"        | {row['prior_rmse_deg']:8.2f}       | {row['rate_rmse_degps']:8.2f}          | {row['tau_rmse_nm']:.4f}       | "
              f"{tz:.4f} | {row['tau_reduction_pct']:5.1f} | {'yes' if row['beyond_train_p95'] else ''}")
    return rows


def calibrate_uncertainty(P_val: Dict[str, np.ndarray], ood_scale: np.ndarray) -> Dict[str, Any]:
    """Validation-split calibration of sigma, gate thresholds (sigma_tau) and OOD thresholds (score s = max |x_norm|/q)."""
    cal: Dict[str, Any] = {"names": list(V3_UNC_NAMES), "n_rows": int(len(P_val["zmax"])),
                           "ood_channel_scale": [float(v) for v in ood_scale],
                           "ood_train_percentile": V3_OOD_TRAIN_PERCENTILE}
    sig = P_val["sigma"]
    z = P_val["zmax"]
    cal["ood_percentiles"] = list(V3_OOD_PERCENTILES)
    cal["ood_z_soft"] = float(np.percentile(z, V3_OOD_PERCENTILES[0]))
    cal["ood_z_hard"] = max(float(np.percentile(z, V3_OOD_PERCENTILES[1])), V3_OOD_MIN_HARD_OVER_SOFT * cal["ood_z_soft"])
    if not np.isfinite(sig).all():
        cal["sigma_available"] = False
        return cal
    cal["sigma_available"] = True
    phys_err = np.concatenate([P_val["sw_pred"][:, :2] - P_val["sw_true"][:, :2],
                               P_val["tau_pred"] - P_val["tau_true"]], axis=1)
    per = {}
    for i, nme in enumerate(V3_UNC_NAMES):
        s, e = sig[:, i].astype(np.float64), np.abs(phys_err[:, i]).astype(np.float64)
        ratio = e / np.maximum(s, 1e-12)
        per[nme] = {
            "spearman_sigma_vs_abs_err": spearman(s, e),
            "coverage_1sigma": float((ratio <= 1.0).mean()), "coverage_2sigma": float((ratio <= 2.0).mean()),
            "median_abs_err_over_sigma": float(np.median(ratio)),
            "sigma_scale_for_median": float(np.median(ratio) / 0.6745),  # >1: sigma optimistic, <1: pessimistic
            "sigma_p50": float(np.percentile(s, 50)), "sigma_p90": float(np.percentile(s, 90)),
            "sigma_p99": float(np.percentile(s, 99)), "sigma_p99_9": float(np.percentile(s, 99.9)),
            "rmse": float(np.sqrt(np.mean(phys_err[:, i] ** 2))),
        }
    cal["per_output"] = per
    s_tau = np.sqrt(0.5 * (sig[:, 2] ** 2 + sig[:, 3] ** 2))
    cal["gate_sigma_tau_lo"] = float(np.percentile(s_tau, V3_GATE_SIGMA_PERCENTILES[0]))
    cal["gate_sigma_tau_hi"] = float(np.percentile(s_tau, V3_GATE_SIGMA_PERCENTILES[1]))
    cal["gate_sigma_percentiles"] = list(V3_GATE_SIGMA_PERCENTILES)
    return cal


def gate_gain(sigma_tau: np.ndarray, z: np.ndarray, cal: Dict[str, Any]) -> np.ndarray:
    """Deployment gain in [0, 1]: sigma gate (if the head exists) x OOD gate (always). Mirrors tcn_node_v3.py."""
    g = np.ones_like(z, dtype=np.float64)
    if cal.get("sigma_available"):
        lo, hi = cal["gate_sigma_tau_lo"], cal["gate_sigma_tau_hi"]
        g *= np.clip((hi - sigma_tau) / max(hi - lo, 1e-12), 0.0, 1.0)
    zs, zh = cal["ood_z_soft"], cal["ood_z_hard"]
    g *= np.clip((zh - z) / max(zh - zs, 1e-12), 0.0, 1.0)
    return g


def evaluate_gate_on(P: Dict[str, np.ndarray], cal: Dict[str, Any], title: str) -> Dict[str, Any]:
    """Apply the validation-calibrated sigma / OOD thresholds to another split and report what the gate does."""
    out: Dict[str, Any] = {"title": title, "n_rows": int(len(P["zmax"]))}
    sig = P["sigma"]
    if cal.get("sigma_available") and np.isfinite(sig).all():
        phys_err = np.concatenate([P["sw_pred"][:, :2] - P["sw_true"][:, :2], P["tau_pred"] - P["tau_true"]], axis=1)
        out["spearman"] = {n: spearman(sig[:, i], np.abs(phys_err[:, i])) for i, n in enumerate(V3_UNC_NAMES)}
        out["coverage_2sigma"] = {n: float((np.abs(phys_err[:, i]) <= 2.0 * sig[:, i]).mean()) for i, n in enumerate(V3_UNC_NAMES)}
        s_tau = np.sqrt(0.5 * (sig[:, 2] ** 2 + sig[:, 3] ** 2))
    else:
        s_tau = np.zeros(len(P["zmax"]))
    g = gate_gain(s_tau, P["zmax"], cal)
    tau_t, tau_p = P["tau_true"], P["tau_pred"]
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))  # noqa: E731
    zero, plain, gated = rms(tau_t), rms(tau_p - tau_t), rms(g[:, None] * tau_p - tau_t)
    out.update({
        "ood_soft_flag_fraction": float((P["zmax"] > cal["ood_z_soft"]).mean()),
        "ood_hard_flag_fraction": float((P["zmax"] > cal["ood_z_hard"]).mean()),
        "gate_mean_gain": float(g.mean()), "gate_fraction_below_half": float((g < 0.5).mean()),
        "tau_rmse_zero_nm": zero, "tau_rmse_plain_nm": plain, "tau_rmse_gated_nm": gated,
        "tau_reduction_plain_pct": 100.0 * (1.0 - plain / max(zero, 1e-9)),
        "tau_reduction_gated_pct": 100.0 * (1.0 - gated / max(zero, 1e-9)),
    })
    lo = g < 0.5
    if lo.sum() >= 50 and (~lo).sum() >= 50:
        ea = np.degrees(P["sw_pred"][:, :2] - P["sw_true"][:, :2])
        out["angle_rmse_deg_gate_open"] = rms(ea[~lo])
        out["angle_rmse_deg_gate_closed"] = rms(ea[lo])
        out["tau_rmse_nm_gate_open"] = rms((tau_p - tau_t)[~lo])
        out["tau_rmse_nm_gate_closed"] = rms((tau_p - tau_t)[lo])
    print(f"\n--- {title}: sigma / OOD gate (thresholds from validation) ---")
    if "spearman" in out:
        print("  Spearman(sigma,|err|): " + " ".join(f"{n}={v:.2f}" for n, v in out["spearman"].items()) +
              " | cover 2sigma: " + " ".join(f"{n}={100 * v:.0f}%" for n, v in out["coverage_2sigma"].items()))
    print(f"  OOD flagged: soft {100 * out['ood_soft_flag_fraction']:.2f}% / hard {100 * out['ood_hard_flag_fraction']:.2f}% | "
          f"gate mean gain {out['gate_mean_gain']:.3f}, <0.5 on {100 * out['gate_fraction_below_half']:.1f}% of rows")
    print(f"  tau RMSE: zero {zero:.4f} | plain {plain:.4f} (-{out['tau_reduction_plain_pct']:.1f}%) | gated {gated:.4f} (-{out['tau_reduction_gated_pct']:.1f}%) Nm")
    if "angle_rmse_deg_gate_open" in out:
        print(f"  angle RMSE gate open/closed: {out['angle_rmse_deg_gate_open']:.2f} / {out['angle_rmse_deg_gate_closed']:.2f} deg | "
              f"tau RMSE open/closed: {out['tau_rmse_nm_gate_open']:.4f} / {out['tau_rmse_nm_gate_closed']:.4f} Nm")
    return out


# ==============================================================================
# 13. V3 TRAINING ENTRY POINT (v4 entry point + mask / uncertainty / speed-binned evaluation)
# ==============================================================================
NO_PATH_TOKENS = ("none", "")     # --resume none = train from scratch even when RESUME_CHECKPOINT is set


def optional_path(text: str) -> Optional[Path]:
    return None if text.strip().lower() in NO_PATH_TOKENS else Path(text)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train v3: physics-informed dual-rate causal TCN (v2 + input mask + uncertainty head + speed-binned evaluation)")
    p.add_argument("--dataset", type=Path, default=DATASET_PATH)
    p.add_argument("--stats", type=Path, default=STATS_PATH)
    p.add_argument("--out_dir", type=Path, default=V4_OUTPUT_DIR)
    p.add_argument("--resume", type=optional_path, default=RESUME_CHECKPOINT, help="v4 checkpoint (.pt) to continue from; 'none' = train from scratch")
    p.add_argument("--reset_patience", action="store_true", default=RESET_PATIENCE_ON_RESUME)
    p.add_argument("--device", default=DEFAULT_DEVICE)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    p.add_argument("--epochs", type=int, default=V4_EPOCHS)
    p.add_argument("--samples_per_epoch", type=int, default=SAMPLES_PER_EPOCH)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=V4_LEARNING_RATE)
    p.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--cold_start_prob", type=float, default=COLD_START_PROB)
    p.add_argument("--sampling_alpha", type=float, default=EPISODE_SAMPLING_ALPHA)
    p.add_argument("--fast_ch", type=int, default=FAST_CHANNELS)
    p.add_argument("--slow_ch", type=int, default=SLOW_CHANNELS)
    p.add_argument("--fusion_dim", type=int, default=FUSION_DIM)
    p.add_argument("--kernel_size", type=int, default=KERNEL_SIZE)
    p.add_argument("--dropout", type=float, default=DROPOUT)
    p.add_argument("--ema_decay", type=float, default=EMA_DECAY)
    p.add_argument("--loss", choices=("huber", "mse"), default="huber")
    p.add_argument("--huber_delta", type=float, default=1.0)
    # supervised weights
    p.add_argument("--w_state", type=float, default=V4_W_STATE)
    p.add_argument("--w_tau", type=float, default=V4_W_TAU)
    p.add_argument("--w_damp", type=float, default=V4_W_DAMP, help="swing-damping acceleration head; 0 disables its loss")
    p.add_argument("--w_slope", type=float, default=V4_W_SLOPE)
    p.add_argument("--w_offset", type=float, default=V4_W_OFFSET)
    p.add_argument("--swing_oversample", type=float, default=V4_SWING_OVERSAMPLE,
                   help="fraction of each epoch sampled from large-swing rows (0 = v3 sampling)")
    p.add_argument("--large_swing_deg", type=float, default=V4_LARGE_SWING_DEG)
    p.add_argument("--w_state_large", type=float, default=V4_W_STATE_LARGE,
                   help="amplitude-dependent state-loss weight slope k (0 = uniform weighting)")
    p.add_argument("--w_state_large_cap", type=float, default=V4_W_STATE_LARGE_CAP)
    p.add_argument("--robust_score_mix", type=float, default=V4_ROBUST_SCORE_MIX,
                   help="share of the P99-winsorised RMSE in the checkpoint-selection angle/rate terms (0 = plain RMSE)")
    # dynamics_torch weights
    p.add_argument("--physics_weight", type=float, default=V4_W_PHYS_ACC, help="swing-row Euler-Lagrange residual")
    p.add_argument("--w_tau_phys", type=float, default=V4_W_PHYS_TAU, help="tau decoded from predicted state")
    p.add_argument("--w_damp_phys", type=float, default=V4_W_PHYS_DAMP, help="damping reference at predicted state")
    p.add_argument("--w_kinematic", type=float, default=V4_W_KINEMATIC)
    p.add_argument("--kinematic_lag", type=int, default=V4_KINEMATIC_LAG_STEPS)
    p.add_argument("--kinematic_frac", type=float, default=V4_KINEMATIC_BATCH_FRACTION)
    p.add_argument("--physics_ramp_epochs", type=int, default=V4_PHYSICS_RAMP_EPOCHS)
    p.add_argument("--accel_scale", type=float, default=V4_ACCEL_LOSS_SCALE)
    # swing-damping reference definition
    p.add_argument("--damp_kappa", type=float, default=DAMP_KAPPA)
    p.add_argument("--damp_zeta", type=float, default=DAMP_ZETA)
    p.add_argument("--damp_accel_max", type=float, default=DAMP_ACCEL_MAX_MS2)
    # checkpoint selection
    p.add_argument("--w_tau_score", type=float, default=V4_W_TAU_SCORE)
    p.add_argument("--w_damp_score", type=float, default=V4_W_DAMP_SCORE)
    p.add_argument("--patience", type=int, default=V4_PATIENCE)
    p.add_argument("--mask_features", nargs="*", default=list(V3_MASK_FEATURES_DEFAULT),
                   help="input channels hidden from the TCN encoders (H3); 'none' or an empty list = no mask (v2 behaviour)")
    p.add_argument("--w_unc", type=float, default=V3_W_UNC, help="weight of the uncertainty-head NLL; 0 = no uncertainty head")
    p.add_argument("--skip_physics_sanity_check", action="store_true")
    p.add_argument("--skip_export", action="store_true", help="skip streaming/ONNX verification after training")
    p.add_argument("--no_figures", action="store_true", help="do not write report figures (needs matplotlib)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if min(args.w_state, args.w_tau, args.w_damp, args.w_slope, args.w_offset, args.physics_weight,
           args.w_tau_phys, args.w_damp_phys, args.w_kinematic, args.w_state_large) < 0.0:
        raise ValueError("All loss weights must be >= 0.")
    if not (0.0 <= args.swing_oversample < 1.0 and 0.0 <= args.robust_score_mix <= 1.0 and args.w_state_large_cap >= 1.0):
        raise ValueError("Need 0 <= swing_oversample < 1, 0 <= robust_score_mix <= 1, w_state_large_cap >= 1.")

    ds = load_dataset_splits(args.dataset, args.stats)
    print_dataset_audit(ds)
    win, pp = ds["window_config"], ds["physical_params"]
    fs_hz = float(win["fs_hz"])
    fast_len, slow_len, slow_stride = int(ds["fast_len"]), int(ds["slow_len"]), int(ds["slow_stride"])
    offset_scale = float(ds["offset_scale"])
    in_dim = ds["train"][0][0].shape[1]
    active_targets = list(ds["active_targets"])
    if len(active_targets) != 6:
        raise ValueError(f"Dataset active_target_mask needs 6 values, got {len(active_targets)}.")
    active_tau = active_targets[:2]
    if not any(active_tau):
        raise ValueError("Dataset has no active torque target.")
    tau_mode = win.get("tau_mode", "residual")
    damp_cfg = {"kappa": args.damp_kappa, "zeta": args.damp_zeta, "a_max": args.damp_accel_max}

    names = ds["feature_names"]
    missing = [n for n in CTX_FEATURE_NAMES if n not in names]
    if missing:
        raise ValueError(f"norm_stats.json input_features lacks {missing}; v4 physics prior needs {CTX_FEATURE_NAMES}.")
    ctx_idx = [names.index(n) for n in CTX_FEATURE_NAMES]
    mask_names = [] if (not args.mask_features or [m.lower() for m in args.mask_features] == ["none"]) else list(args.mask_features)
    bad_mask = [n for n in mask_names if n not in names]
    if bad_mask:
        raise ValueError(f"--mask_features {bad_mask} not in dataset input_features {names}")
    if set(mask_names) & set(CTX_FEATURE_NAMES):
        raise ValueError("The physics-context channels cannot be masked (the rod prior and the structured tau read them).")
    input_mask = np.ones(in_dim, dtype=np.float32)
    for n in mask_names:
        input_mask[names.index(n)] = 0.0
    unmasked_idx = [i for i in range(in_dim) if input_mask[i] > 0.5]
    with_unc = args.w_unc > 0.0
    print(f"[V3] input channels={in_dim} {names} | masked={mask_names or 'none'} | uncertainty head={'on' if with_unc else 'off'}")

    # ---------------- dynamics_torch: required (labels, prior-consistent losses, sanity)
    if not (ds["physics_metadata_available"] and ds["physics_state_available"]):
        raise ValueError("v4 needs per-episode in3 and physics_state (re-run preprocess_dataset_v2.py).")
    dyn_fn, dyn_src = load_payload_dynamics()
    if args.skip_physics_sanity_check:
        sanity = {"skipped": True}
    else:
        sanity = {"v3": offline_physics_sanity_check(ds, device), "v4": v4_physics_sanity_check(ds, dyn_fn, device, damp_cfg)}
    PHYSICS_DEFAULTS["accel_loss_scale"] = float(args.accel_scale)
    nominal_in3 = torch.tensor(
        [pp["mq"], pp["mp_nom"], pp["lx_nom"], pp["ly_nom"], pp["lz"], 1.0, pp["g"], pp["Ixx"], pp["Iyy"], pp["Izz"]],
        device=device, dtype=torch.float32,
    )

    # ---------------- resume metadata (architecture must match the checkpoint)
    resume_ckpt: Optional[Dict[str, Any]] = None
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = resume_ckpt.get("config", {})
        if cfg.get("model_version") != "v3" or cfg.get("target_names") != list(COMP_NAMES + SWING_NAMES):
            raise ValueError("Checkpoint is not a v3 checkpoint with the expected target schema.")
        input_mask = np.asarray(cfg["input_mask"], dtype=np.float32)
        mask_names = list(cfg["mask_features"])
        unmasked_idx = [i for i in range(in_dim) if input_mask[i] > 0.5]
        with_unc = bool(cfg["with_unc"])
        if cfg.get("rod_prior") != ROD_PRIOR_ID:
            raise ValueError("Checkpoint was trained with a different rod-direction prior (beta0 definition changed); "
                             "it cannot be resumed or re-evaluated with this file. Train from scratch.")
        if (int(cfg["in_dim"]), int(cfg["fast_len"]), int(cfg["slow_len"]), int(cfg["slow_stride"])) != (in_dim, fast_len, slow_len, slow_stride):
            raise ValueError("Checkpoint window/in_dim does not match the dataset.")
        for k in ("fast_ch", "slow_ch", "fusion_dim", "kernel_size"):
            setattr(args, k, int(cfg[k]))
        args.dropout = float(cfg["dropout"])
        args.horizons = [int(h) for h in cfg["horizons"]]
        damp_cfg = dict(cfg["damp_cfg"])

    horizons = tuple(sorted(set(args.horizons)))
    if DEPLOYMENT_HORIZON not in horizons:
        raise ValueError(f"Deployment horizon {DEPLOYMENT_HORIZON} must be in --horizons {horizons}.")
    dep_idx = horizons.index(DEPLOYMENT_HORIZON)
    fast_dils, fast_rf = select_matched_dilations(fast_len, args.kernel_size)
    slow_dils, slow_rf = select_matched_dilations(slow_len, args.kernel_size)
    print(f"[ARCH] device={device} | in_dim={in_dim} | horizons={horizons} | dynamics={dyn_src} | ctx_idx={dict(zip(CTX_FEATURE_NAMES, ctx_idx))}")
    print(f"[ARCH] fast len={fast_len} dil={fast_dils} RF={fast_rf} | slow len={slow_len} stride={slow_stride} dil={slow_dils} RF={slow_rf}")
    print(f"[DAMP] kappa={damp_cfg['kappa']} zeta={damp_cfg['zeta']} a_max={damp_cfg['a_max']} m/s^2 (soft tanh)")

    # ---------------- GPU stores (every split carries physics_state -> damping labels + dynamics eval)
    x_norm_cfg = {
        "x_mean": ds["x_mean"], "x_std": ds["x_std"], "x_clip": win["x_clip"], "x_clip_mode": win["x_clip_mode"],
        "soft_clip_knee_ratio": win["soft_clip_knee_ratio"], "mp_idx": ctx_idx[0], "l_idx": ctx_idx[1],
    }

    def make_store(split: str) -> GPUResidentEpisodeStoreV4:
        return GPUResidentEpisodeStoreV4(
            *ds[split], fast_len, slow_len, slow_stride, horizons, device,
            episodes_taut=ds[f"{split}_taut"], episodes_in3=ds[f"{split}_in3"],
            episodes_physics_state=ds[f"{split}_physics_state"], episodes_traj_type=ds[f"{split}_traj_type"],
            physical_params=pp, x_norm_cfg=x_norm_cfg, dyn_fn=dyn_fn, limits=pp, damp_cfg=damp_cfg,
        )

    t_load = time.perf_counter()
    train_store, val_store, test_store = make_store("train"), make_store("val"), make_store("test")
    print(f"[DATA] stores in {time.perf_counter() - t_load:.1f}s (damping labels: train {train_store.label_seconds:.1f}s) | "
          f"train steady/cold={len(train_store.steady_idx):,}/{len(train_store.cold_idx):,} | "
          f"val={len(val_store.steady_idx):,}/{len(val_store.cold_idx):,} | test={len(test_store.steady_idx):,}/{len(test_store.cold_idx):,}")
    if not (train_store.steady_idx.numel() and val_store.steady_idx.numel() and test_store.steady_idx.numel()):
        raise ValueError("Train/val/test each need steady samples; check split, episode length and slow_len.")
    n_large = train_store.build_large_swing_pool(args.large_swing_deg)
    print(f"[SAMPLING] large-swing pool (> {args.large_swing_deg:g} deg): {n_large:,} rows = "
          f"{100 * n_large / max(1, len(train_store.steady_idx)):.1f}% of train steady rows -> "
          f"drawn {100 * args.swing_oversample:.0f}% (+ natural share) per epoch | state weight k={args.w_state_large:g} cap={args.w_state_large_cap:g}")

    a_rows = train_store.A[train_store.A_valid]
    if a_rows.shape[0] < 1000:
        raise ValueError(f"Only {a_rows.shape[0]} valid damping labels in train; check physics_state/in3.")
    a_mean_np = a_rows.mean(dim=0).cpu().numpy()
    a_std_np = a_rows.std(dim=0).cpu().numpy()
    print(f"[DAMP] train label (yaw-free) mean={a_mean_np.round(4).tolist()} std={a_std_np.round(4).tolist()} m/s^2 | "
          f"valid rows={a_rows.shape[0]:,} | |a|>=0.98 a_max: {100 * float((a_rows.abs() > 0.98 * damp_cfg['a_max']).float().mean()):.1f}%")

    nrm = V4Norms(ds, a_mean_np, a_std_np, device, offset_scale)
    act_t = torch.tensor(list(active_tau), device=device, dtype=torch.float32).view(1, 1, 2)
    n_act = max(1.0, float(sum(active_tau)))
    a_sig = float(np.mean(ds["y_std"][2:4]))
    r_sig = float(np.mean(ds["y_std"][4:6]))
    t_sig = float(np.mean(ds["y_std"][:2][np.asarray(active_tau, dtype=bool)]))
    d_sig = float(np.mean(a_std_np))
    hw_np = compute_horizon_weights(horizons, DEPLOYMENT_HORIZON, HORIZON_PRIORITY_SIGMA)
    hw = torch.tensor(hw_np, device=device).view(1, len(horizons), 1)
    h_diff = torch.tensor(np.maximum(np.diff(np.asarray(horizons, dtype=np.float32)), 1.0), device=device).view(1, -1, 1)
    phys_eval = {"dyn_fn": dyn_fn, "nominal_in3": nominal_in3, "tau_mode": tau_mode, "limits": pp, "damp_cfg": damp_cfg}

    model = PhysicsInformedPayloadTCN(
        in_dim, fast_dils, slow_dils, args.fast_ch, args.slow_ch, args.fusion_dim, args.kernel_size, args.dropout, horizons,
        ctx_idx, ds["x_mean"], ds["x_std"], win["x_clip"], win["x_clip_mode"], win["soft_clip_knee_ratio"],
        ds["y_mean"][2:6], np.maximum(ds["y_std"][2:6], 1e-6), ds["y_mean"][:2], np.maximum(ds["y_std"][:2], 1e-6),
        offset_scale, pp["mq"], pp["g"], pp["lz"],
        input_mask=input_mask, with_unc=with_unc, deploy_idx=dep_idx,
    ).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    print(f"[MODEL] trainable params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = build_warmup_cosine_scheduler(opt, args.lr, MIN_LEARNING_RATE, LR_WARMUP_EPOCHS, args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch, best_score, best_epoch, bad = 1, float("inf"), 0, 0
    best_tau = float("inf")
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        ema.load_state_dict(resume_ckpt["ema_state_dict"])
        done = int(resume_ckpt.get("epoch", 0))
        start_epoch = done + 1
        best_score = float(resume_ckpt.get("best_val_score", best_score))
        best_tau = float(resume_ckpt.get("best_val_rmse", best_tau))
        best_epoch = int(resume_ckpt.get("best_epoch", done))
        bad = 0 if args.reset_patience else int(resume_ckpt.get("bad_epochs", 0))
        opt.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if device.type == "cuda" and "scaler_state_dict" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        if args.epochs == int(resume_ckpt.get("total_epochs", args.epochs)):
            sched.load_state_dict(resume_ckpt["scheduler_state_dict"])
        else:
            for pg in opt.param_groups:
                pg["initial_lr"] = args.lr
            sched = build_warmup_cosine_scheduler(opt, args.lr, MIN_LEARNING_RATE, LR_WARMUP_EPOCHS, args.epochs, last_epoch=done - 1)
            if args.epochs > int(resume_ckpt.get("total_epochs", args.epochs)) and not args.reset_patience:
                bad = 0
        restore_rng_state(resume_ckpt.get("rng_state"))
        print(f"[RESUME] {args.resume} done_epoch={done} -> start {start_epoch}/{args.epochs} | best={best_score:.5f}@{best_epoch} | bad={bad}")

    config = {
        "model_version": "v3", "rod_prior": ROD_PRIOR_ID, "in_dim": in_dim,
        "input_feature_names": list(names), "input_mask": input_mask.tolist(), "mask_features": mask_names, "with_unc": with_unc,
        "unc_names": list(V3_UNC_NAMES) if with_unc else [], "deploy_idx": dep_idx,
        "unc_logvar_clamp": [V3_UNC_LOGVAR_MIN, V3_UNC_LOGVAR_MAX], "fast_len": fast_len, "slow_len": slow_len, "slow_stride": slow_stride,
        "fast_dilations": fast_dils, "slow_dilations": slow_dils, "fast_ch": args.fast_ch, "slow_ch": args.slow_ch,
        "fusion_dim": args.fusion_dim, "kernel_size": args.kernel_size, "dropout": args.dropout,
        "horizons": list(horizons), "horizon_weights": hw_np.tolist(), "ctx_idx": ctx_idx,
        "ctx_feature_names": list(CTX_FEATURE_NAMES), "active_targets": active_targets,
        "target_names": list(COMP_NAMES + SWING_NAMES), "tau_mode": tau_mode, "damp_cfg": damp_cfg,
        "compensation_spec": {
            "tau_comp_x/y": "N.m, body-frame roll/pitch torque, dataset label W^-1(Q_full-Q_nom)[3:6]; = -(r_hook x T_rod)_xy + dynamic remainder",
            "a_damp_psi_x/y": "m/s^2, yaw-free frame (rotate by +psi to NED). Horizontal UAV acceleration that makes the swing follow "
                              "ddq_s*=-wn^2 q_s-2 zeta wn dq_s (wn=kappa sqrt(g/L)), soft-saturated by a_max. Feed-forward reference: "
                              "closed-loop effect NOT validated (needs SITL/Simulink).",
        },
        "deployment_safety": {
            "horizon_steps": DEPLOYMENT_HORIZON, "fade_in_seconds": DEPLOYMENT_FADE_IN_SECONDS, "tau_max_nm": DEPLOYMENT_TAU_MAX_NM,
            "tau_slew_nm_per_s": DEPLOYMENT_TAU_SLEW_NM_PER_S, "max_swing_rad": DEPLOYMENT_MAX_SWING_RAD,
            "a_damp_max_ms2": DEPLOYMENT_DAMP_ACCEL_MAX_MS2, "a_damp_slew_ms3": DEPLOYMENT_DAMP_SLEW_MS3,
        },
        "args": {k: str(v) for k, v in vars(args).items()}, "physics_sanity": sanity,
        "physical_params": pp, "window_config": win, "physics_safety": PHYSICS_DEFAULTS.copy(),
    }
    norm_dict = {
        "x_mean": ds["x_mean"], "x_std": ds["x_std"], "y_mean": ds["y_mean"], "y_std": ds["y_std"],
        "a_damp_mean": a_mean_np, "a_damp_std": a_std_np, "offset_scale": offset_scale,
        "x_clip": win["x_clip"], "x_clip_mode": win["x_clip_mode"], "soft_clip_knee_ratio": win["soft_clip_knee_ratio"],
    }
    best_path, last_path = args.out_dir / "best_tcn_v3.pt", args.out_dir / "last_tcn_v3.pt"
    history: List[Dict[str, Any]] = []
    if resume_ckpt is not None and (args.out_dir / HISTORY_JSON).is_file():
        history = [r for r in json.loads((args.out_dir / HISTORY_JSON).read_text(encoding="utf-8")) if r["epoch"] < start_epoch]
    hub = (
        (lambda a, b: F.huber_loss(a, b, reduction="none", delta=args.huber_delta))
        if args.loss == "huber" else (lambda a, b: F.mse_loss(a, b, reduction="none"))
    )
    dt = 1.0 / fs_hz
    use_phys = (args.physics_weight > 0) or (args.w_tau_phys > 0) or (args.w_damp_phys > 0)

    def eval_pair(store: GPUResidentEpisodeStoreV4, stride: int, with_phys: bool):
        kw = dict(nrm=nrm, active_tau=active_tau, sample_rate_hz=fs_hz, horizon_weights=hw_np, deploy_idx=dep_idx,
                  batch_size=EVAL_BATCH_SIZE, eval_stride=stride, phys=phys_eval if with_phys else None)
        return (evaluate_store_v4(ema.ema, store, mode="steady", **kw), evaluate_store_v4(ema.ema, store, mode="cold", **kw))

    if start_epoch > args.epochs:
        print(f"[INFO] checkpoint already finished {start_epoch - 1} epochs; skipping to test/export.")
    else:
        try:
            for epoch in range(start_epoch, args.epochs + 1):
                t0 = time.perf_counter()
                model.train()
                lr_now = opt.param_groups[0]["lr"]
                ep_idx = train_store.sample_epoch_indices(args.samples_per_epoch, args.cold_start_prob, alpha=args.sampling_alpha,
                                                          large_frac=args.swing_oversample)
                ramp = min(1.0, epoch / max(1, args.physics_ramp_epochs))
                w_acc, w_tph, w_dph = args.physics_weight * ramp, args.w_tau_phys * ramp, args.w_damp_phys * ramp
                acc = {k: 0.0 for k in ("state", "tau", "damp", "slope", "off", "acc", "tphys", "dphys", "kin", "unc")}
                nb = skipped = 0
                for s in range(0, len(ep_idx), args.batch_size):
                    g = ep_idx[s: s + args.batch_size]
                    xf, xs, y_comp, y_sw, y_off, y_mask = train_store.fetch_batch_v4(g)
                    y_comp_n = (y_comp - nrm.comp_mean) / nrm.comp_std
                    y_sw_n = (y_sw - nrm.sw_mean) / nrm.sw_std
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        outs = model(xf, xs)
                        comp, st, off = outs[:3]
                        comp, st = comp.float(), st.float()
                        e_state = hub(st, y_sw_n)
                        if args.w_state_large > 0.0:
                            amp = torch.maximum(y_sw[:, 0].abs(), y_sw[:, 1].abs())
                            w_s = (1.0 + args.w_state_large * amp / (math.pi / 4.0)).clamp(max=args.w_state_large_cap)
                            l_state = (e_state.mean(dim=1) * w_s).sum() / w_s.sum()
                        else:
                            l_state = e_state.mean()
                        err = hub(comp, y_comp_n)
                        l_tau = (err[..., :2] * act_t * hw).sum() / (err.shape[0] * err.shape[1] * n_act)
                        md = y_mask.unsqueeze(-1).float()
                        l_damp = (err[..., 2:] * md * hw).sum() / (md.sum() * 2.0).clamp_min(1.0)
                        if args.w_slope > 0 and len(horizons) > 1:
                            ps = (comp[:, 1:, :2] - comp[:, :-1, :2]) / h_diff
                            ts = (y_comp_n[:, 1:, :2] - y_comp_n[:, :-1, :2]) / h_diff
                            l_slope = (hub(ps, ts) * act_t).sum() / (ps.shape[0] * ps.shape[1] * n_act)
                        else:
                            l_slope = l_state.new_zeros(())
                        l_off = (hub(off.float(), y_off / offset_scale).mean() if args.w_offset > 0 else l_state.new_zeros(()))
                    l_unc = nll_unc_loss(outs[3].float(), st, y_sw_n, comp, y_comp_n, dep_idx, act_t) if with_unc else l_state.new_zeros(())
                    sup = (args.w_state * l_state + args.w_tau * l_tau + args.w_damp * l_damp
                           + args.w_slope * l_slope + args.w_offset * l_off + args.w_unc * l_unc)

                    l_acc = l_tph = l_dph = l_kin = sup.new_zeros(())
                    if use_phys and (w_acc > 0 or w_tph > 0 or w_dph > 0):
                        pst, pmask, in3 = train_store.fetch_physics_batch(g)
                        pr = physics_consistency_v4(st, pst, in3, nrm.y_mean, nrm.y_std, dyn_fn, nominal_in3, tau_mode, pp, damp_cfg)
                        if w_acc > 0:
                            e_acc = (pr["acc_pred"] - pr["acc_target"]) / float(args.accel_scale)
                            l_acc = masked_mean_loss(F.smooth_l1_loss(e_acc, torch.zeros_like(e_acc), reduction="none"), pr["acc_valid"] & pmask)
                        if w_tph > 0:
                            e_t = (pr["tau_dec"] - y_comp[:, 0, :2]) / nrm.y_std[:2]
                            l_tph = masked_mean_loss(F.smooth_l1_loss(e_t, torch.zeros_like(e_t), reduction="none") * act_t[0], pr["tau_valid"] & pmask)
                        if w_dph > 0:
                            e_d = (pr["damp_psi"] - y_comp[:, 0, 2:4]) / nrm.a_std
                            l_dph = masked_mean_loss(F.smooth_l1_loss(e_d, torch.zeros_like(e_d), reduction="none"), pr["damp_valid"] & y_mask[:, 0])
                    if args.w_kinematic > 0:
                        n_sub = max(8, int(len(g) * args.kinematic_frac))
                        g_now, g_prev = g[:n_sub], g[:n_sub] - args.kinematic_lag
                        xf2, xs2 = train_store.fetch_windows(g_prev)
                        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                            st_prev = model(xf2, xs2)[1]
                        ph_now = st[:n_sub] * nrm.y_std[2:6] + nrm.y_mean[2:6]
                        ph_prev = st_prev.float() * nrm.y_std[2:6] + nrm.y_mean[2:6]
                        fd_rate = (ph_now[:, 0:2] - ph_prev[:, 0:2]) / (args.kinematic_lag * dt)
                        e_k = (fd_rate - 0.5 * (ph_now[:, 2:4] + ph_prev[:, 2:4])) / nrm.y_std[4:6]
                        kin_ok = train_store.physics_valid[g_now] & train_store.physics_valid[g_prev]
                        l_kin = masked_mean_loss(F.smooth_l1_loss(e_k, torch.zeros_like(e_k), reduction="none"), kin_ok)
                    loss = sup + w_acc * l_acc + w_tph * l_tph + w_dph * l_dph + args.w_kinematic * ramp * l_kin
                    if not torch.isfinite(loss):
                        opt.zero_grad(set_to_none=True)
                        skipped += 1
                        continue
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                    if not torch.isfinite(gn):
                        opt.zero_grad(set_to_none=True)
                        scaler.update()
                        skipped += 1
                        continue
                    scaler.step(opt)
                    scaler.update()
                    ema.update(model)
                    for k, v in (("state", l_state), ("tau", l_tau), ("damp", l_damp), ("slope", l_slope), ("off", l_off),
                                 ("acc", l_acc), ("tphys", l_tph), ("dphys", l_dph), ("kin", l_kin), ("unc", l_unc)):
                        acc[k] += float(v.item())
                    nb += 1
                if nb == 0:
                    raise FloatingPointError(f"Epoch {epoch}: every batch had a non-finite loss/gradient; stopping to protect checkpoints.")
                sched.step()

                vs, vc = eval_pair(val_store, VAL_EVAL_STRIDE, with_phys=False)
                score = score_of_v4(vs, a_sig, r_sig, t_sig, d_sig, args.w_tau_score, args.w_damp_score, args.robust_score_mix)
                if vc:
                    score += V4_COLD_SCORE_WEIGHT * score_of_v4(vc, a_sig, r_sig, t_sig, d_sig, args.w_tau_score, args.w_damp_score,
                                                                 args.robust_score_mix)
                is_best = score < best_score
                if is_best:
                    best_score, best_tau, best_epoch, bad = score, vs["weighted_tau_rmse_nm"], epoch, 0
                else:
                    bad += 1
                payload = build_checkpoint_payload(
                    model, ema, opt, sched, scaler, epoch, args.epochs, best_score, best_tau, best_epoch, bad,
                    config, norm_dict, {"steady": vs, "cold": vc, "score": score}, checkpoint_version="5.0",
                )
                save_checkpoint_atomic(payload, last_path)
                if is_best:
                    save_checkpoint_atomic(payload, best_path)
                d = max(nb, 1)
                print(
                    f"Epoch {epoch:03d}/{args.epochs} ({time.perf_counter() - t0:4.1f}s) lr={lr_now:.2e} | "
                    f"state={acc['state']/d:.4f} tau={acc['tau']/d:.4f} damp={acc['damp']/d:.4f} slp={acc['slope']/d:.4f} "
                    f"| phys acc={acc['acc']/d:.4f} tau={acc['tphys']/d:.4f} damp={acc['dphys']/d:.4f} kin={acc['kin']/d:.4f} nll={acc['unc']/d:.3f} "
                    f"| val ang={vs['swing']['angle_rmse_deg']:.2f}deg(w99 {np.degrees(vs['swing']['angle_rmse_w99_rad']):.2f}) rate={vs['swing']['rmse_d_alpha_psi']:.3f}/{vs['swing']['rmse_d_beta_psi']:.3f}r/s "
                    f"R2={vs['swing']['r2_alpha_psi']:.2f}/{vs['swing']['r2_beta_psi']:.2f} tau@{DEPLOYMENT_HORIZON}={vs['tau_rmse_deploy_nm']:.4f}Nm"
                    f"(-{vs['tau_reduction_vs_zero_deploy_pct']:.0f}%) a_damp={vs['damp_rmse_deploy_ms2']:.3f}m/s2 | "
                    f"cold ang={vc['swing']['angle_rmse_deg'] if vc else float('nan'):.2f}deg | score={score:.4f}{' *' if is_best else ''}"
                    + (f" | skipped={skipped}" if skipped else "")
                )
                history.append(history_row(epoch, lr_now, {k: v / d for k, v in acc.items()}, vs, vc, score,
                                           time.perf_counter() - t0, skipped))
                save_history(history, args.out_dir)
                if bad >= args.patience:
                    print(f"[EARLY STOP] no improvement for {args.patience} epochs (best epoch {best_epoch}).")
                    break
        except KeyboardInterrupt:
            print(f"\n[INTERRUPTED] Ctrl+C. Latest checkpoint kept at: {last_path}")

    eval_path = best_path if best_path.is_file() else last_path
    if not eval_path.is_file():
        print("[WARN] no checkpoint saved; nothing to evaluate.")
        return
    ck = torch.load(eval_path, map_location=device, weights_only=False)
    ema.load_state_dict(ck["ema_state_dict"])
    model.load_state_dict(ck["ema_state_dict"]["module"])

    ts, tc = eval_pair(test_store, TEST_EVAL_STRIDE, with_phys=True)
    print_eval_report_v4("TEST - STEADY (EMA)", ts, horizons)
    print_eval_report_v4("TEST - COLD START (EMA)", tc, horizons)
    strata = evaluate_test_strata(
        model, test_store, nrm.y_mean, nrm.y_std, offset_scale, active_tau, fs_hz, hw_np,
        eval_fn=lambda idx, mode: evaluate_store_v4(
            model, test_store, nrm, active_tau, fs_hz, hw_np, dep_idx, EVAL_BATCH_SIZE, TEST_EVAL_STRIDE, mode, idx, phys_eval),
    )
    for mode_name, groups in strata.items():
        for group_name, metrics in groups.items():
            print_eval_report_v4(f"TEST {mode_name.upper()} - {group_name}", metrics, horizons)

    if not args.no_figures:
        try:
            make_report_figures(model, test_store, nrm, history, best_epoch, ts, strata, horizons, dep_idx, fs_hz, args.out_dir,
                                stores={"train": train_store, "val": val_store, "test": test_store}, large_deg=args.large_swing_deg)
        except Exception as exc:  # figures must never block the summary / export
            print(f"[ERROR] figure generation failed: {type(exc).__name__}: {exc}")
    ep_summary: Dict[str, Any] = {}
    try:
        ep_summary = analyze_test_episodes(model, test_store, nrm, ds, dep_idx, fs_hz, args.out_dir, large_deg=45.0)
    except Exception as exc:  # diagnostics must never block the summary / export
        print(f"[ERROR] per-episode analysis failed: {type(exc).__name__}: {exc}")

    # ---------------- V3 diagnostics: speed-binned error (H1), sigma calibration / OOD gate (H4)
    v3_report: Dict[str, Any] = {}
    try:
        tr_idx = train_store.steady_idx[:: max(1, len(train_store.steady_idx) // 200000)]
        spd_tr = train_store.S[tr_idx][:, V3_PHYS_STATE_DQ_COLS[0]:V3_PHYS_STATE_DQ_COLS[1]].norm(dim=-1).cpu().numpy()
        train_speed = {"p50": float(np.percentile(spd_tr, 50)), "p95": float(np.percentile(spd_tr, 95)),
                       "p99": float(np.percentile(spd_tr, 99)), "max": float(spd_tr.max())}
        print(f"[V3] train horizontal speed [m/s]: {train_speed}")
        x_tr = train_store.X[train_store.steady_idx[:: max(1, len(train_store.steady_idx) // V3_OOD_SCALE_MAX_ROWS)]].abs().float().cpu().numpy()
        ood_scale = np.maximum(np.percentile(x_tr, V3_OOD_TRAIN_PERCENTILE, axis=0), V3_OOD_SCALE_FLOOR)
        P_val = collect_v3(model, val_store, nrm, val_store.steady_idx[::V3_CAL_STRIDE], dep_idx, unmasked_idx, ood_scale)
        P_tst = collect_v3(model, test_store, nrm, test_store.steady_idx[::V3_CAL_STRIDE], dep_idx, unmasked_idx, ood_scale)
        cal = calibrate_uncertainty(P_val, ood_scale)
        v3_report = {
            "mask_features": mask_names, "with_unc": with_unc, "train_speed_ms": train_speed,
            "speed_bins_val": print_speed_report(P_val, train_speed["p95"], "VALIDATION"),
            "speed_bins_test": print_speed_report(P_tst, train_speed["p95"], "TEST"),
            "calibration_val": cal, "gate_test": evaluate_gate_on(P_tst, cal, "TEST"),
        }
        ck_cfg = dict(ck.get("config", {}))
        ck_cfg["uncertainty_calibration"] = cal
        ck_cfg["train_speed_ms"] = train_speed
        ck["config"] = ck_cfg
        save_checkpoint_atomic(ck, best_path if best_path.is_file() else last_path)
        print(f"[V3] calibration stored in {best_path.name if best_path.is_file() else last_path.name} (config['uncertainty_calibration'])")
    except Exception as exc:  # diagnostics must never block the export
        import traceback
        traceback.print_exc()
        print(f"[ERROR] V3 diagnostics failed: {type(exc).__name__}: {exc}")

    stream_info: Dict[str, Any] = {"skipped": True}
    if not args.skip_export:
        try:
            stream_info = verify_streaming_and_benchmark(
                model, ds["test"][0][0], fast_len, slow_len, slow_stride, fs_hz, args.out_dir, tag="v3")
        except Exception as exc:  # keep the evaluation summary even if export tooling fails
            stream_info = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[ERROR] streaming/ONNX verification failed: {stream_info['error']}")

    summary = _sanitize_for_json({
        "model_version": "v3", "v3": v3_report, "best_epoch": best_epoch, "best_val_score": float(ck.get("best_val_score", float("nan"))),
        "physics_sanity": sanity, "compensation_spec": config["compensation_spec"], "damp_cfg": damp_cfg,
        "deployment_safety": config["deployment_safety"], "test_steady": ts, "test_cold": tc, "test_strata": strata,
        "streaming_verification": stream_info, "episode_summary": ep_summary,
    })
    out_json = args.out_dir / "eval_summary_v3.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] best={best_path} last={last_path} summary={out_json}")


if __name__ == "__main__":
    main()
