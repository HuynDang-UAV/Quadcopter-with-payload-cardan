"""
preprocess_dataset_v3.py  (built on preprocess_dataset_v2.py; v2 is untouched)
Chuyển đổi raw_dataset (CSV từ Simulink/Gazebo 125 Hz) thành norm_dataset v2
phục vụ huấn luyện Dual-Rate Causal TCN + Physics Bottleneck.

Các nâng cấp chính ở phiên bản v2.3 (đồng bộ schema v3.0):
  1. Filter-then-Trim: Tính đạo hàm Savitzky-Golay và lọc thông thấp zero-phase Butterworth
     trên đoạn có lề đệm, sau đó cắt bỏ post_filter_trim mẫu ở cả 2 đầu của X và Y
     -> Triệt tiêu hoàn toàn edge artifact.
  2. Time-Discontinuity Splitting: Tự động tách đoạn nếu phát hiện nhảy bước thời gian dt.
  3. Two-Stage Physics Sanity Gating: Loại bỏ khung hình va chạm/lật/sát điểm kỳ dị Cardan
     và các đỉnh moment phi vật lý trước khi đưa vào dataset.
  4. Single Source of Truth giữa Dataclass và CLI argparse (không còn ghi đè ngầm).
  5. Mô hình thanh treo thẳng cứng (rigid rod): loại bỏ tính toán kiểm tra chùng dây thừa,
     vẫn giữ khóa taut_mask_{ep_id} (all-True) để tương thích ngược schema NPZ.
  6. Stratified source-file split (có gom tầng đơn lẻ) + float64 train-only stats
     + soft_tanh bounded input clipping + xuất JSON chuẩn RFC 8259 (allow_nan=False).

Vị trí: <project_root>\Training\preprocess_dataset_v3.py (cùng thư mục với dynamics_torch.py;
dữ liệu thô ở <project_root>\Dataset_Simulink_Auto_V2, file tham số <project_root>\Collect__InitParam_V2.m).

V3 additions (hypothesis H1/H3 of the V3 plan; every one can be switched off to reproduce the v2 feature layout):
  1. Rotor-drag correction of the rod-tension features. T_psi = mq (a - g) + u1 R e3 contains the rotor drag
     force -c_d(u1) v that no model accounts for (swing error ~1.6 deg per m/s of speed). The features T_psi_x/y_norm
     (hence also e_tilde and the rod-direction prior of the network) are replaced by T_psi + c_d(u1) v_psi, with
         c_d(u1) = n_rotors * rotor_drag_coeff * omega,   omega = sqrt(u1 / (n_rotors * b_coef))
     (Gazebo multicopter motor model: F_drag = -omega_i * rotorDragCoefficient * v_perp per rotor).
     --drag_mode off reproduces the v2 features. A quasi-static regression of the measured residual on v_psi is stored
     in norm_stats.json["drag_validation"] as an independent check of the physical c_d.
  2. Two extra input channels v_psi_x, v_psi_y (yaw-free horizontal velocity [m/s]); --no_velocity_features drops them.
  3. Speed-aware split: per-episode p95 horizontal speed is stored; strata include a speed tercile, and
     --holdout_fast_quantile q sends every episode above that speed quantile to the TEST split only (extrapolation test).
"""

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, savgol_filter, sosfiltfilt

# Đảm bảo import được dynamics_torch.py nằm cùng thư mục dự án
TRAINING_DIR = Path(__file__).resolve().parent      # <project_root>/Training (dynamics_torch.py, norm_dataset*, checkpoints*)
PROJECT_ROOT = TRAINING_DIR.parent                  # <project_root> (Dataset_Simulink_Auto, Collect__InitParam_V2.m)
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from dynamics_torch import quad_payload_dynamics  # noqa: E402


# ==============================================================================
# 1. CẤU HÌNH THAM SỐ VẬT LÝ, CỬA SỔ & CHẤT LƯỢNG DỮ LIỆU (QC)
# ==============================================================================
SCHEMA_VERSION = "4.0"
SPARSE_ACTIVE_STD_CHANNELS: Tuple[int, ...] = ()
ZERO_MEAN_TARGETS = False
VALID_X_CLIP_MODES = ("hard", "tanh", "soft_tanh")


@dataclass
class QuadPhysicalParams:
    """Tham số vật lý danh định của UAV X500 (đồng bộ từ Collect__InitParam_V2.m nếu có)."""
    mq: float = 2.075
    mp_nom: float = 0.0
    lx_nom: float = 0.0
    ly_nom: float = 0.0
    lz: float = 0.05
    g: float = 9.81
    Ixx: float = 0.0227
    Iyy: float = 0.0227
    Izz: float = 0.0420
    tau_ref_xy: float = 2.0
    tau_ref_z: float = 1.0
    L_ref: float = 1.0
    # --- v3: rotor drag model (see module docstring). n_rotors / b_coef come from Collect__InitParam_V<n>.m;
    # rotor_drag_coeff is the Gazebo model.sdf value of x500_payload (rotorDragCoefficient).
    n_rotors: float = 4.0
    b_coef: float = 1.52e-5
    rotor_drag_coeff: float = 8.06e-5
    drag_mode: str = "physical"         # "physical" | "off"


@dataclass
class WindowAndFilterConfig:
    """Cấu hình cửa sổ Dual-Rate TCN và bộ lọc tiền xử lý (tương thích diagnostic v2.2)."""
    fs_hz: float = 125.0
    fast_len: int = 64
    slow_len: int = 125
    slow_stride: int = 5
    horizon: int = 3
    ground_clearance_margin_m: float = 0.15
    tau_mode: str = "residual"      # "residual" (Q_full - Q_nom) hoặc "full"
    savgol_win: int = 21            # Phải là số lẻ >= savgol_poly + 2
    savgol_poly: int = 3
    tau_lpf_hz: float = 15.0        # <= 0 để tắt LPF
    pre_trim_samples: int = 35      # Cắt vùng cất/hạ cánh trước lọc (~0.28s ở 125Hz)
    post_filter_trim: int = 32      # Cắt lề quá độ SavGol/LPF ở cả 2 đầu sau lọc (>= savgol_win // 2)
    x_clip: float = 10.0            # Ngưỡng chặn |X_norm| (<= 0 để tắt)
    x_clip_mode: str = "soft_tanh"  # "hard", "tanh" hoặc "soft_tanh" (tuyến tính 1:1 trong [-7σ, 7σ])
    soft_clip_knee_ratio: float = 0.7
    robust_stats: bool = True       # Winsorize p0.1..p99.9 khi tính x_mean, x_std


@dataclass
class PhysicsQCConfig:
    """Ngưỡng kiểm định vật lý để loại bỏ khung hình va chạm/lật/điểm kỳ dị Cardan."""
    max_att_rad: float = float(np.deg2rad(60.0))
    max_rate_rads: float = 8.0          # ~458 deg/s (p, q, r)
    max_acc_g: float = 4.5              # Gia tốc tổng tối đa [g]
    max_swing_rad: float = 1.25         # ~71.6 deg (tránh điểm kỳ dị cos(alpha) -> 0 ở 90 deg)
    max_dswing_rads: float = 5.5        # Vận tốc góc lắc tối đa [rad/s]
    min_u1_ratio: float = 0.05          # Lực đẩy tối thiểu so với mq*g (đang bay)
    max_tau_comp_xy: float = 2.5        # Giới hạn moment bù Roll/Pitch hợp lệ [N.m]
    episode_max_saturation_fraction: float = 0.30
    actuator_saturation_ratio: float = 0.98
    max_angular_accel_rads2: float = 500.0
    max_position_error_m: float = 6.0
    tau_cmd_limit_xy_nm: float = 5.29
    tau_cmd_limit_z_nm: float = 0.547
    thrust_limit_n: float = 60.8
    e_tilde_clip: float = 3.0           # Giới hạn tỷ số hướng thanh treo T_xy / T_z
    t_z_min_norm: float = 0.05          # Mẫu số tối thiểu của T_psi_z_norm
    x_std_floor: float = 1e-3           # Sàn tối thiểu cho x_std
    dead_target_std_eps: float = 1e-6   # Ngưỡng nhận diện kênh target chết (hằng số)
    dead_target_std_fallback: float = 1.0  # Giá trị y_std an toàn thay cho 1e-4
    y_std_floor: float = 1e-3
    # Swing-sensor QC (val_alpha/val_beta/val_d_*): physically impossible signatures of a dead or frozen payload state
    enable_swing_sensor_qc: bool = True
    swing_dead_eps: float = 1e-9            # |alpha|,|beta|,|d_alpha|,|d_beta| all below this = exactly-zero state
    swing_dead_min_run_s: float = 1.0       # zero state for >= this long while logged = dead sensor / locked joint
    swing_frozen_rate_eps: float = 1e-6     # |d_alpha|,|d_beta| below this = no swing motion at all
    swing_frozen_min_angle_rad: float = 0.0349  # ~2 deg: frozen at a non-trivial angle (payload resting / entangled)
    swing_frozen_min_run_s: float = 1.0


# Single source of truth cho mặc định CLI
DEFAULT_WIN_CFG = WindowAndFilterConfig()
DEFAULT_QC_CFG = PhysicsQCConfig()

REQUIRED_CSV_COLUMNS = [
    "time",
    "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z",
    "acc_x", "acc_y", "acc_z",
    "att_roll", "att_pitch", "att_yaw",
    "rate_p", "rate_q", "rate_r",
    "sp_roll", "sp_pitch", "sp_yaw",
    "tau_x", "tau_y", "tau_z",
    "u1N", "mp_hat",
    "true_mp", "true_l", "true_lx", "true_ly",
    "val_alpha", "val_beta", "val_d_alpha", "val_d_beta",
]

INPUT_FEATURE_NAMES_V2 = [
    "acc_psi_x_norm",     # 0: Gia tốc ngang theo hướng mũi UAV / g
    "acc_psi_y_norm",     # 1: Gia tốc ngang vuông góc mũi UAV / g
    "T_psi_x_norm",       # 2: Lực dọc thanh treo ảo trục X yaw-free / (mq * g)
    "T_psi_y_norm",       # 3: Lực dọc thanh treo ảo trục Y yaw-free / (mq * g)
    "T_psi_z_norm",       # 4: Lực dọc thanh treo ảo trục Z yaw-free / (mq * g)
    "e_tilde_psi_x",      # 5: Tỷ số hướng thanh treo không thứ nguyên X (khử mp)
    "e_tilde_psi_y",      # 6: Tỷ số hướng thanh treo không thứ nguyên Y (khử mp)
    "att_roll",           # 7: Góc Roll thân UAV [rad]
    "att_pitch",          # 8: Góc Pitch thân UAV [rad]
    "rate_p",             # 9: Vận tốc góc Roll p [rad/s]
    "rate_q",             # 10: Vận tốc góc Pitch q [rad/s]
    "rate_r",             # 11: Vận tốc góc Yaw r [rad/s]
    "sp_roll",            # 12: Lệnh góc Roll từ SMC vị trí [rad]
    "sp_pitch",           # 13: Lệnh góc Pitch từ SMC vị trí [rad]
    "u1_norm",            # 14: Tổng lực đẩy SMC / (mq * g)
    "tau_x_norm",         # 15: Lệnh moment Roll SMC chuẩn hóa
    "tau_y_norm",         # 16: Lệnh moment Pitch SMC chuẩn hóa
    "mp_hat_ratio",       # 17: Khối lượng tải ước lượng từ RLS / mq
    "L_declared_ratio",   # 18: Chiều dài thanh treo khai báo / L_ref
]
# v3: appended (so the first 19 indices keep their v2 meaning); T_psi_* above are drag-corrected unless drag_mode == "off"
VELOCITY_FEATURE_NAMES = [
    "v_psi_x",            # 19: Vận tốc ngang UAV theo hướng mũi (yaw-free) [m/s]
    "v_psi_y",            # 20: Vận tốc ngang UAV vuông góc mũi (yaw-free) [m/s]
]
INPUT_FEATURE_NAMES = list(INPUT_FEATURE_NAMES_V2)   # replaced in build_dataset() according to --no_velocity_features
EXCLUDED_DIR_PREFIX = "_"            # sub-folders starting with this (e.g. _quarantine from Dataset_Inspector.html) are never read
EPISODE_FILE_GLOB = "traj_ob*.csv"   # episode files only (a merged folder also holds merge_manifest.csv at its root, which is not an episode)
# CLI defaults. v3a run: the merged V1+V2 folder made with Dataset_Inspector.html (section 7). Previous defaults of the V3 run:
#   raw_dir "Dataset_Simulink_Auto_V2" -> out_dir "norm_dataset_v3" (kept untouched: baseline of the V3 / GRU results).
DEFAULT_RAW_DIR = PROJECT_ROOT / "Dataset_Simulink_Auto_V3"
DEFAULT_OUT_DIR = TRAINING_DIR / "norm_dataset_v3a"
DEFAULT_INIT_PARAM = PROJECT_ROOT / "Collect__InitParam_V2.m"
SPEED_BIN_COUNT = 3                                # speed strata of the split (terciles of per-episode p95 speed)
DRAG_QS_MAX_RATE_RADS = 0.05        # quasi-static rows for the drag validation: |d_alpha|,|d_beta| below this [rad/s]
DRAG_QS_MAX_ACC_MS2 = 0.3           # ... and horizontal UAV acceleration below this [m/s^2]
DRAG_QS_MIN_SPEED_MS = 0.3          # ... and horizontal speed above this (otherwise v carries no information)

TARGET_NAMES = [
    "tau_comp_x",         # 0: Moment bù tải feedforward trục Roll [N.m] (u_total = u_nom + tau_comp)
    "tau_comp_y",         # 1: Moment bù tải feedforward trục Pitch [N.m]
    "alpha_psi",          # 2: Góc lắc alpha trong hệ yaw-free [rad]
    "beta_psi",           # 3: Góc lắc beta trong hệ yaw-free [rad]
    "d_alpha_psi",        # 4: Vận tốc góc lắc d_alpha trong hệ yaw-free [rad/s]
    "d_beta_psi",         # 5: Vận tốc góc lắc d_beta trong hệ yaw-free [rad/s]
]


def load_physical_params_from_matlab(init_param_path: Path) -> QuadPhysicalParams:
    """
    Tự động trích xuất mq, Ixx, Iyy, Izz, lz, g từ file MATLAB để khớp Simulink.
    Lấy phép gán cuối cùng (đúng ngữ nghĩa thực thi MATLAB), không bắt buộc dấu ';'
    và cảnh báo rõ các tham số không tìm thấy phải dùng giá trị mặc định.
    """
    params = QuadPhysicalParams()
    if not init_param_path.is_file():
        print(f"[WARN] Không tìm thấy {init_param_path}, sử dụng tham số X500 mặc định.")
        return params

    txt = init_param_path.read_text(encoding="utf-8", errors="ignore")
    clean_lines = [line.split("%", 1)[0] for line in txt.splitlines()]
    clean_txt = "\n".join(clean_lines)

    num_pat = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    patterns = {
        "mq": rf"\bmq\s*=\s*{num_pat}\s*(?:;|$)",
        "Ixx": rf"\bIxx\s*=\s*{num_pat}\s*(?:;|$)",
        "Iyy": rf"\bIyy\s*=\s*{num_pat}\s*(?:;|$)",
        "Izz": rf"\bIzz\s*=\s*{num_pat}\s*(?:;|$)",
        "lz": rf"\b(?:lz|lz_off|l_z|hook_z|z_off)\s*=\s*{num_pat}\s*(?:;|$)",
        "g": rf"\bg\s*=\s*{num_pat}\s*(?:;|$)",
        "n_rotors": rf"\bn_rotors\s*=\s*{num_pat}\s*(?:;|$)",
        "b_coef": rf"\bb_coef\s*=\s*{num_pat}\s*(?:;|$)",
    }
    found = []
    missing = []
    for key, pat in patterns.items():
        matches = re.findall(pat, clean_txt, flags=re.MULTILINE)
        if matches:
            val = float(matches[-1])
            setattr(params, key, val)
            found.append(f"{key}={val}")
        else:
            missing.append(f"{key}={getattr(params, key)}")

    print(f"[INFO] Đã đồng bộ tham số từ {init_param_path.name}: {', '.join(found)}")
    if missing:
        print(
            f"[WARN] Không tìm thấy phép gán hằng số trong {init_param_path.name} cho: "
            f"{', '.join(missing)} -> đang dùng giá trị mặc định."
        )
    return params


def _sanitize_for_json(obj: Any) -> Any:
    """Chuyển đổi scalar/mảng NumPy và thay NaN/Inf bằng None để xuất JSON chuẩn RFC 8259."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


# ==============================================================================
# 2. PHÉP BIẾN ĐỔI HỆ TỌA ĐỘ & ĐỘNG HỌC THANH TREO (FRD / NED / YAW-FREE)
# ==============================================================================
def body_to_ned_rotation(
    roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray
) -> np.ndarray:
    """Ma trận quay R_B^I theo thứ tự ZYX Euler (Body FRD -> Inertial NED), shape (N, 3, 3)."""
    cphi, sphi = np.cos(roll), np.sin(roll)
    cth, sth = np.cos(pitch), np.sin(pitch)
    cpsi, spsi = np.cos(yaw), np.sin(yaw)

    R = np.empty((len(roll), 3, 3), dtype=np.float64)
    R[:, 0, 0] = cpsi * cth
    R[:, 0, 1] = cpsi * sth * sphi - spsi * cphi
    R[:, 0, 2] = cpsi * sth * cphi + spsi * sphi

    R[:, 1, 0] = spsi * cth
    R[:, 1, 1] = spsi * sth * sphi + cpsi * cphi
    R[:, 1, 2] = spsi * sth * cphi - cpsi * sphi

    R[:, 2, 0] = -sth
    R[:, 2, 1] = cth * sphi
    R[:, 2, 2] = cth * cphi
    return R


def rotate_ned_to_yaw_free(vec_I: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Xoay vector từ NED sang hệ bất biến Yaw (quay quanh trục Z góc -psi), shape (N, 3)."""
    cpsi, spsi = np.cos(yaw), np.sin(yaw)
    out = np.empty_like(vec_I, dtype=np.float64)
    out[:, 0] = cpsi * vec_I[:, 0] + spsi * vec_I[:, 1]
    out[:, 1] = -spsi * vec_I[:, 0] + cpsi * vec_I[:, 1]
    out[:, 2] = vec_I[:, 2]
    return out


def body_rates_to_euler_rates(
    roll: np.ndarray,
    pitch: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
) -> np.ndarray:
    """Chuyển vận tốc góc thân [p, q, r] sang đạo hàm góc Euler [dphi, dtheta, dpsi], shape (N, 3)."""
    sphi, cphi = np.sin(roll), np.cos(roll)
    cth = np.cos(pitch)
    # Bảo vệ chống chia cho 0 gần pitch = +-90 deg
    cth_safe = np.where(np.abs(cth) < 1e-4, np.where(cth >= 0, 1e-4, -1e-4), cth)
    tth = np.sin(pitch) / cth_safe

    dphi = p + (q * sphi + r * cphi) * tth
    dtheta = q * cphi - r * sphi
    dpsi = (q * sphi + r * cphi) / cth_safe
    return np.column_stack([dphi, dtheta, dpsi])


def unit_vec_and_rate_from_cardan(
    alpha: np.ndarray,
    beta: np.ndarray,
    d_alpha: np.ndarray,
    d_beta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính vector đơn vị hướng thanh treo e (từ điểm treo xuống tải) và đạo hàm de/dt
    từ góc Cardan (alpha, beta). Quy ước chuẩn FRD/NED:
        e = [cos(alpha)*sin(beta), -sin(alpha), cos(alpha)*cos(beta)]^T
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)

    e = np.column_stack([ca * sb, -sa, ca * cb])
    de = np.column_stack([
        -sa * sb * d_alpha + ca * cb * d_beta,
        -ca * d_alpha,
        -sa * cb * d_alpha - ca * sb * d_beta,
    ])
    return e, de


def cardan_from_unit_vec_and_rate(
    e: np.ndarray, de: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nghịch đảo từ vector đơn vị hướng thanh treo e và đạo hàm de sang (alpha, beta, d_alpha, d_beta)."""
    ex, ey, ez = e[:, 0], e[:, 1], e[:, 2]
    dex, dey, dez = de[:, 0], de[:, 1], de[:, 2]

    ey_clip = np.clip(ey, -0.999999, 0.999999)
    alpha = -np.arcsin(ey_clip)
    beta = np.arctan2(ex, ez)

    ca_safe = np.maximum(np.cos(alpha), 1e-4)
    denom_xz = np.maximum(ex * ex + ez * ez, 1e-6)

    d_alpha = -dey / ca_safe
    d_beta = (ez * dex - ex * dez) / denom_xz
    return alpha, beta, d_alpha, d_beta


# ==============================================================================
# 3. BỘ LỌC TÍN HIỆU AN TOÀN & TÁCH ĐOẠN HỢP LỆ VẬT LÝ
# ==============================================================================
def safe_savgol_derivative(
    arr: np.ndarray, dt: float, window_len: int, polyorder: int
) -> np.ndarray:
    """Đạo hàm bậc 1 bằng Savitzky-Golay (tự động điều chỉnh window_len nếu đoạn ngắn)."""
    n = arr.shape[0]
    win = min(window_len, n if n % 2 == 1 else n - 1)
    if win < polyorder + 2:
        return np.gradient(arr, dt, axis=0)
    return savgol_filter(
        arr, window_length=win, polyorder=polyorder, deriv=1, delta=dt, axis=0
    )


def apply_zero_phase_lpf(
    arr: np.ndarray, fs_hz: float, cutoff_hz: float, order: int = 4
) -> np.ndarray:
    """Lọc thông thấp Butterworth không lệch pha (sosfiltfilt)."""
    if cutoff_hz <= 0.0 or cutoff_hz >= 0.5 * fs_hz:
        return arr
    if arr.shape[0] < 3 * (order * 2 + 1):
        return arr
    sos = butter(order, cutoff_hz / (0.5 * fs_hz), btype="low", output="sos")
    return sosfiltfilt(sos, arr, axis=0)


def contiguous_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Trả về danh sách các khoảng [start, end) liên tiếp mà mask == True."""
    if mask.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def inspect_episode_stability(
    df: pd.DataFrame,
    params: QuadPhysicalParams,
    qc_cfg: PhysicsQCConfig,
    fs_hz: float,
) -> Dict[str, Any]:
    """Loại toàn bộ chuyến bay mất ổn định, bão hòa cơ cấu chấp hành, hoặc telemetry lỗi."""
    _ = params  # Giữ chữ ký hàm tương thích ngược với caller bên ngoài
    if df.empty:
        return {
            "accepted": False,
            "reasons": ["empty_csv"],
            "finite_fraction": 0.0,
            "max_attitude_rad": float("inf"),
            "saturation_fraction": 1.0,
            "max_angular_accel_rads2": 0.0,
            "max_position_error_m": None,
            "position_error_available": False,
        }

    reasons: List[str] = []
    numeric = df[REQUIRED_CSV_COLUMNS].to_numpy(dtype=np.float64)
    finite_rows = np.all(np.isfinite(numeric), axis=1)
    finite_fraction = float(np.mean(finite_rows)) if len(finite_rows) else 0.0
    if not np.all(finite_rows):
        reasons.append("nan_or_inf")

    roll = df["att_roll"].to_numpy(dtype=np.float64)
    pitch = df["att_pitch"].to_numpy(dtype=np.float64)
    finite_att = np.isfinite(roll) & np.isfinite(pitch)
    max_att = (
        float(np.max(np.maximum(np.abs(roll[finite_att]), np.abs(pitch[finite_att]))))
        if np.any(finite_att)
        else float("inf")
    )
    if max_att > qc_cfg.max_att_rad:
        reasons.append("attitude_limit")

    finite_cmd = finite_rows
    saturated = np.zeros(len(df), dtype=bool)
    if np.any(finite_cmd):
        tau_x = np.abs(df["tau_x"].to_numpy(dtype=np.float64))
        tau_y = np.abs(df["tau_y"].to_numpy(dtype=np.float64))
        tau_z = np.abs(df["tau_z"].to_numpy(dtype=np.float64))
        thrust = np.abs(df["u1N"].to_numpy(dtype=np.float64))
        ratio = qc_cfg.actuator_saturation_ratio
        saturated = (
            (tau_x >= ratio * qc_cfg.tau_cmd_limit_xy_nm)
            | (tau_y >= ratio * qc_cfg.tau_cmd_limit_xy_nm)
            | (tau_z >= ratio * qc_cfg.tau_cmd_limit_z_nm)
            | (thrust >= ratio * qc_cfg.thrust_limit_n)
        ) & finite_cmd
    saturation_fraction = float(np.mean(saturated[finite_cmd])) if np.any(finite_cmd) else 1.0
    if saturation_fraction > qc_cfg.episode_max_saturation_fraction:
        reasons.append("actuator_saturation")

    time_values = df["time"].to_numpy(dtype=np.float64)
    rates = df[["rate_p", "rate_q", "rate_r"]].to_numpy(dtype=np.float64)
    valid_rate = np.all(np.isfinite(rates), axis=1) & np.isfinite(time_values)
    max_angular_accel = 0.0
    if np.count_nonzero(valid_rate) >= 3:
        t = time_values[valid_rate]
        w = rates[valid_rate]
        if not np.all(np.diff(t) > 0):
            reasons.append("non_monotonic_time")
        else:
            w_filtered = apply_zero_phase_lpf(
                w, fs_hz=fs_hz, cutoff_hz=min(15.0, 0.2 * fs_hz), order=2
            )
            alpha_ddot = np.gradient(w_filtered, t, axis=0)
            max_angular_accel = float(np.max(np.abs(alpha_ddot)))
    if max_angular_accel > qc_cfg.max_angular_accel_rads2:
        reasons.append("angular_acceleration_spike")

    position_error_max = None
    position_error_available = False
    pos_pairs = (("pos_x", "sp_pos_x"), ("pos_y", "sp_pos_y"), ("pos_z", "sp_pos_z"))
    if all(actual in df.columns and desired in df.columns for actual, desired in pos_pairs):
        position_error_available = True
        position_error = np.column_stack(
            [
                df[actual].to_numpy(dtype=np.float64) - df[desired].to_numpy(dtype=np.float64)
                for actual, desired in pos_pairs
            ]
        )
        finite_error = np.all(np.isfinite(position_error), axis=1)
        if np.any(finite_error):
            position_error_max = float(
                np.max(np.linalg.norm(position_error[finite_error], axis=1))
            )
            if position_error_max > qc_cfg.max_position_error_m:
                reasons.append("position_error_diverged")

    return {
        "accepted": not reasons,
        "reasons": reasons,
        "finite_fraction": finite_fraction,
        "max_attitude_rad": max_att,
        "saturation_fraction": saturation_fraction,
        "max_angular_accel_rads2": max_angular_accel,
        "max_position_error_m": position_error_max,
        "position_error_available": position_error_available,
    }


def extract_clean_airborne_segments(
    df: pd.DataFrame,
    params: QuadPhysicalParams,
    win_cfg: WindowAndFilterConfig,
    qc_cfg: PhysicsQCConfig,
    min_valid_len: int,
    qc_counters: Dict[str, Any],
) -> List[pd.DataFrame]:
    """
    Tách các đoạn bay liên tục (chuẩn NED), hợp lệ về mặt vật lý và không có bước nhảy thời gian.
    Giữ lại lề đệm post_filter_trim ở 2 đầu để cắt SAU khi lọc/đạo hàm.
    """
    if df.empty:
        return []

    # 1. Kiểm tra hữu hạn (không NaN/Inf)
    vals = df[REQUIRED_CSV_COLUMNS].to_numpy(dtype=np.float64)
    finite_mask = np.all(np.isfinite(vals), axis=1)

    # 2. Chỉ giữ vùng bay trên không theo hệ NED (trục z hướng xuống -> độ cao = -pos_z).
    # Toàn bộ động học/động lực học phía sau đều theo chuẩn NED/FRD nên không đảo dấu ENU ngầm.
    alt = -df["pos_z"].to_numpy(dtype=np.float64)
    if np.any(finite_mask) and np.nanmedian(alt[finite_mask]) < 0.0:
        print(
            "[WARN] Phát hiện median(-pos_z) < 0 (nghi ngờ log ENU hoặc UAV dưới mặt đất). "
            "Bỏ qua file vì pipeline yêu cầu chuẩn NED/FRD."
        )
        return []

    true_l = np.maximum(df["true_l"].to_numpy(dtype=np.float64), 0.1)
    airborne_mask = alt > (true_l + win_cfg.ground_clearance_margin_m)

    # 3. Tầng 1 Physics Sanity Gate (loại bỏ khung hình crash/tumble/sát kỳ dị Cardan)
    roll = df["att_roll"].to_numpy(dtype=np.float64)
    pitch = df["att_pitch"].to_numpy(dtype=np.float64)
    p = df["rate_p"].to_numpy(dtype=np.float64)
    q = df["rate_q"].to_numpy(dtype=np.float64)
    r = df["rate_r"].to_numpy(dtype=np.float64)
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)
    acc_norm = np.linalg.norm(acc, axis=1)
    u1N = df["u1N"].to_numpy(dtype=np.float64)
    v_alpha = df["val_alpha"].to_numpy(dtype=np.float64)
    v_beta = df["val_beta"].to_numpy(dtype=np.float64)
    v_da = df["val_d_alpha"].to_numpy(dtype=np.float64)
    v_db = df["val_d_beta"].to_numpy(dtype=np.float64)

    att_ok = (np.abs(roll) <= qc_cfg.max_att_rad) & (np.abs(pitch) <= qc_cfg.max_att_rad)
    rate_ok = (
        (np.abs(p) <= qc_cfg.max_rate_rads)
        & (np.abs(q) <= qc_cfg.max_rate_rads)
        & (np.abs(r) <= qc_cfg.max_rate_rads)
    )
    acc_ok = acc_norm <= (qc_cfg.max_acc_g * params.g)
    u1_ok = u1N >= (qc_cfg.min_u1_ratio * params.mq * params.g)
    swing_ok = (
        (np.abs(v_alpha) <= qc_cfg.max_swing_rad)
        & (np.abs(v_beta) <= qc_cfg.max_swing_rad)
        & (np.abs(v_da) <= qc_cfg.max_dswing_rads)
        & (np.abs(v_db) <= qc_cfg.max_dswing_rads)
    )

    # Swing-sensor QC: a payload hanging from a UAV never has all four swing states exactly zero for >= 1 s, nor sits
    # motionless at a non-zero angle. Both signatures were found in the raw data (val_* logged as 0 for whole files;
    # payload resting at a fixed angle after landing) and make the labels inconsistent with the rod dynamics.
    sensor_ok = np.ones(len(df), dtype=bool)
    dead_bad = np.zeros(len(df), dtype=bool)
    frozen_bad = np.zeros(len(df), dtype=bool)
    if qc_cfg.enable_swing_sensor_qc:
        eps, reps = qc_cfg.swing_dead_eps, qc_cfg.swing_frozen_rate_eps
        dead = (np.abs(v_alpha) < eps) & (np.abs(v_beta) < eps) & (np.abs(v_da) < eps) & (np.abs(v_db) < eps)
        frozen = (
            (np.abs(v_da) < reps) & (np.abs(v_db) < reps)
            & (np.maximum(np.abs(v_alpha), np.abs(v_beta)) >= qc_cfg.swing_frozen_min_angle_rad)
        )
        for mask, min_s, bad in (
            (dead & finite_mask, qc_cfg.swing_dead_min_run_s, dead_bad),
            (frozen & finite_mask, qc_cfg.swing_frozen_min_run_s, frozen_bad),
        ):
            n_min = max(1, int(round(min_s * win_cfg.fs_hz)))
            for run_s, run_e in contiguous_true_runs(mask):
                if run_e - run_s >= n_min:
                    bad[run_s:run_e] = True
        sensor_ok = ~(dead_bad | frozen_bad)

    air_finite = finite_mask & airborne_mask
    qc_counters["dropped_frames_swing_dead"] = qc_counters.get("dropped_frames_swing_dead", 0) + int(np.sum(air_finite & u1_ok & dead_bad))
    qc_counters["dropped_frames_swing_frozen"] = qc_counters.get("dropped_frames_swing_frozen", 0) + int(np.sum(air_finite & u1_ok & frozen_bad & ~dead_bad))
    qc_counters["dropped_frames_att"] += int(np.sum(air_finite & ~att_ok))
    qc_counters["dropped_frames_rate"] += int(np.sum(air_finite & ~rate_ok))
    qc_counters["dropped_frames_acc"] += int(np.sum(air_finite & ~acc_ok))
    qc_counters["dropped_frames_u1"] += int(np.sum(air_finite & ~u1_ok))
    qc_counters["dropped_frames_swing"] += int(np.sum(air_finite & ~swing_ok))

    valid_mask = air_finite & att_ok & rate_ok & acc_ok & u1_ok & swing_ok & sensor_ok

    # 4. Ngắt đoạn tại bước nhảy thời gian bất thường
    time_arr = df["time"].to_numpy(dtype=np.float64)
    dt_nom = 1.0 / win_cfg.fs_hz
    dt_arr = np.diff(time_arr, prepend=time_arr[0] - dt_nom)
    dt_ok = (dt_arr > 0.2 * dt_nom) & (dt_arr < 2.5 * dt_nom)
    dt_ok[0] = True
    qc_counters["dropped_frames_dt_jump"] += int(np.sum(valid_mask & ~dt_ok))
    valid_mask = valid_mask & dt_ok

    # 5. Trích xuất các đoạn liên tiếp, cắt pre_trim_samples (giữ đủ lề cho post_filter_trim)
    segments: List[pd.DataFrame] = []
    min_raw_len = min_valid_len + 2 * win_cfg.post_filter_trim
    for s, e in contiguous_true_runs(valid_mask):
        s_trim = s + win_cfg.pre_trim_samples
        e_trim = e - win_cfg.pre_trim_samples
        if (e_trim - s_trim) >= min_raw_len:
            segments.append(df.iloc[s_trim:e_trim].reset_index(drop=True))
        else:
            qc_counters["dropped_short_segments_pre"] += 1

    return segments


# ==============================================================================
# 4. TÍNH ĐẶC TRƯNG ĐẦU VÀO (19 CH) & NHÃN VẬT LÝ (6 CH) + FILTER-THEN-TRIM
# ==============================================================================
def compute_ground_truth_compensation_torque(
    df_seg: pd.DataFrame,
    alpha_I: np.ndarray,
    beta_I: np.ndarray,
    d_alpha_I: np.ndarray,
    d_beta_I: np.ndarray,
    params: QuadPhysicalParams,
    win_cfg: WindowAndFilterConfig,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tính moment bù tải feedforward trong mô hình Euler-Lagrange đầy đủ.

    Trả về:
        - tau_comp: moment bù sau LPF zero-phase, shape (N, 3) [N.m]
        - tau_comp_unfiltered: moment bù trước LPF, shape (N, 3) [N.m]
        - physics_state: vector trạng thái [q, dq, ddq], shape (N, 24), float32
    """
    dt = 1.0 / win_cfg.fs_hz
    roll = df_seg["att_roll"].to_numpy(dtype=np.float64)
    pitch = df_seg["att_pitch"].to_numpy(dtype=np.float64)
    yaw = df_seg["att_yaw"].to_numpy(dtype=np.float64)
    p = df_seg["rate_p"].to_numpy(dtype=np.float64)
    q = df_seg["rate_q"].to_numpy(dtype=np.float64)
    r = df_seg["rate_r"].to_numpy(dtype=np.float64)

    pos = df_seg[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float64)
    vel = df_seg[["vel_x", "vel_y", "vel_z"]].to_numpy(dtype=np.float64)
    acc = df_seg[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)

    euler = np.column_stack([roll, pitch, yaw])
    d_euler = body_rates_to_euler_rates(roll, pitch, p, q, r)
    dd_euler = safe_savgol_derivative(d_euler, dt, win_cfg.savgol_win, win_cfg.savgol_poly)

    swing = np.column_stack([alpha_I, beta_I])
    d_swing = np.column_stack([d_alpha_I, d_beta_I])
    dd_swing = safe_savgol_derivative(d_swing, dt, win_cfg.savgol_win, win_cfg.savgol_poly)

    # Vector tọa độ suy rộng q = [x, y, z, phi, theta, psi, alpha, beta] (N, 8)
    q_np = np.concatenate([pos, euler, swing], axis=1)
    dq_np = np.concatenate([vel, d_euler, d_swing], axis=1)
    ddq_np = np.concatenate([acc, dd_euler, dd_swing], axis=1)

    true_mp = df_seg["true_mp"].to_numpy(dtype=np.float64)
    true_l = df_seg["true_l"].to_numpy(dtype=np.float64)
    true_lx = df_seg["true_lx"].to_numpy(dtype=np.float64)
    true_ly = df_seg["true_ly"].to_numpy(dtype=np.float64)

    with torch.no_grad():
        q_t = torch.tensor(q_np, dtype=torch.float64, device=device)
        dq_t = torch.tensor(dq_np, dtype=torch.float64, device=device)
        ddq_t = torch.tensor(ddq_np, dtype=torch.float64, device=device)

        mp_t = torch.tensor(true_mp, dtype=torch.float64, device=device)
        l_t = torch.tensor(true_l, dtype=torch.float64, device=device)
        lx_t = torch.tensor(true_lx, dtype=torch.float64, device=device)
        ly_t = torch.tensor(true_ly, dtype=torch.float64, device=device)

        in3_full = torch.empty((len(q_np), 10), dtype=torch.float64, device=device)
        in3_full[:, 0] = params.mq
        in3_full[:, 1] = mp_t
        in3_full[:, 2] = lx_t
        in3_full[:, 3] = ly_t
        in3_full[:, 4] = params.lz
        in3_full[:, 5] = l_t
        in3_full[:, 6] = params.g
        in3_full[:, 7] = params.Ixx
        in3_full[:, 8] = params.Iyy
        in3_full[:, 9] = params.Izz

        M_full, C_full, G_full, B_full = quad_payload_dynamics(q_t, dq_t, in3_full)
        Q_full = (
            torch.bmm(M_full, ddq_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(C_full, dq_t.unsqueeze(-1)).squeeze(-1)
            + G_full
        )

        if win_cfg.tau_mode == "residual":
            in3_nom = in3_full.clone()
            in3_nom[:, 1] = params.mp_nom
            in3_nom[:, 2] = params.lx_nom
            in3_nom[:, 3] = params.ly_nom
            M_nom, C_nom, G_nom, _ = quad_payload_dynamics(q_t, dq_t, in3_nom)
            Q_nom = (
                torch.bmm(M_nom, ddq_t.unsqueeze(-1)).squeeze(-1)
                + torch.bmm(C_nom, dq_t.unsqueeze(-1)).squeeze(-1)
                + G_nom
            )
            delta_Q_eta = Q_full[:, 3:6] - Q_nom[:, 3:6]
        else:
            delta_Q_eta = Q_full[:, 3:6]

        W_T = B_full[:, 3:6, 1:4]
        tau_comp_t = torch.linalg.solve(W_T, delta_Q_eta.unsqueeze(-1)).squeeze(-1)

    tau_comp_unfiltered = tau_comp_t.cpu().numpy()
    physics_state = np.concatenate([q_np, dq_np, ddq_np], axis=1).astype(np.float32)

    # Lọc thông thấp zero-phase TRƯỚC khi cắt lề post_filter_trim
    tau_comp = apply_zero_phase_lpf(
        tau_comp_unfiltered, fs_hz=win_cfg.fs_hz, cutoff_hz=win_cfg.tau_lpf_hz, order=4
    )
    return tau_comp, tau_comp_unfiltered, physics_state


def rotor_drag_coefficient(u1N: np.ndarray, params: QuadPhysicalParams) -> np.ndarray:
    """c_d(u1) [N/(m/s)] = n * rotor_drag_coeff * omega with omega = sqrt(u1 / (n * b_coef)); 0 when drag_mode == "off"."""
    if params.drag_mode == "off":
        return np.zeros_like(np.asarray(u1N, dtype=np.float64))
    omega = np.sqrt(np.maximum(np.asarray(u1N, dtype=np.float64), 0.0) / (params.n_rotors * params.b_coef))
    return params.n_rotors * params.rotor_drag_coeff * omega


def process_single_segment(
    df_seg: pd.DataFrame,
    params: QuadPhysicalParams,
    win_cfg: WindowAndFilterConfig,
    qc_cfg: PhysicsQCConfig,
    min_valid_len: int,
    device: torch.device,
    qc_counters: Dict[str, Any],
    use_velocity_features: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]]:
    """
    Chuyển 1 đoạn bay thành danh sách các tuple sạch (X_raw, Y_raw, taut_mask,
    physics_state, tau_comp_raw, seg_params) đã qua:
      - Tính toán 19 input features & 6 targets (mô hình thanh treo thẳng cứng)
      - Filter-then-Trim (cắt post_filter_trim ở cả 2 đầu sau lọc/đạo hàm)
      - Tầng 2 Target Sanity Gate (loại bỏ đỉnh moment/d_swing phi vật lý còn sót)
    """
    roll = df_seg["att_roll"].to_numpy(dtype=np.float64)
    pitch = df_seg["att_pitch"].to_numpy(dtype=np.float64)
    yaw = df_seg["att_yaw"].to_numpy(dtype=np.float64)
    p = df_seg["rate_p"].to_numpy(dtype=np.float64)
    q = df_seg["rate_q"].to_numpy(dtype=np.float64)
    r = df_seg["rate_r"].to_numpy(dtype=np.float64)
    acc_I = df_seg[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)
    u1N = df_seg["u1N"].to_numpy(dtype=np.float64)

    R_BI = body_to_ned_rotation(roll, pitch, yaw)

    # 1. Chuyển trạng thái thanh treo (Body FRD -> Inertial NED -> Yaw-free psi)
    # Đã kiểm chứng chéo với dynamics_torch.py: val_alpha/val_beta nằm trong hệ Body FRD.
    v_alpha = df_seg["val_alpha"].to_numpy(dtype=np.float64)
    v_beta = df_seg["val_beta"].to_numpy(dtype=np.float64)
    v_da = df_seg["val_d_alpha"].to_numpy(dtype=np.float64)
    v_db = df_seg["val_d_beta"].to_numpy(dtype=np.float64)

    e_B, de_B = unit_vec_and_rate_from_cardan(v_alpha, v_beta, v_da, v_db)
    omega_B = np.column_stack([p, q, r])
    de_I_in_B = de_B + np.cross(omega_B, e_B)

    e_I = np.einsum("nij,nj->ni", R_BI, e_B)
    de_I = np.einsum("nij,nj->ni", R_BI, de_I_in_B)
    alpha_I, beta_I, d_alpha_I, d_beta_I = cardan_from_unit_vec_and_rate(e_I, de_I)

    # Chuyển hướng thanh treo sang hệ bất biến Yaw (quay ngược -psi quanh trục Z)
    d_euler = body_rates_to_euler_rates(roll, pitch, p, q, r)
    dpsi = d_euler[:, 2]
    e_psi = rotate_ned_to_yaw_free(e_I, yaw)
    omega_psi_z = np.column_stack([np.zeros_like(dpsi), np.zeros_like(dpsi), dpsi])
    de_psi = rotate_ned_to_yaw_free(de_I, yaw) - np.cross(omega_psi_z, e_psi)
    alpha_psi, beta_psi, d_alpha_psi, d_beta_psi = cardan_from_unit_vec_and_rate(e_psi, de_psi)

    # 2. Tính 19 đặc trưng đầu vào X_raw (giữ nguyên tín hiệu nhân quả, không qua SavGol/LPF)
    acc_psi = rotate_ned_to_yaw_free(acc_I, yaw)
    acc_psi_x_norm = acc_psi[:, 0] / params.g
    acc_psi_y_norm = acc_psi[:, 1] / params.g

    # Lực dọc thanh treo ảo trong NED: T_I = mq * (a_I - g_I) + u1 * R_BI @ e_3
    g_vec = np.array([0.0, 0.0, params.g], dtype=np.float64)
    thrust_dir_I = R_BI[:, :, 2]  # Cột 3 của R_BI (hướng +z_B trong NED)
    T_I = params.mq * (acc_I - g_vec[None, :]) + u1N[:, None] * thrust_dir_I
    T_psi_raw = rotate_ned_to_yaw_free(T_I, yaw)
    mg_q = params.mq * params.g

    # v3: rotor-drag correction. The measured T_psi contains -c_d v (see module docstring); add it back so that
    # T_psi_corr = mp g swing (+ inertial terms) is the rod tension alone.
    vel_I = df_seg[["vel_x", "vel_y", "vel_z"]].to_numpy(dtype=np.float64)
    v_psi = rotate_ned_to_yaw_free(vel_I, yaw)
    c_d = rotor_drag_coefficient(u1N, params)
    T_psi = T_psi_raw.copy()
    T_psi[:, 0] += c_d * v_psi[:, 0]
    T_psi[:, 1] += c_d * v_psi[:, 1]

    # drag validation accumulators (quasi-static rows, RAW tension): r = T_meas - mp g * rod-direction prediction
    fit = qc_counters.setdefault("drag_fit", {"n": 0, "svv": 0.0, "srv": 0.0, "srr": 0.0, "sTT": 0.0,
                                              "scv": 0.0})
    mp_seg = df_seg["true_mp"].to_numpy(dtype=np.float64)
    g_acc = rotate_ned_to_yaw_free(acc_I, yaw)
    speed_xy = np.hypot(v_psi[:, 0], v_psi[:, 1])
    qs = (
        (np.abs(v_da) < DRAG_QS_MAX_RATE_RADS) & (np.abs(v_db) < DRAG_QS_MAX_RATE_RADS)
        & (np.hypot(g_acc[:, 0], g_acc[:, 1]) < DRAG_QS_MAX_ACC_MS2) & (speed_xy > DRAG_QS_MIN_SPEED_MS)
        & (mp_seg > 0.05) & np.isfinite(T_psi_raw).all(axis=1)
    )
    if np.any(qs):
        tx_pred = mp_seg * params.g * np.cos(alpha_psi) * np.sin(beta_psi)
        ty_pred = -mp_seg * params.g * np.sin(alpha_psi)
        rx = (T_psi_raw[:, 0] - tx_pred)[qs]
        ry = (T_psi_raw[:, 1] - ty_pred)[qs]
        vx, vy = v_psi[qs, 0], v_psi[qs, 1]
        fit["n"] += int(qs.sum())
        fit["svv"] += float(np.sum(vx * vx + vy * vy))
        fit["srv"] += float(np.sum(rx * vx + ry * vy))
        fit["srr"] += float(np.sum(rx * rx + ry * ry))
        fit["sTT"] += float(np.sum(tx_pred ** 2 + ty_pred ** 2))
        fit["scv"] += float(np.sum(c_d[qs] * (vx * vx + vy * vy)))

    T_psi_x_norm = T_psi[:, 0] / mg_q
    T_psi_y_norm = T_psi[:, 1] / mg_q
    T_psi_z_norm = T_psi[:, 2] / mg_q

    T_z_safe = np.maximum(T_psi_z_norm, qc_cfg.t_z_min_norm)
    e_tilde_psi_x = np.clip(T_psi_x_norm / T_z_safe, -qc_cfg.e_tilde_clip, qc_cfg.e_tilde_clip)
    e_tilde_psi_y = np.clip(T_psi_y_norm / T_z_safe, -qc_cfg.e_tilde_clip, qc_cfg.e_tilde_clip)

    true_mp_arr = df_seg["true_mp"].to_numpy(dtype=np.float64)
    true_l_arr = df_seg["true_l"].to_numpy(dtype=np.float64)
    true_lx_arr = df_seg["true_lx"].to_numpy(dtype=np.float64)
    true_ly_arr = df_seg["true_ly"].to_numpy(dtype=np.float64)

    feature_cols = [
        acc_psi_x_norm,
        acc_psi_y_norm,
        T_psi_x_norm,
        T_psi_y_norm,
        T_psi_z_norm,
        e_tilde_psi_x,
        e_tilde_psi_y,
        roll,
        pitch,
        p,
        q,
        r,
        df_seg["sp_roll"].to_numpy(dtype=np.float64),
        df_seg["sp_pitch"].to_numpy(dtype=np.float64),
        u1N / mg_q,
        df_seg["tau_x"].to_numpy(dtype=np.float64) / params.tau_ref_xy,
        df_seg["tau_y"].to_numpy(dtype=np.float64) / params.tau_ref_xy,
        df_seg["mp_hat"].to_numpy(dtype=np.float64) / params.mq,
        true_l_arr / params.L_ref,
    ]
    if use_velocity_features:
        feature_cols += [v_psi[:, 0], v_psi[:, 1]]
    X_raw = np.column_stack(feature_cols)
    speed_col = np.hypot(v_psi[:, 0], v_psi[:, 1])

    # 3. Tính 6 target: 2 torque bù roll/pitch và 4 trạng thái tải yaw-free
    tau_comp, tau_comp_raw, physics_state = compute_ground_truth_compensation_torque(
        df_seg, alpha_I, beta_I, d_alpha_I, d_beta_I, params, win_cfg, device
    )
    Y_raw = np.column_stack([
        tau_comp[:, 0],
        tau_comp[:, 1],
        alpha_psi,
        beta_psi,
        d_alpha_psi,
        d_beta_psi,
    ])
    tau_comp_raw = tau_comp_raw[:, :2]

    # 4. FILTER-THEN-TRIM: Cắt bỏ lề quá độ SavGol & Butterworth LPF ở cả 2 đầu
    trim = win_cfg.post_filter_trim
    if trim > 0:
        if X_raw.shape[0] <= 2 * trim:
            return []
        X_raw = X_raw[trim:-trim]
        Y_raw = Y_raw[trim:-trim]
        tau_comp_raw = tau_comp_raw[trim:-trim]
        physics_state = physics_state[trim:-trim]
        true_mp_arr = true_mp_arr[trim:-trim]
        true_l_arr = true_l_arr[trim:-trim]
        true_lx_arr = true_lx_arr[trim:-trim]
        true_ly_arr = true_ly_arr[trim:-trim]
        speed_col = speed_col[trim:-trim]

    # Thanh treo thẳng cứng: mask luôn True (giữ trường taut_mask tương thích schema NPZ v3.0)
    taut_mask = np.ones(X_raw.shape[0], dtype=np.bool_)

    # 5. Tầng 2 Target Sanity Gate: loại bỏ khung hình moment/d_swing phi vật lý còn sót
    finite_xy = np.all(np.isfinite(X_raw), axis=1) & np.all(np.isfinite(Y_raw), axis=1)
    tau_ok = (
        (np.abs(Y_raw[:, 0]) <= qc_cfg.max_tau_comp_xy)
        & (np.abs(Y_raw[:, 1]) <= qc_cfg.max_tau_comp_xy)
    )
    psi_swing_ok = (
        (np.abs(Y_raw[:, 2]) <= qc_cfg.max_swing_rad)
        & (np.abs(Y_raw[:, 3]) <= qc_cfg.max_swing_rad)
        & (np.abs(Y_raw[:, 4]) <= qc_cfg.max_dswing_rads)
        & (np.abs(Y_raw[:, 5]) <= qc_cfg.max_dswing_rads)
    )

    qc_counters["dropped_frames_tau_outlier"] += int(np.sum(finite_xy & ~tau_ok))
    qc_counters["dropped_frames_psi_swing"] += int(np.sum(finite_xy & ~psi_swing_ok))

    good_mask = finite_xy & tau_ok & psi_swing_ok

    clean_pairs: List[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]
    ] = []
    for s, e in contiguous_true_runs(good_mask):
        if (e - s) >= min_valid_len:
            seg_params = {
                "true_mp": float(np.median(true_mp_arr[s:e])),
                "true_l": float(np.median(true_l_arr[s:e])),
                "true_lx": float(np.median(true_lx_arr[s:e])),
                "true_ly": float(np.median(true_ly_arr[s:e])),
                "max_abs_lx": float(np.max(np.abs(true_lx_arr[s:e]))),
                "max_abs_ly": float(np.max(np.abs(true_ly_arr[s:e]))),
                "speed_p95_ms": float(np.percentile(speed_col[s:e], 95.0)),
                "speed_max_ms": float(np.max(speed_col[s:e])),
            }
            clean_pairs.append(
                (
                    X_raw[s:e],
                    Y_raw[s:e],
                    taut_mask[s:e],
                    physics_state[s:e],
                    tau_comp_raw[s:e],
                    seg_params,
                )
            )
        else:
            qc_counters["dropped_short_segments_post"] += 1

    return clean_pairs


# ==============================================================================
# 5. CHIA TẬP KHÔNG RÒ RỈ (GROUP SPLIT) & CHUẨN HÓA AN TOÀN (ROBUST + CLIP)
# ==============================================================================
def split_episodes_by_source_file(
    episodes_meta: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    stratify_mass: bool = True,
    holdout_fast_quantile: float = 0.0,
) -> Tuple[List[int], List[int], List[int]]:
    """Chia tập xác định theo file nguồn gốc và phân tầng cân bằng tham số vật lý."""
    if not episodes_meta:
        raise ValueError("episodes_meta is empty.")
    if (
        not np.isfinite(val_ratio)
        or not np.isfinite(test_ratio)
        or val_ratio < 0.0
        or test_ratio < 0.0
        or val_ratio + test_ratio >= 1.0
    ):
        raise ValueError(
            f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}. "
            "Require non-negative finite ratios and val_ratio + test_ratio < 1."
        )

    rng = np.random.default_rng(seed)
    file_to_ep_ids: Dict[str, List[int]] = {}
    file_meta: Dict[str, Dict[str, Any]] = {}
    seen_episode_ids = set()
    for ep in episodes_meta:
        episode_id = int(ep["episode_id"])
        if episode_id in seen_episode_ids:
            raise ValueError(f"Duplicate episode_id in metadata: {episode_id}")
        seen_episode_ids.add(episode_id)
        source_file = str(ep["source_file"]).replace("\\", "/")
        file_to_ep_ids.setdefault(source_file, []).append(episode_id)
        file_meta.setdefault(source_file, ep)

    mp_values = [
        float(meta["true_mp"])
        for meta in file_meta.values()
        if "true_mp" in meta and np.isfinite(float(meta["true_mp"]))
    ]
    mp_median = float(np.median(mp_values)) if stratify_mass and mp_values else None

    # v3: speed strata (terciles of the per-episode p95 horizontal speed) and optional fast hold-out (extrapolation test)
    file_speed: Dict[str, float] = {}
    for source_file in file_meta:
        speeds = [float(ep.get("speed_p95_ms", 0.0)) for ep in episodes_meta
                  if str(ep["source_file"]).replace("\\", "/") == source_file]
        file_speed[source_file] = float(max(speeds)) if speeds else 0.0
    speed_vals = np.array(list(file_speed.values()), dtype=np.float64)
    speed_edges = (np.quantile(speed_vals, np.linspace(0.0, 1.0, SPEED_BIN_COUNT + 1)[1:-1])
                   if speed_vals.size >= SPEED_BIN_COUNT else np.array([]))
    holdout_files: List[str] = []
    if holdout_fast_quantile > 0.0:
        thr = float(np.quantile(speed_vals, 1.0 - holdout_fast_quantile))
        holdout_files = sorted(f for f, v in file_speed.items() if v > thr)
        print(f"[SPLIT] fast hold-out: {len(holdout_files)} files with p95 speed > {thr:.2f} m/s go to TEST only")

    strata: Dict[Tuple[int, int, int, int, int], List[str]] = {}
    for source_file, meta in file_meta.items():
        if source_file in holdout_files:
            continue
        trajectory = int(meta.get("trajectory_type", 0))
        rod_length = float(meta["true_l"])
        length_bin = 0 if rod_length < 1.0 else (1 if rod_length < 1.5 else (2 if rod_length < 2.0 else 3))
        speed_bin = int(np.searchsorted(speed_edges, file_speed[source_file])) if speed_edges.size else 0
        offset = float(np.hypot(meta["true_lx"], meta["true_ly"]))
        offset_bin = int(offset > 1e-4)
        if mp_median is not None and "true_mp" in meta:
            mp_bin = int(float(meta["true_mp"]) >= mp_median)
        else:
            mp_bin = 0
        strata.setdefault((trajectory, length_bin, offset_bin, mp_bin, speed_bin), []).append(source_file)

    split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": list(holdout_files)}
    singleton_pool: List[str] = []
    err_test = 0.0
    err_val = 0.0

    def _assign_group(files: List[str]) -> None:
        nonlocal err_test, err_val
        files_copy = sorted(files)
        rng.shuffle(files_copy)
        n_files = len(files_copy)
        raw_test = n_files * test_ratio + err_test
        n_test = int(np.floor(raw_test + 0.5)) if test_ratio > 0.0 else 0
        n_test = max(0, min(n_test, n_files - 1))
        raw_val = n_files * val_ratio + err_val
        n_val = int(np.floor(raw_val + 0.5)) if val_ratio > 0.0 else 0
        n_val = max(0, min(n_val, n_files - n_test - 1))
        err_test = raw_test - n_test
        err_val = raw_val - n_val

        n_train = n_files - n_val - n_test
        split_files["train"].extend(files_copy[:n_train])
        split_files["val"].extend(files_copy[n_train : n_train + n_val])
        split_files["test"].extend(files_copy[n_files - n_test :] if n_test else [])

    for key in sorted(strata):
        if len(strata[key]) == 1:
            singleton_pool.extend(strata[key])
        else:
            _assign_group(strata[key])

    # Gom các tầng đơn lẻ vào một nhóm dự phòng để tránh thiếu mẫu val/test
    if len(singleton_pool) == 1:
        split_files["train"].extend(singleton_pool)
    elif len(singleton_pool) > 1:
        _assign_group(singleton_pool)

    train_ids = sorted(ep_id for f in split_files["train"] for ep_id in file_to_ep_ids[f])
    val_ids = sorted(ep_id for f in split_files["val"] for ep_id in file_to_ep_ids[f])
    test_ids = sorted(ep_id for f in split_files["test"] for ep_id in file_to_ep_ids[f])
    split_sets = [set(train_ids), set(val_ids), set(test_ids)]
    if (
        split_sets[0] & split_sets[1]
        or split_sets[0] & split_sets[2]
        or split_sets[1] & split_sets[2]
    ):
        raise RuntimeError("Data leakage detected: episode IDs overlap across splits.")
    file_sets = [set(split_files[name]) for name in ("train", "val", "test")]
    if file_sets[0] & file_sets[1] or file_sets[0] & file_sets[2] or file_sets[1] & file_sets[2]:
        raise RuntimeError("Data leakage detected: source files overlap across splits.")
    if not train_ids:
        raise RuntimeError("Train split is empty after stratification.")
    return train_ids, val_ids, test_ids


def compute_train_stats(
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    train_ids: List[int],
    win_cfg: WindowAndFilterConfig,
    qc_cfg: PhysicsQCConfig,
    id_to_idx: Optional[Dict[int, int]] = None,
    zero_mean_targets: bool = False,
    sparse_active_std_channels: Optional[Tuple[int, ...]] = None,
) -> Dict[str, np.ndarray]:
    """Tính thống kê chuẩn hóa chỉ trên tập train theo từng cột ở độ chính xác float64."""
    if not train_ids:
        raise ValueError("train_ids is empty; cannot compute normalization statistics.")
    if len(X_list) != len(Y_list):
        raise ValueError(f"Mismatched X_list ({len(X_list)}) and Y_list ({len(Y_list)}) lengths.")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Duplicate episode IDs detected in train_ids.")

    if id_to_idx is None:
        indices = list(train_ids)
    else:
        missing_ids = [episode_id for episode_id in train_ids if episode_id not in id_to_idx]
        if missing_ids:
            raise KeyError(f"train_ids missing from id_to_idx: {missing_ids[:10]}")
        indices = [int(id_to_idx[episode_id]) for episode_id in train_ids]

    if len(set(indices)) != len(indices):
        raise ValueError("Multiple train episode IDs map to the same list index.")
    for idx in indices:
        if idx < 0 or idx >= len(X_list):
            raise IndexError(f"Train index {idx} out of range for {len(X_list)} episodes.")

    first_x = np.asarray(X_list[indices[0]])
    first_y = np.asarray(Y_list[indices[0]])
    if first_x.ndim != 2 or first_y.ndim != 2:
        raise ValueError("Each episode X and Y must be a 2D array.")
    d_x, d_y = first_x.shape[1], first_y.shape[1]
    if d_x == 0 or d_y == 0:
        raise ValueError("Training X and Y must each have at least one channel.")
    if not np.isfinite(qc_cfg.x_std_floor) or qc_cfg.x_std_floor <= 0.0:
        raise ValueError(f"x_std_floor must be positive and finite, got {qc_cfg.x_std_floor}.")
    y_std_floor = float(getattr(qc_cfg, "y_std_floor", 1e-3))
    if not np.isfinite(y_std_floor) or y_std_floor <= 0.0:
        raise ValueError(f"y_std_floor must be positive and finite, got {y_std_floor}.")

    total_steps = 0
    for idx in indices:
        x_ep = np.asarray(X_list[idx])
        y_ep = np.asarray(Y_list[idx])
        if x_ep.ndim != 2 or x_ep.shape[1] != d_x:
            raise ValueError(f"Episode {idx} X shape {x_ep.shape} is incompatible with (*, {d_x}).")
        if y_ep.ndim != 2 or y_ep.shape[1] != d_y:
            raise ValueError(f"Episode {idx} Y shape {y_ep.shape} is incompatible with (*, {d_y}).")
        if len(x_ep) != len(y_ep):
            raise ValueError(
                f"Episode {idx} has mismatched X/Y lengths: {len(x_ep)} != {len(y_ep)}."
            )
        total_steps += len(x_ep)
    if total_steps == 0:
        raise ValueError("Total train timesteps is zero.")

    column_buffer = np.empty(total_steps, dtype=np.float64)
    x_mean = np.empty(d_x, dtype=np.float64)
    x_std_raw = np.empty(d_x, dtype=np.float64)
    for col in range(d_x):
        pos = 0
        for idx in indices:
            values = np.asarray(X_list[idx])[:, col]
            count = len(values)
            column_buffer[pos : pos + count] = values
            pos += count
        if not np.isfinite(column_buffer).all():
            raise ValueError(f"Non-finite values detected in training X channel {col}.")
        stat_values = column_buffer
        if win_cfg.robust_stats:
            lo, hi = np.percentile(column_buffer, [0.1, 99.9])
            stat_values = np.clip(column_buffer, lo, hi)
        x_mean[col] = np.mean(stat_values, dtype=np.float64)
        x_std_raw[col] = np.std(stat_values, dtype=np.float64)
    x_std = np.maximum(x_std_raw, float(qc_cfg.x_std_floor))

    y_mean = np.empty(d_y, dtype=np.float64)
    y_std_raw = np.empty(d_y, dtype=np.float64)
    y_std_active = np.empty(d_y, dtype=np.float64)
    y_centered_abs_max = np.empty(d_y, dtype=np.float64)
    for col in range(d_y):
        pos = 0
        for idx in indices:
            values = np.asarray(Y_list[idx])[:, col]
            count = len(values)
            column_buffer[pos : pos + count] = values
            pos += count
        if not np.isfinite(column_buffer).all():
            raise ValueError(f"Non-finite values detected in training Y channel {col}.")
        y_mean[col] = 0.0 if zero_mean_targets else np.mean(column_buffer, dtype=np.float64)
        y_std_raw[col] = np.std(column_buffer, dtype=np.float64)
        y_centered_abs_max[col] = np.max(np.abs(column_buffer - y_mean[col]))
        active = np.abs(column_buffer) > float(qc_cfg.dead_target_std_eps)
        y_std_active[col] = (
            np.std(column_buffer[active], dtype=np.float64) if np.any(active) else 0.0
        )

    active_target_mask = (y_std_raw >= float(qc_cfg.dead_target_std_eps)).astype(np.int32)
    y_std_base = y_std_raw.copy()
    if sparse_active_std_channels:
        for channel in sparse_active_std_channels:
            if channel < 0 or channel >= d_y:
                raise IndexError(
                    f"Sparse active std channel {channel} outside Y dimension {d_y}."
                )
            if y_std_active[channel] >= float(qc_cfg.dead_target_std_eps):
                y_std_base[channel] = y_std_active[channel]
    y_std_safe = np.where(
        active_target_mask == 1,
        np.maximum(y_std_base, y_std_floor),
        float(qc_cfg.dead_target_std_fallback),
    )

    return {
        "x_mean": x_mean,
        "x_std": x_std,
        "x_std_raw": x_std_raw,
        "y_mean": y_mean,
        "y_std": y_std_safe,
        "y_std_raw": y_std_raw,
        "y_std_active": y_std_active,
        "y_max_abs_z": y_centered_abs_max / np.maximum(y_std_safe, 1e-12),
        "active_target_mask": active_target_mask,
    }


def compute_split_balance(
    episodes_meta: List[Dict[str, Any]],
    split_ids: Dict[str, List[int]],
) -> Dict[str, Dict[str, Any]]:
    """Tóm tắt cân bằng số file nguồn và phân bố tham số vật lý trên từng tập."""
    by_id = {int(ep["episode_id"]): ep for ep in episodes_meta}
    result: Dict[str, Dict[str, Any]] = {}
    for split_name, episode_ids in split_ids.items():
        episodes = [by_id[episode_id] for episode_id in episode_ids]
        summary: Dict[str, Any] = {
            "file_count": len({str(ep["source_file"]).replace("\\", "/") for ep in episodes}),
            "episode_count": len(episodes),
            "total_steps": int(sum(int(ep["num_steps"]) for ep in episodes)),
            "distributions": {},
        }
        measurements = {
            "true_mp": [float(ep["true_mp"]) for ep in episodes],
            "true_l": [float(ep["true_l"]) for ep in episodes],
            "offset": [float(np.hypot(ep["true_lx"], ep["true_ly"])) for ep in episodes],
            "trajectory_type": [float(ep.get("trajectory_type", 0)) for ep in episodes],
            "speed_p95_ms": [float(ep.get("speed_p95_ms", 0.0)) for ep in episodes],
        }
        for name, values in measurements.items():
            summary["distributions"][name] = (
                {
                    "min": float(np.min(values)),
                    "median": float(np.median(values)),
                    "max": float(np.max(values)),
                }
                if values
                else {"min": None, "median": None, "max": None}
            )
        result[split_name] = summary
    return result


def normalize_and_clip_x(
    X_raw: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    x_clip: float,
    x_clip_mode: str,
    soft_clip_knee_ratio: float = 0.7,
    return_per_channel: bool = False,
) -> Union[Tuple[np.ndarray, int], Tuple[np.ndarray, int, np.ndarray]]:
    """Chuẩn hóa Z-score đầu vào và chặn biên theo chế độ hard, tanh hoặc soft_tanh."""
    if X_raw.ndim != 2:
        raise ValueError(f"Expected X_raw with shape (T, D), got {X_raw.shape}.")
    x_mean = np.asarray(x_mean, dtype=np.float64)
    x_std = np.asarray(x_std, dtype=np.float64)
    if (
        x_mean.ndim != 1
        or x_std.ndim != 1
        or x_mean.shape != x_std.shape
        or X_raw.shape[1] != len(x_mean)
    ):
        raise ValueError(
            f"Feature dimensions mismatch: X={X_raw.shape}, mean={x_mean.shape}, std={x_std.shape}."
        )
    if not np.isfinite(x_mean).all() or not np.isfinite(x_std).all() or np.any(x_std <= 0.0):
        raise ValueError("x_mean/x_std must be finite and all x_std values must be positive.")
    if x_clip_mode not in VALID_X_CLIP_MODES:
        raise ValueError(f"Unknown x_clip_mode='{x_clip_mode}'; expected {VALID_X_CLIP_MODES}.")
    if x_clip_mode == "soft_tanh" and not 0.0 < soft_clip_knee_ratio < 1.0:
        raise ValueError(
            f"soft_clip_knee_ratio must be in (0, 1), got {soft_clip_knee_ratio}."
        )
    if not np.isfinite(x_clip) or x_clip < 0.0:
        raise ValueError(f"x_clip must be finite and non-negative, got {x_clip}.")
    if not np.isfinite(X_raw).all():
        raise ValueError("X_raw contains NaN or Inf.")

    X_norm = (np.asarray(X_raw, dtype=np.float64) - x_mean[None, :]) / x_std[None, :]
    clipped_per_channel = np.zeros(X_raw.shape[1], dtype=np.int64)
    if x_clip > 0.0:
        if x_clip_mode == "soft_tanh":
            knee = x_clip * soft_clip_knee_ratio
            excess = np.abs(X_norm) - knee
            altered = excess > 0.0
            clipped_per_channel = np.sum(altered, axis=0, dtype=np.int64)
            if np.any(altered):
                margin = x_clip - knee
                compressed = knee + margin * np.tanh(excess[altered] / margin)
                X_norm[altered] = np.sign(X_norm[altered]) * compressed
        elif x_clip_mode == "tanh":
            clipped_per_channel = np.sum(np.abs(X_norm) > x_clip, axis=0, dtype=np.int64)
            X_norm = x_clip * np.tanh(X_norm / x_clip)
        else:
            clipped_per_channel = np.sum(np.abs(X_norm) > x_clip, axis=0, dtype=np.int64)
            X_norm = np.clip(X_norm, -x_clip, x_clip)

    clipped_count = int(np.sum(clipped_per_channel))
    X_out = X_norm.astype(np.float32)
    if return_per_channel:
        return X_out, clipped_count, clipped_per_channel
    return X_out, clipped_count


# ==============================================================================
# 6. PIPELINE CHÍNH & XUẤT DATASET + BÁO CÁO CHẨN ĐOÁN
# ==============================================================================
def validate_configs(
    win_cfg: WindowAndFilterConfig,
    qc_cfg: PhysicsQCConfig,
    val_ratio: float,
    test_ratio: float,
) -> None:
    """Kiểm tra tính hợp lệ của cấu hình lọc, QC và chia tập trước khi xử lý dữ liệu."""
    if win_cfg.fs_hz <= 0.0:
        raise ValueError(f"fs_hz phải > 0, nhận được {win_cfg.fs_hz}")
    if win_cfg.savgol_win % 2 == 0 or win_cfg.savgol_win < win_cfg.savgol_poly + 2:
        raise ValueError(
            f"savgol_win phải là số lẻ >= {win_cfg.savgol_poly + 2}, nhận được {win_cfg.savgol_win}"
        )
    if win_cfg.post_filter_trim < win_cfg.savgol_win // 2:
        raise ValueError(
            f"post_filter_trim ({win_cfg.post_filter_trim}) phải >= savgol_win // 2 "
            f"({win_cfg.savgol_win // 2}) để triệt tiêu hoàn toàn hiệu ứng biên."
        )
    if win_cfg.tau_lpf_hz > 0.0 and win_cfg.tau_lpf_hz >= 0.5 * win_cfg.fs_hz:
        raise ValueError(
            f"tau_lpf_hz ({win_cfg.tau_lpf_hz} Hz) phải nhỏ hơn tần số Nyquist "
            f"({0.5 * win_cfg.fs_hz} Hz)."
        )
    if win_cfg.x_clip < 0.0:
        raise ValueError(f"x_clip phải >= 0, nhận được {win_cfg.x_clip}")
    if win_cfg.x_clip_mode == "soft_tanh" and not (0.0 < win_cfg.soft_clip_knee_ratio < 1.0):
        raise ValueError(
            f"soft_clip_knee_ratio phải nằm trong (0, 1), nhận được {win_cfg.soft_clip_knee_ratio}"
        )
    if qc_cfg.max_tau_comp_xy <= 0.0 or qc_cfg.max_att_rad <= 0.0:
        raise ValueError("max_tau_comp_xy và max_att_rad phải > 0.")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Tỷ lệ chia tập không hợp lệ: val_ratio={val_ratio}, test_ratio={test_ratio}"
        )


def build_dataset(args: argparse.Namespace) -> None:
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    global INPUT_FEATURE_NAMES
    INPUT_FEATURE_NAMES = list(INPUT_FEATURE_NAMES_V2) + ([] if args.no_velocity_features else list(VELOCITY_FEATURE_NAMES))
    params = load_physical_params_from_matlab(Path(args.init_param))
    params.drag_mode = args.drag_mode
    params.rotor_drag_coeff = float(args.rotor_drag_coeff)
    print(f"[INFO] v3 features: {len(INPUT_FEATURE_NAMES)} channels | drag_mode={params.drag_mode} "
          f"(rotor_drag_coeff={params.rotor_drag_coeff:g}, n_rotors={params.n_rotors:g}, b_coef={params.b_coef:g}) | "
          f"velocity features={'off' if args.no_velocity_features else 'on'}")
    win_cfg = WindowAndFilterConfig(
        fs_hz=args.fs_hz,
        fast_len=args.fast_len,
        slow_len=args.slow_len,
        slow_stride=args.slow_stride,
        horizon=args.horizon,
        ground_clearance_margin_m=args.ground_clearance_margin_m,
        tau_mode=args.tau_mode,
        savgol_win=args.savgol_win,
        tau_lpf_hz=args.tau_lpf_hz,
        pre_trim_samples=args.pre_trim,
        post_filter_trim=args.post_filter_trim,
        x_clip=args.x_clip,
        x_clip_mode=args.x_clip_mode,
        soft_clip_knee_ratio=args.soft_clip_knee_ratio,
        robust_stats=not args.no_robust_stats,
    )
    qc_cfg = PhysicsQCConfig(
        max_att_rad=float(np.deg2rad(args.max_episode_att_deg)),
        max_tau_comp_xy=args.max_tau_comp_xy,
        max_swing_rad=args.max_swing_rad,
        episode_max_saturation_fraction=args.max_episode_saturation_fraction,
        max_angular_accel_rads2=args.max_angular_accel_rads2,
        max_position_error_m=args.max_position_error_m,
        y_std_floor=args.y_std_floor,
        enable_swing_sensor_qc=not args.no_swing_sensor_qc,
        swing_dead_min_run_s=args.swing_dead_min_run_s,
        swing_frozen_min_run_s=args.swing_frozen_min_run_s,
    )
    validate_configs(win_cfg, qc_cfg, args.val_ratio, args.test_ratio)

    # Chiều dài tối thiểu của 1 episode để tạo ít nhất 1 cửa sổ Dual-Rate TCN
    min_valid_len = max(
        win_cfg.fast_len,
        (win_cfg.slow_len - 1) * win_cfg.slow_stride + 1,
    ) + win_cfg.horizon + 10

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(
        f"[INFO] Device={device} | min_valid_len={min_valid_len} | "
        f"post_filter_trim={win_cfg.post_filter_trim} | x_clip_mode={win_cfg.x_clip_mode}"
    )
    print(
        f"[INFO] QC thresholds: max_att={np.degrees(qc_cfg.max_att_rad):.1f}deg | "
        f"max_alpha_ddot={qc_cfg.max_angular_accel_rads2:.1f}rad/s^2 | "
        f"max_sat={qc_cfg.episode_max_saturation_fraction:.0%} | "
        f"max_tau_comp_xy={qc_cfg.max_tau_comp_xy:.2f}Nm"
    )

    all_csv_files = sorted(raw_dir.rglob(EPISODE_FILE_GLOB))
    csv_files = [
        p for p in all_csv_files
        if not any(part.startswith(EXCLUDED_DIR_PREFIX) for part in p.relative_to(raw_dir).parts[:-1])
    ]
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào trong {raw_dir}")
    print(
        f"[INFO] Tìm thấy {len(csv_files)} file CSV trong {raw_dir} "
        f"(bỏ qua {len(all_csv_files) - len(csv_files)} file trong thư mục '{EXCLUDED_DIR_PREFIX}*', vd. _quarantine)"
    )

    qc_counters: Dict[str, Any] = {
        "files_total": len(csv_files),
        "files_read_error": 0,
        "files_missing_cols": 0,
        "episodes_rejected_unstable": 0,
        "episode_rejection_reasons": {},
        "dropped_frames_att": 0,
        "dropped_frames_rate": 0,
        "dropped_frames_acc": 0,
        "dropped_frames_u1": 0,
        "dropped_frames_swing": 0,
        "dropped_frames_dt_jump": 0,
        "dropped_frames_tau_outlier": 0,
        "dropped_frames_psi_swing": 0,
        "dropped_short_segments_pre": 0,
        "dropped_short_segments_post": 0,
        "clipped_x_elements": 0,
        "clipped_x_per_channel": {name: 0 for name in INPUT_FEATURE_NAMES},
    }

    X_raw_list: List[np.ndarray] = []
    Y_raw_list: List[np.ndarray] = []
    taut_mask_list: List[np.ndarray] = []
    physics_state_list: List[np.ndarray] = []
    tau_comp_raw_list: List[np.ndarray] = []
    episodes_meta: List[Dict[str, Any]] = []
    rejected_episodes: List[Dict[str, Any]] = []
    max_abs_lx = 0.0
    max_abs_ly = 0.0

    for f_idx, csv_path in enumerate(csv_files, start=1):
        rel_file = str(csv_path.relative_to(raw_dir))
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            qc_counters["files_read_error"] += 1
            rejected_episodes.append({"source_file": rel_file, "reasons": ["read_error", str(exc)]})
            print(f"[WARN] Lỗi đọc {csv_path.name}: {exc}")
            continue

        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
        if missing:
            qc_counters["files_missing_cols"] += 1
            rejected_episodes.append({"source_file": rel_file, "reasons": ["missing_columns", *missing]})
            print(f"[REJECT] {csv_path.name}: missing columns {missing}")
            continue

        episode_qc = inspect_episode_stability(df, params, qc_cfg, win_cfg.fs_hz)
        if not episode_qc["accepted"]:
            qc_counters["episodes_rejected_unstable"] += 1
            rejected_episodes.append({
                "source_file": rel_file,
                "reasons": episode_qc["reasons"],
                "metrics": {
                    key: value for key, value in episode_qc.items() if key not in ("accepted", "reasons")
                },
            })
            for reason in episode_qc["reasons"]:
                reasons = qc_counters["episode_rejection_reasons"]
                reasons[reason] = reasons.get(reason, 0) + 1
            print(
                f"[REJECT] {csv_path.name}: {','.join(episode_qc['reasons'])} | "
                f"max_att={np.degrees(episode_qc['max_attitude_rad']):.1f}deg "
                f"sat={episode_qc['saturation_fraction']:.1%} "
                f"alpha_ddot={episode_qc['max_angular_accel_rads2']:.1f}rad/s^2 "
                f"finite={episode_qc['finite_fraction']:.1%}"
            )
            continue

        raw_segments = extract_clean_airborne_segments(
            df, params, win_cfg, qc_cfg, min_valid_len, qc_counters
        )

        # Nhận diện trajectory_type từ thư mục (ob_type_03) hoặc tên file (traj_ob03)
        trajectory_match = re.search(r"(?:ob_type_|traj_ob)(\d+)", rel_file, re.IGNORECASE)
        trajectory_type = int(trajectory_match.group(1)) if trajectory_match else 0

        for seg_idx, df_seg in enumerate(raw_segments):
            clean_pairs = process_single_segment(
                df_seg, params, win_cfg, qc_cfg, min_valid_len, device, qc_counters,
                use_velocity_features=not args.no_velocity_features,
            )
            for sub_idx, (
                X_raw,
                Y_raw,
                taut_mask,
                physics_state,
                tau_comp_raw,
                seg_params,
            ) in enumerate(clean_pairs):
                ep_id = len(X_raw_list)
                X_raw_list.append(X_raw)
                Y_raw_list.append(Y_raw)
                taut_mask_list.append(taut_mask.astype(np.bool_))
                physics_state_list.append(physics_state.astype(np.float32))
                tau_comp_raw_list.append(tau_comp_raw.astype(np.float32))

                max_abs_lx = max(max_abs_lx, seg_params["max_abs_lx"])
                max_abs_ly = max(max_abs_ly, seg_params["max_abs_ly"])

                episodes_meta.append({
                    "episode_id": ep_id,
                    "source_file": rel_file,
                    "segment_idx": seg_idx,
                    "sub_idx": sub_idx,
                    "trajectory_type": trajectory_type,
                    "num_steps": int(X_raw.shape[0]),
                    "true_mp": seg_params["true_mp"],
                    "true_l": seg_params["true_l"],
                    "true_lx": seg_params["true_lx"],
                    "true_ly": seg_params["true_ly"],
                    "speed_p95_ms": seg_params["speed_p95_ms"],
                    "speed_max_ms": seg_params["speed_max_ms"],
                    "in3": [
                        params.mq,
                        seg_params["true_mp"],
                        seg_params["true_lx"],
                        seg_params["true_ly"],
                        params.lz,
                        seg_params["true_l"],
                        params.g,
                        params.Ixx,
                        params.Iyy,
                        params.Izz,
                    ],
                    "physics_qc": episode_qc,
                })

        if f_idx % 50 == 0 or f_idx == len(csv_files):
            print(f"[PROGRESS] {f_idx}/{len(csv_files)} files -> {len(X_raw_list)} clean episodes")

    if not X_raw_list:
        raise RuntimeError("Không có episode hợp lệ nào sau bước kiểm định vật lý (QC)!")

    # Chia tập theo file gốc (không rò rỉ)
    train_ids, val_ids, test_ids = split_episodes_by_source_file(
        episodes_meta, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
        holdout_fast_quantile=args.holdout_fast_quantile,
    )
    split_balance = compute_split_balance(
        episodes_meta,
        {"train": train_ids, "val": val_ids, "test": test_ids},
    )
    split_lookup = {i: "train" for i in train_ids}
    split_lookup.update({i: "val" for i in val_ids})
    split_lookup.update({i: "test" for i in test_ids})
    for ep in episodes_meta:
        ep["split"] = split_lookup[ep["episode_id"]]

    # Tính thống kê chuẩn hóa CHỈ trên tập train
    episode_id_to_idx = {int(ep["episode_id"]): idx for idx, ep in enumerate(episodes_meta)}
    stats = compute_train_stats(
        X_raw_list,
        Y_raw_list,
        train_ids,
        win_cfg,
        qc_cfg,
        id_to_idx=episode_id_to_idx,
        zero_mean_targets=ZERO_MEAN_TARGETS,
        sparse_active_std_channels=SPARSE_ACTIVE_STD_CHANNELS,
    )

    # Chuẩn hóa X và đóng gói NPZ (giữ Y ở đơn vị vật lý float32 như schema v3.0)
    npz_payload: Dict[str, np.ndarray] = {
        "train_ids": np.array(train_ids, dtype=np.int32),
        "val_ids": np.array(val_ids, dtype=np.int32),
        "test_ids": np.array(test_ids, dtype=np.int32),
        "x_mean": stats["x_mean"].astype(np.float32),
        "x_std": stats["x_std"].astype(np.float32),
        "y_mean": stats["y_mean"].astype(np.float32),
        "y_std": stats["y_std"].astype(np.float32),
        "active_target_mask": stats["active_target_mask"].astype(np.int32),
    }

    total_steps = 0
    clipped_x_per_channel = np.zeros(len(INPUT_FEATURE_NAMES), dtype=np.int64)
    for ep_id, (X_raw, Y_raw) in enumerate(zip(X_raw_list, Y_raw_list)):
        X_norm, n_clip, n_clip_channels = normalize_and_clip_x(
            X_raw,
            stats["x_mean"],
            stats["x_std"],
            win_cfg.x_clip,
            win_cfg.x_clip_mode,
            soft_clip_knee_ratio=win_cfg.soft_clip_knee_ratio,
            return_per_channel=True,
        )
        qc_counters["clipped_x_elements"] += n_clip
        clipped_x_per_channel += n_clip_channels
        npz_payload[f"X_{ep_id}"] = X_norm
        npz_payload[f"Y_{ep_id}"] = Y_raw.astype(np.float32)
        npz_payload[f"taut_mask_{ep_id}"] = taut_mask_list[ep_id]
        npz_payload[f"in3_{ep_id}"] = np.asarray(episodes_meta[ep_id]["in3"], dtype=np.float32)
        npz_payload[f"physics_state_{ep_id}"] = physics_state_list[ep_id]
        npz_payload[f"tau_comp_raw_{ep_id}"] = tau_comp_raw_list[ep_id]
        total_steps += int(X_norm.shape[0])
    qc_counters["clipped_x_per_channel"] = {
        feature_name: int(count)
        for feature_name, count in zip(INPUT_FEATURE_NAMES, clipped_x_per_channel)
    }

    # Tính diagnostics nhẹ RAM (chỉ ghép 2 kênh torque thay vì toàn bộ 6 kênh)
    tau_all_abs = np.concatenate([np.abs(Y[:, 0:2]) for Y in Y_raw_list], axis=0)
    tau_abs_p999 = np.percentile(tau_all_abs, 99.9, axis=0)
    tau_abs_max = np.max(tau_all_abs, axis=0)

    tau_train_abs = np.concatenate(
        [np.abs(Y_raw_list[episode_id_to_idx[i]][:, 0:2]) for i in train_ids], axis=0
    )
    tau_train_abs_p999 = np.percentile(tau_train_abs, 99.9, axis=0)
    tau_train_abs_max = np.max(tau_train_abs, axis=0)

    fit = qc_counters.pop("drag_fit", {})
    drag_validation: Dict[str, Any] = {"drag_mode": params.drag_mode, "rotor_drag_coeff": params.rotor_drag_coeff}
    if fit and fit.get("svv", 0.0) > 0.0:
        c_fit = -fit["srv"] / fit["svv"]          # T_meas - T_pred = -c v  ->  c = -sum(r v) / sum(v v)
        ss_res = fit["srr"] - fit["srv"] ** 2 / fit["svv"]
        # v^2-weighted mean of the physical c_d(u1) over the same rows (apples-to-apples with the regression)
        c_phys = float(fit["scv"] / fit["svv"])
        drag_validation.update({
            "quasi_static_rows": int(fit["n"]),
            "c_d_fit_N_per_ms": float(c_fit),
            "c_d_physical_v2_weighted_mean_N_per_ms": c_phys,
            "residual_rms_N_before": float(np.sqrt(fit["srr"] / max(fit["n"], 1) / 2.0)),
            "residual_rms_N_after_fit": float(np.sqrt(max(ss_res, 0.0) / max(fit["n"], 1) / 2.0)),
            "fraction_of_residual_variance_explained_by_v": float(1.0 - ss_res / max(fit["srr"], 1e-12)),
            "note": "quasi-static rows: |d_swing|<{:.2f} rad/s, |a_h|<{:.1f} m/s^2, speed>{:.1f} m/s; residual = T_meas - mp g e_xy(swing)".format(
                DRAG_QS_MAX_RATE_RADS, DRAG_QS_MAX_ACC_MS2, DRAG_QS_MIN_SPEED_MS),
        })
        print(f"[DRAG] quasi-static rows={fit['n']:,} | fitted c_d={c_fit:.4f} N/(m/s) vs physical={c_phys:.4f} | "
              f"v explains {100 * drag_validation['fraction_of_residual_variance_explained_by_v']:.1f}% of the residual variance")
    else:
        print("[DRAG] no quasi-static rows with speed to validate the drag coefficient.")

    diagnostics = {
        "drag_validation": drag_validation,
        "tau_comp_std": stats["y_std"][0:2].tolist(),
        "tau_comp_std_raw": stats["y_std_raw"][0:2].tolist(),
        "tau_comp_abs_p999": tau_abs_p999.tolist(),
        "tau_comp_abs_max": tau_abs_max.tolist(),
        "tau_comp_train_abs_p999": tau_train_abs_p999.tolist(),
        "tau_comp_train_abs_max": tau_train_abs_max.tolist(),
        "active_target_mask": stats["active_target_mask"].tolist(),
        "y_std_active": stats["y_std_active"].tolist(),
        "y_max_abs_z": stats["y_max_abs_z"].tolist(),
        "taut_mask_fraction": 1.0,  # Thanh treo thẳng cứng
        "raw_y_std": stats["y_std_raw"].tolist(),
        "hook_offset_stats": {
            "max_abs_true_lx": max_abs_lx,
            "max_abs_true_ly": max_abs_ly,
            "yaw_torque_physically_zero": bool(max_abs_lx < 1e-6 and max_abs_ly < 1e-6),
        },
        "split_balance": split_balance,
        "qc_summary": qc_counters,
    }

    stats_json = _sanitize_for_json({
        "schema_version": SCHEMA_VERSION,
        "physical_params": asdict(params),
        "window_config": asdict(win_cfg),
        "physics_qc_config": asdict(qc_cfg),
        "drag_validation": drag_validation,
        "v3_options": {"drag_mode": params.drag_mode, "velocity_features": not args.no_velocity_features,
                       "holdout_fast_quantile": float(args.holdout_fast_quantile)},
        "input_features": INPUT_FEATURE_NAMES,
        "target_names": TARGET_NAMES,
        "x_mean": stats["x_mean"].tolist(),
        "x_std": stats["x_std"].tolist(),
        "y_mean": stats["y_mean"].tolist(),
        "y_std": stats["y_std"].tolist(),
        "diagnostics": diagnostics,
        "dataset_summary": {
            "num_episodes": len(X_raw_list),
            "num_train_episodes": len(train_ids),
            "num_val_episodes": len(val_ids),
            "num_test_episodes": len(test_ids),
            "split_balance": split_balance,
            "total_steps": total_steps,
            "min_steps": int(min(e["num_steps"] for e in episodes_meta)),
            "median_steps": int(np.median([e["num_steps"] for e in episodes_meta])),
            "max_steps": int(max(e["num_steps"] for e in episodes_meta)),
            "rejected_episodes": rejected_episodes,
        },
        "episodes_meta": episodes_meta,
    })

    npz_path = out_dir / "norm_dataset.npz"
    json_path = out_dir / "norm_stats.json"
    np.savez(npz_path, **npz_payload)
    json_path.write_text(
        json.dumps(stats_json, indent=2, allow_nan=False), encoding="utf-8"
    )

    print("=" * 72)
    print("[DONE] Đã xuất dataset v3 thành công:")
    print(f"  - NPZ  : {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  - JSON : {json_path}")
    print(
        f"  - Episodes: {len(X_raw_list)} "
        f"(train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})"
    )
    print(
        f"  - Active targets: {stats['active_target_mask'].tolist()} | "
        f"y_std: {np.round(stats['y_std'], 5).tolist()}"
    )
    print(f"  - tau_comp abs max [Nm]: {np.round(tau_abs_max, 4).tolist()}")
    print(f"  - QC summary: {qc_counters}")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess UAV-Payload dataset v3 (drag-corrected tension, velocity features, speed-aware split)")
    parser.add_argument("--raw_dir", type=str, default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--init_param", type=str, default=str(DEFAULT_INIT_PARAM))
    parser.add_argument("--fs_hz", type=float, default=DEFAULT_WIN_CFG.fs_hz)
    parser.add_argument("--fast_len", type=int, default=DEFAULT_WIN_CFG.fast_len)
    parser.add_argument("--slow_len", type=int, default=DEFAULT_WIN_CFG.slow_len)
    parser.add_argument("--slow_stride", type=int, default=DEFAULT_WIN_CFG.slow_stride)
    parser.add_argument("--horizon", type=int, default=DEFAULT_WIN_CFG.horizon)
    parser.add_argument(
        "--ground_clearance_margin_m",
        type=float,
        default=DEFAULT_WIN_CFG.ground_clearance_margin_m,
    )
    parser.add_argument(
        "--tau_mode", type=str, default=DEFAULT_WIN_CFG.tau_mode, choices=["residual", "full"]
    )
    parser.add_argument("--savgol_win", type=int, default=DEFAULT_WIN_CFG.savgol_win)
    parser.add_argument("--tau_lpf_hz", type=float, default=DEFAULT_WIN_CFG.tau_lpf_hz)
    parser.add_argument("--pre_trim", type=int, default=DEFAULT_WIN_CFG.pre_trim_samples)
    parser.add_argument(
        "--post_filter_trim", type=int, default=DEFAULT_WIN_CFG.post_filter_trim
    )
    parser.add_argument("--x_clip", type=float, default=DEFAULT_WIN_CFG.x_clip)
    parser.add_argument(
        "--x_clip_mode",
        type=str,
        default=DEFAULT_WIN_CFG.x_clip_mode,
        choices=list(VALID_X_CLIP_MODES),
    )
    parser.add_argument(
        "--soft_clip_knee_ratio", type=float, default=DEFAULT_WIN_CFG.soft_clip_knee_ratio
    )
    parser.add_argument("--y_std_floor", type=float, default=DEFAULT_QC_CFG.y_std_floor)
    parser.add_argument("--no_robust_stats", action="store_true")
    parser.add_argument(
        "--max_tau_comp_xy", type=float, default=DEFAULT_QC_CFG.max_tau_comp_xy
    )
    parser.add_argument("--max_swing_rad", type=float, default=DEFAULT_QC_CFG.max_swing_rad)
    parser.add_argument(
        "--max_episode_att_deg",
        type=float,
        default=float(np.rad2deg(DEFAULT_QC_CFG.max_att_rad)),
    )
    parser.add_argument(
        "--max_episode_saturation_fraction",
        type=float,
        default=DEFAULT_QC_CFG.episode_max_saturation_fraction,
    )
    parser.add_argument(
        "--max_angular_accel_rads2",
        type=float,
        default=DEFAULT_QC_CFG.max_angular_accel_rads2,
    )
    parser.add_argument(
        "--max_position_error_m",
        type=float,
        default=DEFAULT_QC_CFG.max_position_error_m,
    )
    parser.add_argument("--no_swing_sensor_qc", action="store_true",
                        help="disable the dead/frozen swing-sensor gates (reproduces the pre-QC dataset)")
    parser.add_argument("--swing_dead_min_run_s", type=float, default=DEFAULT_QC_CFG.swing_dead_min_run_s)
    parser.add_argument("--swing_frozen_min_run_s", type=float, default=DEFAULT_QC_CFG.swing_frozen_min_run_s)
    parser.add_argument("--drag_mode", choices=("physical", "off"), default="physical",
                        help="physical: T_psi + c_d(u1) v_psi (v3); off: v2 tension features (ablation)")
    parser.add_argument("--rotor_drag_coeff", type=float, default=QuadPhysicalParams.rotor_drag_coeff,
                        help="Gazebo rotorDragCoefficient of x500_payload/model.sdf [N/(m/s)/(rad/s)]")
    parser.add_argument("--no_velocity_features", action="store_true",
                        help="do not append v_psi_x/v_psi_y (19-channel v2 layout)")
    parser.add_argument("--holdout_fast_quantile", type=float, default=0.0,
                        help="fraction (0..0.5) of the fastest source files sent to TEST only (extrapolation experiment); 0 = off")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    build_dataset(parse_args())
