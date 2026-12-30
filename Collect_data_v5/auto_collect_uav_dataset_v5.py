#!/usr/bin/env python3
"""
auto_collect_uav_dataset_v5.py   (Collect_data_v5/)
===========================
V5 (2026-12-19) = V4 + (1) vong SMC att nhu mo hinh dang bay (lambda x2.7 = 70.2, k 15.2, ki 8; Collect__InitParam_V5.m), (2) lech tam lx, ly
ngau nhien trong +-0.10 m (V4: +-0.05), (3) cot moi att_lam_rol, att_phi_rol trong episode_params_v5.csv (Phi co dinh 11.15 cho moi chieu dai day; Phi theo day
0.5 m da gay rung 8-9 Hz khi bay). Dung mo hinh Collect__Quad_Pay_SMC_Adaptive_TCN_V5.slx = ban Save As cua ..._V3.slx, InitFcn doi thanh
`simulink_run_callbacks('init'); Collect__InitParam_V5`. Du lieu ghi vao Dataset_Simulink_Auto_V5/.
V4 (2026-12-16) = V3 + (1) profile 'fast': nhieu episode nhanh (P95 toc do > 2 m/s) va t_takeoff ngau nhien 6.5-14 s (toc do leo luc
cat canh thay doi); (2) giam sat /joint_states (bridge khoi dong lai moi episode, probe trong episode, loai file nhan swing = 0);
(3) cot moi takeoff_s, traj_v_target, traj_a_target, joint_check, joint_restarts trong episode_params_v4.csv. Van dung mo hinh
Collect__Quad_Pay_SMC_Adaptive_TCN_V3.slx va Collect__InitParam_V3.m; du lieu ghi vao Dataset_Simulink_Auto_V4/.
Chay: mo file nay trong VS Code va bam Run (khong can tham so).

Chuong trinh dieu phoi thu thap du lieu tu dong cho mo hinh Simulink
Collect__Quad_Pay_SMC_Adaptive_TCN_V5.slx ket hop ROS 2 / PX4 SITL / Gazebo (WSL2).

Quy trinh thuc thi:
  1. Khoi chay 1 lan 3 dich vu nen trong WSL2 (giu song xuyen suot phien thu thap):
       (a) MicroXRCEAgent udp4 -p 8888                     -> cho 2s on dinh
       (b) ros2 run ros_gz_bridge parameter_bridge (...)   -> cho 2s on dinh
       (c) python3 ~/px4_matlab_bridge.py                  -> cho 2s on dinh
  2. Khoi dong MATLAB Engine, nap file .slx va lap lai qua trinh chay mo phong
     cho den khi moi quy dao trong 6 quy dao (ob_type_01 .. ob_type_06) dat du
     so luong mau quy dinh trong mang traj_target_counts (6 phan tu).
  3. Sau moi luot chay .slx:
       - Cho SimulinkPostStopSaver luu file .mat xong.
       - Kiem tra toan bo tien trinh con do .slx tao ra (PX4, Gazebo, watcher,
         auto-arm, host wsl.exe mo coi, MATLAB timer). Neu con sot -> xoa sach
         va xac minh lai truoc khi sang phien ke tiep (KHONG dung cham 3 dich vu nen).
  4. Khi nguoi dung bam dung (Ctrl+C / SIGTERM / SIGBREAK):
       - KHONG thoat dot ngot.
       - Dung Simulink an toan, goi cleanup callback, dung/xoa toan bo MATLAB timer,
         dong mo hinh .slx, xoa sach bien da tao trong Base Workspace, thoat MATLAB,
         don sach tien trinh .slx va tat 3 dich vu nen WSL2 roi moi ket thuc.

Yeu cau:
  - Python 3.9+ tren Windows + goi `matlabengine` tuong thich phien ban MATLAB dang cai.
  - WSL2 distro `Ubuntu-22.04` co san ROS 2 Humble, `~/ros2_px4_ws`, `MicroXRCEAgent`,
    va `~/px4_matlab_bridge.py`.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import argparse
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# 1. CAU HINH HE THONG & KHOANG RANDOM THAM SO SDF (CHINH SUA TAI DAY)
# =============================================================================

# --- Duong dan (suy ra tu vi tri file nay: <project_root>/Collect_data_v3/auto_collect_uav_dataset_v3.py) ---
# Mo hinh Collect__*.slx va cac file .m (simulink_run_callbacks.m, Collect__InitParam_V3.m, update_x500_payload_sdf.m)
# PHAI nam o project_root de MATLAB tim thay chung; MATLAB Engine cd/addpath vao project_root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLLECT_MODEL_FILE = "Collect__Quad_Pay_SMC_Adaptive_TCN_V3.slx"   # mo hinh thu thap: the V3 collection model whose InitFcn runs Collect__InitParam_V5 (user decision 2026-12-19; no separate V5 .slx)
CHECK_MODEL_INITFCN = 1                                            # 1 = refuse to start when the SAVED .slx InitFcn does not call COLLECT_PARAM_FILE (an unsaved edit in Simulink does not count)
COLLECT_PARAM_FILE = "Collect__InitParam_V5.m"                     # file tham so do simulink_run_callbacks.m nap
# --- Collection mode (set this one variable, press Run) -------------------------------------------------------------------
#   "main"    : the V5 training set, |lx|,|ly| <= 0.10 m, 100 files per trajectory type -> Dataset_Simulink_Auto_V5
#   "bc_test" : the extrapolation TEST set (never used for training): offsets in the ring 0.10 < max(|lx|,|ly|) <= 0.12 m, mp 0.20-0.80 kg
#               (every file informative: the hook moment mp g l is large), 10 files per type -> Dataset_Simulink_Auto_V5BC.  The flown B0 + I
#               loop held 0.12 m in 3 of 4 flights and 0.14 m in 1 of 5 (no TCN), so expect some NO_SAVE episodes; do not go beyond 0.12 m here.
COLLECT_MODE = "main"
MODE_SETTINGS = {
    "main": {"dataset_dir": "Dataset_Simulink_Auto_V5", "episode_csv": "episode_params_v5.csv", "mp_range": [0.01, 0.80], "lxy_range": [-0.10, 0.10],
             "ecc_min_m": 0.0, "ecc_zero_fraction": 0.12, "targets": (100, 100, 100, 100, 100, 100)},
    "bc_test": {"dataset_dir": "Dataset_Simulink_Auto_V5BC", "episode_csv": "episode_params_v5bc.csv", "mp_range": [0.20, 0.80], "lxy_range": [-0.12, 0.12],
                "ecc_min_m": 0.10, "ecc_zero_fraction": 0.0, "targets": (10, 10, 10, 10, 10, 10)},
}
if COLLECT_MODE not in MODE_SETTINGS:
    raise SystemExit(f"COLLECT_MODE must be one of {sorted(MODE_SETTINGS)}, got {COLLECT_MODE!r}")
MODE = MODE_SETTINGS[COLLECT_MODE]
DATASET_DIR_NAME = MODE["dataset_dir"]                   # Collect V5 = flown attitude gains (lambda 70.2) and lx, ly up to +-0.10 m; do not mix with V4 (lambda 26, +-0.05 m). # moi phien ban mo hinh ghi vao thu muc du lieu rieng (khong tron du lieu)
COLLECTOR_LOG_DIR_NAME = "collector_logs"
REQUIRED_MATLAB_FILES = ("simulink_run_callbacks.m", "update_x500_payload_sdf.m", COLLECT_PARAM_FILE)
MATLAB_VAR_PARAM_SCRIPT = "py_param_script"  # bien Base Workspace: duong dan file tham so (simulink_run_callbacks.m doc)
MATLAB_VAR_DATASET_DIR = "py_dataset_dir"    # bien Base Workspace: thu muc luu CSV (simulink_run_callbacks.m doc)
MATLAB_VAR_GZ_HEADLESS = "py_gz_headless"    # bien Base Workspace: true = Gazebo khong mo GUI (simulink_run_callbacks.m doc -> export HEADLESS=1)

# --- Giao dien Gazebo ---
GZ_HEADLESS_DEFAULT = True   # True = tat cua so Gazebo (PX4 'HEADLESS=1', chi chay gz server); ghi de bang --gz-headless / --gz-gui

# Cac khoang random cho tham so SDF cua mo hinh UAV + payload (dung trong Simulink)
RANDOM_PAYLOAD_MASS_RANGE_KG = MODE["mp_range"]
RANDOM_ROPE_LENGTH_RANGE_M = [0.50, 2.00]
RANDOM_PAYLOAD_LX_RANGE_M = MODE["lxy_range"]   # decision 2026-12-19: V5 collects up to +-0.10 m per axis (V4: +-0.05 m); flown B0 + I (lambda 59.8-65) held lx = ly = +0.10 m 3 of 3
RANDOM_PAYLOAD_LY_RANGE_M = MODE["lxy_range"]
RANDOM_ECC_ZERO_FRACTION = MODE["ecc_zero_fraction"]             # share of concentric episodes (|lx|,|ly| <= half width): the model must output ~0 there (do-no-harm)
RANDOM_ECC_ZERO_HALF_WIDTH_M = 0.005        # [m]
RANDOM_ECC_MIN_M = MODE["ecc_min_m"]         # > 0: only offsets with max(|lx|,|ly|) >= this (ring; bc_test mode)
TRAJECTORY_PROFILE = "fast"                 # 'legacy' = V1/V2; 'hard' = V3 (swing-driven); 'fast' = V4 (speed/accel targets, random take-off time, long blend); all in simulink_run_callbacks.m

# --- Ghi tham so + k cua TUNG episode (ke ca NO_SAVE) de phan tich nguyen nhan fail ---
EPISODE_PARAMS_CSV_NAME = MODE["episode_csv"]       # nam trong collector_logs/, ghi noi tiep (append) qua cac phien
EPISODE_PARAMS_CSV_COLUMNS = (
    "timestamp", "episode", "result", "hint_ob_type", "ob_type", "mp_kg", "L_m", "lx_m", "ly_m",
    "att_ki_rol", "att_ki_pit", "att_lam_rol", "att_phi_rol", "takeoff_s", "traj_v_target", "traj_a_target", "joint_check", "joint_restarts",
    "k_first", "k_median", "k_max", "n_k_windows", "sim_msg",
)
DEFAULT_MAX_EPISODES = 0                                 # 0 = chay den khi du mau; >0 = dung sau N episode (--max-episodes)
# Engine/Future cua MATLAB da bi kill cuong buc: giu tham chieu, KHONG huy (huy co the treo vo han) -> thoat bang os._exit
_ABANDONED_MATLAB_OBJECTS: List[object] = []
BRIDGE_LOG_FILENAME = "service_3_px4_matlab_bridge.log"  # log cua px4_matlab_bridge.py (dong "Freq | ... torque_cmd: X Hz")
MATLAB_EPISODE_VARS = ("mp", "L", "lx", "ly", "ob_type", "att_ki_rol", "att_ki_pit", "lamda_rol", "phi_rol", "takeoff_s", "traj_v_target", "traj_a_target")  # bien Base Workspace do simulink_run_callbacks.m dat moi episode
PX4_REALTIME_TORQUE_CMD_HZ = 250.0                       # torque_cmd Hz khi k = 1 (k = 250 / torque_cmd_Hz)
K_MIN_TORQUE_CMD_HZ = 5.0                                # cua so Freq co torque_cmd < nguong nay bi bo (chua bay / da dung)
BRIDGE_TORQUE_HZ_PATTERN = r"torque_cmd:\s*([0-9.]+)\s*Hz"

# --- Giam sat /joint_states (V4). Hien tuong: chay lau thi Simulink khong nhan duoc /joint_states -> val_alpha/beta = 0, episode phi ---
JOINT_TOPIC = "/joint_states"                            # topic ROS 2 do ros_gz_bridge xuat (Simulink Subscribe11 doc topic nay)
JOINT_MSG_TYPE = "sensor_msgs/msg/JointState"            # kieu ban tin; chi dinh ro de ros2 topic echo cho ban tin thay vi thoat ngay khi chua thay topic
JOINT_WATCH_ENABLE = True                                # False = tat watchdog (van kiem tra nhan swing = 0 sau episode)
JOINT_RESTART_BRIDGE_EACH_EPISODE = True                 # khoi dong lai ros_gz_bridge truoc moi episode (~3 s) de bo subscription gz cu
JOINT_BRIDGE_SETTLE_S = 3.0                              # [s] cho bridge on dinh sau khi khoi dong lai
JOINT_WATCH_START_DELAY_S = 8.0                          # [s] sau khi Simulink bat dau chay, doi truoc probe dau tien
JOINT_WATCH_PERIOD_S = 8.0                               # [s] chu ky probe (moi probe mo 1 tien trinh ros2 trong WSL -> khong qua day)
JOINT_WATCH_DURATION_S = 60.0                            # [s] sau thoi gian nay watchdog dung han (con kiem tra file sau episode)
JOINT_OK_CONFIRMATIONS = 2                               # so probe OK lien tiep de ket luan topic song va dung probe
JOINT_PROBE_TIMEOUT_S = 6.0                              # [s] 'timeout' cua ros2 topic echo --once
JOINT_MISS_LIMIT = 3                                     # so probe truot lien tiep truoc khi khoi dong lai bridge (probe dau sau khi daemon ros2 nguoi co the truot 1-2 lan)
JOINT_MAX_BRIDGE_RESTARTS = 2                            # so lan khoi dong lai bridge toi da / episode; qua so nay -> huy episode
JOINT_QUARANTINE_DIR_NAME = "_quarantine_joint"          # file cua episode huy / swing = 0 duoc chuyen vao day (collector khong dem)
NEW_FILE_MTIME_SLACK_S = 2.0                             # [s] file CSV co mtime >= (bat dau episode - slack) duoc coi la cua episode
DEAD_SWING_EPS_RAD = 1e-9                                # |val_alpha|, |val_beta| < eps = nhan chet
DEAD_SWING_MAX_FRACTION = 0.95                           # ti le mau tren khong (alt > L + margin) co nhan chet vuot nguong -> loai file
DEAD_SWING_AIRBORNE_MARGIN_M = 0.15                      # [m] giong ground_clearance_margin_m cua preprocess
DEAD_SWING_MIN_AIRBORNE_ROWS = 200                       # it hon so nay -> khong ket luan


def _validate_random_range(name: str, values: Sequence[float]) -> str:
    if len(values) != 2:
        raise ValueError(f"{name} phai co dang [min, max], nhan duoc {values!r}.")
    lower, upper = (float(value) for value in values)
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name} khong hop le: {values!r}; can min <= max va la so huu han.")
    return f"[{lower:.12g}, {upper:.12g}]"


def build_sdf_random_ranges_matlab_command() -> str:
    ranges = {
        "py_sdf_mp_range": RANDOM_PAYLOAD_MASS_RANGE_KG,
        "py_sdf_L_range": RANDOM_ROPE_LENGTH_RANGE_M,
        "py_sdf_lx_range": RANDOM_PAYLOAD_LX_RANGE_M,
        "py_sdf_ly_range": RANDOM_PAYLOAD_LY_RANGE_M,
    }
    scalars = {
        "py_ecc_zero_frac": RANDOM_ECC_ZERO_FRACTION,
        "py_ecc_zero_half_m": RANDOM_ECC_ZERO_HALF_WIDTH_M,
        "py_ecc_min_m": RANDOM_ECC_MIN_M,
    }
    assignments = []
    for variable, values in ranges.items():
        matlab_range = _validate_random_range(variable, values)
        assignments.append(f"assignin('base', '{variable}', {matlab_range});")
    for variable, value in scalars.items():
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{variable} khong hop le: {value!r}.")
        assignments.append(f"assignin('base', '{variable}', {float(value):.12g});")
    if TRAJECTORY_PROFILE not in ("legacy", "hard", "fast"):
        raise ValueError(f"TRAJECTORY_PROFILE khong hop le: {TRAJECTORY_PROFILE!r}.")
    assignments.append(f"assignin('base', 'py_traj_profile', '{TRAJECTORY_PROFILE}');")
    return " ".join(assignments)


def build_collect_paths_matlab_command(param_script: Path, dataset_root: Path) -> str:
    """assignin() cho file tham so + thu muc dataset de simulink_run_callbacks.m dung dung phien ban mo hinh."""
    items = {MATLAB_VAR_PARAM_SCRIPT: param_script, MATLAB_VAR_DATASET_DIR: dataset_root}
    return " ".join(
        "assignin('base', '%s', '%s');" % (var, str(path).replace("'", "''")) for var, path in items.items()
    )


def build_gz_headless_matlab_command(gz_headless: bool) -> str:
    """assignin() co tat giao dien Gazebo (logical) de simulink_run_callbacks.m them 'export HEADLESS=1'."""
    return "assignin('base', '%s', %s);" % (MATLAB_VAR_GZ_HEADLESS, "true" if gz_headless else "false")


@dataclasses.dataclass
class CollectorConfig:
    # --- Duong dan du an & mo hinh Simulink ---
    project_root: Path = PROJECT_ROOT
    slx_path: Path = PROJECT_ROOT / COLLECT_MODEL_FILE
    param_script: Path = PROJECT_ROOT / COLLECT_PARAM_FILE
    dataset_root: Path = PROJECT_ROOT / DATASET_DIR_NAME
    log_dir: Path = PROJECT_ROOT / COLLECTOR_LOG_DIR_NAME

    # --- Mang 6 phan tu: so mau muc tieu cho 6 quy dao [ob_type_01 .. ob_type_06] ---
    # 1: Circle | 2: Figure8 | 3: Rect | 4: Line | 5: Helix | 6: MultiHarmonic
    traj_target_counts: Tuple[int, int, int, int, int, int] = tuple(MODE["targets"])
    traj_names: Tuple[str, ...] = (
        "Circle",
        "Figure8",
        "Rect",
        "Line",
        "Helix",
        "MultiHarmonic",
    )
    sample_extensions: Tuple[str, ...] = (".mat", ".csv")

    # --- Cau hinh WSL2 & ROS 2 ---
    wsl_distro: str = "Ubuntu-22.04"
    ros_distro_setup: str = "/opt/ros/humble/setup.bash"
    ros_ws_setup: str = "~/ros2_px4_ws/install/setup.bash"
    xrce_port: int = 8888
    service_settle_sec: float = 2.0

    gz_headless: bool = GZ_HEADLESS_DEFAULT   # True = khong mo cua so Gazebo

    # --- Cau hinh MATLAB / Simulink ---
    show_matlab_desktop: bool = False
    sim_init_timeout_sec: float = 180.0
    sim_start_cancel_timeout_sec: float = 8.0
    matlab_shutdown_timeout_sec: float = 20.0
    sim_run_timeout_sec: float = 300.0
    post_stop_save_timeout_sec: float = 25.0
    sim_poll_interval_sec: float = 0.5
    between_episode_pause_sec: float = 2.0
    max_consecutive_no_save_fails: int = 15

    # --- File PID cua simulink_run_callbacks.m ---
    simulink_win_pid_file: Path = Path(tempfile.gettempdir()) / "simulink_x500_wsl_host_pids.txt"

    @property
    def project_dir(self) -> Path:
        """MATLAB working/path folder: the project root (the .slx lives in a sub-folder, the .m files in the root)."""
        return self.project_root

    @property
    def model_name(self) -> str:
        return self.slx_path.stem


# =============================================================================
# 2. TIEN ICH LOG & CHAY LENH WSL2
# =============================================================================

def setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("uav_auto_collector")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_dir / "collector_main.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def run_wsl_bash(
    distro: str,
    bash_cmd: str,
    timeout_sec: float = 20.0,
) -> subprocess.CompletedProcess:
    """Chay mot lenh bash ngan trong WSL2 va tra ve CompletedProcess."""
    cmd = ["wsl.exe", "-d", distro, "--", "bash", "-lc", bash_cmd]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        creationflags=creationflags,
    )


def build_ros_env_prefix(cfg: CollectorConfig) -> str:
    """
    Tao chuoi source moi truong ROS 2 trong cung shell hien tai (dung { ...; },
    tuyet doi khong dung subshell ( ... ) de giu nguyen bien moi truong).
    """
    return (
        f"cd ~ && "
        f"{{ [ -f '{cfg.ros_distro_setup}' ] && source '{cfg.ros_distro_setup}' || true; }} && "
        f"source {cfg.ros_ws_setup}"
    )


# =============================================================================
# 2b. GHI THAM SO + HE SO THOI GIAN k CUA TUNG EPISODE (KE CA EPISODE FAIL)
# =============================================================================

def bridge_log_size(cfg: CollectorConfig) -> int:
    """Kich thuoc hien tai (byte) cua log bridge; dung lam moc dau episode."""
    try:
        return (cfg.log_dir / BRIDGE_LOG_FILENAME).stat().st_size
    except OSError:
        return 0


def estimate_k_from_bridge_text(text: str) -> Tuple[float, float, float, int]:
    """
    k = PX4 s / Simulink s = PX4_REALTIME_TORQUE_CMD_HZ / torque_cmd_Hz (moi dong Freq = 1 cua so ~5 s).
    Tra ve (k_first, k_median, k_max, so_cua_so); k_first = cua so dau tien cua episode (giai doan cat canh);
    NaN neu khong co cua so nao co torque_cmd >= K_MIN_TORQUE_CMD_HZ.
    """
    hz_values = [float(m) for m in re.findall(BRIDGE_TORQUE_HZ_PATTERN, text)]
    k_chrono = [PX4_REALTIME_TORQUE_CMD_HZ / hz for hz in hz_values if hz >= K_MIN_TORQUE_CMD_HZ]
    if not k_chrono:
        return math.nan, math.nan, math.nan, 0
    k_values = sorted(k_chrono)
    mid = len(k_values) // 2
    k_median = k_values[mid] if len(k_values) % 2 else 0.5 * (k_values[mid - 1] + k_values[mid])
    return k_chrono[0], k_median, k_values[-1], len(k_values)


def read_episode_k(cfg: CollectorConfig, start_offset: int) -> Tuple[float, float, float, int]:
    """Doc phan log bridge sinh ra tu start_offset (neu file bi ghi lai tu dau thi doc tu 0) va tinh k."""
    path = cfg.log_dir / BRIDGE_LOG_FILENAME
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            fh.seek(start_offset if size >= start_offset else 0)
            text = fh.read().decode("utf-8", errors="ignore")
    except OSError:
        return math.nan, math.nan, math.nan, 0
    return estimate_k_from_bridge_text(text)


def append_episode_params_csv(cfg: CollectorConfig, record: Dict[str, object]) -> None:
    """Ghi noi tiep 1 dong vao collector_logs/episode_params.csv (tao header neu file chua co)."""
    path = cfg.log_dir / EPISODE_PARAMS_CSV_NAME
    new_file = (not path.exists()) or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EPISODE_PARAMS_CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({col: record.get(col, "") for col in EPISODE_PARAMS_CSV_COLUMNS})


# =============================================================================
# 2c. GIAM SAT /joint_states, LOAI FILE NHAN SWING = 0 (V4)
# =============================================================================

def probe_joint_states(cfg: CollectorConfig) -> bool:
    """True neu trong WSL nhan duoc 1 ban tin /joint_states trong JOINT_PROBE_TIMEOUT_S (cung moi truong ROS nhu bridge)."""
    cmd = (
        f"{build_ros_env_prefix(cfg)} && "
        f"timeout {JOINT_PROBE_TIMEOUT_S:g} ros2 topic echo --once --field name {JOINT_TOPIC} {JOINT_MSG_TYPE}"   # co daemon: --no-daemon khong nhan duoc ban tin trong WSL mirrored (do 2026-12-16)
    )
    try:
        result = run_wsl_bash(cfg.wsl_distro, cmd, timeout_sec=JOINT_PROBE_TIMEOUT_S + 12.0)
    except Exception:
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


class JointStateWatchdog:
    """Thread probe /joint_states trong episode; khoi dong lai bridge khi mat tin hieu, danh dau 'lost' neu van khong co."""

    def __init__(self, cfg: CollectorConfig, logger: logging.Logger, restart_bridge) -> None:
        self.cfg = cfg
        self.logger = logger
        self._restart_bridge = restart_bridge
        self.lost = threading.Event()
        self.restarts = 0
        self.status = "pending"            # pending | ok | restarted_ok | lost | no_probe
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="joint_state_watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=JOINT_PROBE_TIMEOUT_S + 20.0)
        if self.status == "pending":
            self.status = "no_probe"       # episode ket thuc truoc probe dau tien

    def _run(self) -> None:
        if self._stop.wait(JOINT_WATCH_START_DELAY_S):
            return
        t_end = time.monotonic() + JOINT_WATCH_DURATION_S
        misses = 0
        confirmations = 0
        while not self._stop.is_set() and time.monotonic() < t_end:
            if probe_joint_states(self.cfg):
                misses = 0
                confirmations += 1
                self.status = "ok" if self.restarts == 0 else "restarted_ok"
                if confirmations >= JOINT_OK_CONFIRMATIONS:
                    return
            else:
                confirmations = 0
                misses += 1
                self.logger.warning("[JOINT] Khong nhan duoc %s (lan truot %d/%d).", JOINT_TOPIC, misses, JOINT_MISS_LIMIT)
                if misses >= JOINT_MISS_LIMIT:
                    if self.restarts >= JOINT_MAX_BRIDGE_RESTARTS:
                        self.status = "lost"
                        self.lost.set()
                        self.logger.error("[JOINT] %s van mat sau %d lan khoi dong lai bridge -> huy episode.", JOINT_TOPIC, self.restarts)
                        return
                    self.restarts += 1
                    misses = 0
                    self.logger.warning("[JOINT] Khoi dong lai ros_gz_bridge (lan %d/%d).", self.restarts, JOINT_MAX_BRIDGE_RESTARTS)
                    try:
                        self._restart_bridge()
                    except Exception as exc:
                        self.logger.error("[JOINT] Khoi dong lai bridge that bai: %s", exc)
            if self._stop.wait(JOINT_WATCH_PERIOD_S):
                return


def new_csv_files_since(cfg: CollectorConfig, t0_epoch: float) -> List[Path]:
    """CSV trong ob_type_XX/ co mtime >= t0_epoch - slack (file do episode vua chay tao ra)."""
    found: List[Path] = []
    for subdir in sorted(cfg.dataset_root.glob("ob_type_*")):
        if not subdir.is_dir():
            continue
        for p in subdir.iterdir():
            if p.is_file() and p.suffix.lower() == ".csv" and not p.name.startswith("."):
                try:
                    if p.stat().st_mtime >= t0_epoch - NEW_FILE_MTIME_SLACK_S:
                        found.append(p)
                except OSError:
                    pass
    return found


def swing_labels_dead(path: Path) -> bool:
    """True neu >= DEAD_SWING_MAX_FRACTION so mau tren khong co val_alpha va val_beta deu = 0 (nhan swing khong ton tai)."""
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            idx = {name: header.index(name) for name in ("pos_z", "true_l", "val_alpha", "val_beta")}
            n_air = n_zero = 0
            for row in reader:
                try:
                    alt = -float(row[idx["pos_z"]])
                    if alt <= float(row[idx["true_l"]]) + DEAD_SWING_AIRBORNE_MARGIN_M:
                        continue
                    n_air += 1
                    if abs(float(row[idx["val_alpha"]])) < DEAD_SWING_EPS_RAD and abs(float(row[idx["val_beta"]])) < DEAD_SWING_EPS_RAD:
                        n_zero += 1
                except (ValueError, IndexError):
                    continue
    except (OSError, StopIteration, ValueError):
        return False
    return n_air >= DEAD_SWING_MIN_AIRBORNE_ROWS and (n_zero / n_air) >= DEAD_SWING_MAX_FRACTION


def quarantine_files(cfg: CollectorConfig, files: Sequence[Path], logger: logging.Logger, reason: str) -> None:
    """Chuyen file sang <dataset>/_quarantine_joint/ (ten khong doi) de collector khong dem chung."""
    dest = cfg.dataset_root / JOINT_QUARANTINE_DIR_NAME
    dest.mkdir(parents=True, exist_ok=True)
    for p in files:
        try:
            shutil.move(str(p), str(dest / p.name))
            logger.warning("[QUARANTINE] %s -> %s (%s)", p.name, JOINT_QUARANTINE_DIR_NAME, reason)
        except OSError as exc:
            logger.error("[QUARANTINE] Khong chuyen duoc %s: %s", p, exc)


# =============================================================================
# 3. QUAN LY 3 DICH VU NEN WSL2 (CHAY 1 LAN XUYEN SUOT PHIEN)
# =============================================================================

@dataclasses.dataclass
class PersistentServiceSpec:
    name: str
    pgid_file_wsl: str
    match_pattern: str
    inner_cmd: str
    log_filename: str


class PersistentWslServiceManager:
    """Khoi chay, giam sat va tat an toan 3 dich vu nen trong WSL2."""

    def __init__(self, cfg: CollectorConfig, logger: logging.Logger) -> None:
        self.cfg = cfg
        self.logger = logger
        self._procs: Dict[str, subprocess.Popen] = {}
        self._log_files: Dict[str, object] = {}

        ros_prefix = build_ros_env_prefix(cfg)
        self.specs: List[PersistentServiceSpec] = [
            PersistentServiceSpec(
                name="MicroXRCEAgent",
                pgid_file_wsl="/tmp/py_collect_xrce.pgid",
                match_pattern="[M]icroXRCEAgent",
                inner_cmd=(
                    f"{ros_prefix} && "
                    f"echo $$ > /tmp/py_collect_xrce.pgid && "
                    f"exec MicroXRCEAgent udp4 -p {cfg.xrce_port}"
                ),
                log_filename="service_1_xrce_agent.log",
            ),
            PersistentServiceSpec(
                name="ros_gz_bridge",
                pgid_file_wsl="/tmp/py_collect_gz_bridge.pgid",
                match_pattern="[p]arameter_bridge.*joint_state",
                inner_cmd=(
                    f"{ros_prefix} && "
                    f"echo $$ > /tmp/py_collect_gz_bridge.pgid && "
                    f"exec ros2 run ros_gz_bridge parameter_bridge "
                    f"'/world/default/model/x500_payload_0/joint_state"
                    f"@sensor_msgs/msg/JointState[gz.msgs.Model' "
                    f"--ros-args -r "
                    f"/world/default/model/x500_payload_0/joint_state:=/joint_states"
                ),
                log_filename="service_2_ros_gz_bridge.log",
            ),
            PersistentServiceSpec(
                name="px4_matlab_bridge",
                pgid_file_wsl="/tmp/py_collect_matlab_bridge.pgid",
                match_pattern="[p]x4_matlab_bridge.py",
                inner_cmd=(
                    f"{ros_prefix} && "
                    f"echo $$ > /tmp/py_collect_matlab_bridge.pgid && "
                    f"exec python3 -u ~/px4_matlab_bridge.py"
                ),
                log_filename=BRIDGE_LOG_FILENAME,
            ),
        ]

    @property
    def host_win_pids(self) -> Set[int]:
        """Tap Windows PID cua 3 tien trinh wsl.exe nen (de khong kill nham)."""
        return {p.pid for p in self._procs.values() if p.poll() is None}

    def start_all(self, stop_event: threading.Event) -> None:
        """Don ban cu (neu con sot) roi khoi chay tuan tu 3 dich vu, moi dich vu cho 2s."""
        self.logger.info("[SERVICES] Don dep cac ban cu cua 3 dich vu nen (neu con sot)...")
        self.stop_all()

        for idx, spec in enumerate(self.specs, start=1):
            if stop_event.is_set():
                raise InterruptedError("Nhan lenh dung trong khi khoi dong dich vu nen.")
            self.logger.info("[SERVICES %d/3] Khoi chay %s...", idx, spec.name)
            self._start_single(spec)

            self.logger.info(
                "[SERVICES %d/3] Cho %.1fs cho %s on dinh...",
                idx, self.cfg.service_settle_sec, spec.name,
            )
            if self._sleep_interruptible(self.cfg.service_settle_sec, stop_event):
                raise InterruptedError("Nhan lenh dung trong khi cho dich vu nen on dinh.")

            proc = self._procs[spec.name]
            if proc.poll() is not None:
                log_tail = self._read_log_tail(self.cfg.log_dir / spec.log_filename, 15)
                raise RuntimeError(
                    f"Dich vu {spec.name} thoat som (exit code={proc.returncode}).\n"
                    f"--- Log cuoi ---\n{log_tail}"
                )
            self.logger.info(
                "[SERVICES %d/3] %s dang chay on dinh (Win PID=%d).",
                idx, spec.name, proc.pid,
            )

    def ensure_all_alive(self, stop_event: threading.Event) -> None:
        """Kiem tra suc khoe 3 dich vu giua cac phien; khoi dong lai neu bi chet bat ngo."""
        for spec in self.specs:
            proc = self._procs.get(spec.name)
            if proc is None or proc.poll() is not None:
                self.logger.warning(
                    "[SERVICES] Phat hien %s da dung bat ngo -> dang khoi dong lai...",
                    spec.name,
                )
                self._stop_single(spec)
                self._start_single(spec)
                if self._sleep_interruptible(self.cfg.service_settle_sec, stop_event):
                    return
                if self._procs[spec.name].poll() is not None:
                    raise RuntimeError(f"Khong the khoi dong lai dich vu nen {spec.name}.")

    def restart_bridge(self, stop_event: threading.Event) -> None:
        """Khoi dong lai rieng ros_gz_bridge (joint_state -> /joint_states); 2 dich vu con lai giu nguyen."""
        spec = next(sp for sp in self.specs if sp.name == "ros_gz_bridge")
        self.logger.info("[SERVICES] Khoi dong lai %s...", spec.name)
        self._stop_single(spec)
        self._start_single(spec)
        self._sleep_interruptible(JOINT_BRIDGE_SETTLE_S, stop_event)
        proc = self._procs.get(spec.name)
        if proc is None or proc.poll() is not None:
            raise RuntimeError(f"Khong the khoi dong lai dich vu nen {spec.name}.")

    def stop_all(self) -> None:
        """Dung cac dich vu bang mot lenh WSL co timeout, sau do thu hoi process host."""
        kill_lines = ["set +e"]
        for spec in reversed(self.specs):
            kill_lines.extend(
                [
                    f"if [ -f '{spec.pgid_file_wsl}' ]; then "
                    f"PGID=$(tr -dc '0-9' < '{spec.pgid_file_wsl}'); "
                    "[ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ] && "
                    "kill -TERM -- \"-$PGID\" 2>/dev/null || true; fi",
                    f"pkill -TERM -f '{spec.match_pattern}' 2>/dev/null || true",
                ]
            )
        kill_lines.append(f"{build_ros_env_prefix(self.cfg)} && ros2 daemon stop >/dev/null 2>&1 || true")   # daemon ros2 do probe /joint_states mo
        kill_lines.append("sleep 0.4")
        for spec in reversed(self.specs):
            kill_lines.extend(
                [
                    f"if [ -f '{spec.pgid_file_wsl}' ]; then "
                    f"PGID=$(tr -dc '0-9' < '{spec.pgid_file_wsl}'); "
                    "[ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ] && "
                    "kill -KILL -- \"-$PGID\" 2>/dev/null || true; fi",
                    f"pkill -KILL -f '{spec.match_pattern}' 2>/dev/null || true",
                    f"rm -f '{spec.pgid_file_wsl}' 2>/dev/null || true",
                ]
            )

        self.logger.info("[SERVICES] Dang dung ca 3 dich vu trong mot lenh WSL...")
        try:
            run_wsl_bash(
                self.cfg.wsl_distro,
                "; ".join(kill_lines),
                timeout_sec=12.0,
            )
        except Exception as exc:
            self.logger.warning("[SERVICES] Lenh dung WSL that bai/qua han: %s", exc)

        for spec in reversed(self.specs):
            proc = self._procs.pop(spec.name, None)
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception as exc:
                        self.logger.warning(
                            "[SERVICES] Khong reap duoc wsl.exe cua %s: %s",
                            spec.name,
                            exc,
                        )

            fh = self._log_files.pop(spec.name, None)
            if fh is not None:
                try:
                    fh.close()
                except Exception as exc:
                    self.logger.warning(
                        "[SERVICES] Khong dong duoc log cua %s: %s",
                        spec.name,
                        exc,
                    )

    def _start_single(self, spec: PersistentServiceSpec) -> None:
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.cfg.log_dir / spec.log_filename
        log_fh = open(log_path, "w", encoding="utf-8", buffering=1)
        self._log_files[spec.name] = log_fh

        # CREATE_NEW_PROCESS_GROUP tren Windows giup Ctrl+C khong giet ngay 3 dich vu
        # truoc khi MATLAB Simulink kip tat an toan.
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

        cmd = [
            "wsl.exe",
            "-d",
            self.cfg.wsl_distro,
            "--",
            "setsid",
            "-w",
            "bash",
            "-lc",
            spec.inner_cmd,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self._procs[spec.name] = proc

    def _stop_single(self, spec: PersistentServiceSpec) -> None:
        kill_bash = (
            f"if [ -f '{spec.pgid_file_wsl}' ]; then "
            f"  PGID=$(tr -dc '0-9' < '{spec.pgid_file_wsl}'); "
            f"  if [ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ]; then "
            f"    kill -TERM -- \"-$PGID\" 2>/dev/null || true; "
            f"  fi; "
            f"fi; "
            f"pkill -TERM -f '{spec.match_pattern}' 2>/dev/null || true; "
            f"sleep 0.4; "
            f"if [ -f '{spec.pgid_file_wsl}' ]; then "
            f"  PGID=$(tr -dc '0-9' < '{spec.pgid_file_wsl}'); "
            f"  if [ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ]; then "
            f"    kill -KILL -- \"-$PGID\" 2>/dev/null || true; "
            f"  fi; "
            f"fi; "
            f"pkill -KILL -f '{spec.match_pattern}' 2>/dev/null || true; "
            f"rm -f '{spec.pgid_file_wsl}' 2>/dev/null || true"
        )
        try:
            run_wsl_bash(self.cfg.wsl_distro, kill_bash, timeout_sec=10.0)
        except Exception as exc:
            self.logger.warning("[SERVICES] Loi khi kill %s trong WSL2: %s", spec.name, exc)

        proc = self._procs.pop(spec.name, None)
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

        fh = self._log_files.pop(spec.name, None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    @staticmethod
    def _sleep_interruptible(seconds: float, stop_event: threading.Event) -> bool:
        return stop_event.wait(timeout=seconds)

    @staticmethod
    def _read_log_tail(path: Path, max_lines: int = 15) -> str:
        if not path.is_file():
            return "<khong co file log>"
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-max_lines:]) if lines else "<file log rong>"
        except Exception as exc:
            return f"<khong doc duoc log: {exc}>"


# =============================================================================
# 4. KIEM TRA & XOA SACH TIEN TRINH DO .SLX TAO RA (KHONG DUNG 3 DICH VU NEN)
# =============================================================================

# Pattern tuyet doi KHONG khop MicroXRCEAgent / parameter_bridge / px4_matlab_bridge.py
SLX_WSL_PROCESS_PATTERN = (
    "[g]z_stats_watcher|"
    "[r]un_px4_gz_collect|"
    "[p]x4_auto_arm|"
    "[p]x4-commander|"
    "[p]x4-listener|"
    "[m]ake px4_[s]itl|"
    "[s]itl_run|"
    "[b]in/px4([[:space:]]|$)|"
    "[g]z sim|"
    "[g]z-sim|"
    "[r]uby.*gz|"
    "[g]z topic -e -t .*/stats"
)

SLX_WSL_PGID_FILES = (
    "/tmp/px4_gz_collect.pgid",
    "/tmp/gz_stats_watcher.pgid",
)

SLX_WSL_TEMP_FILES = (
    "/tmp/gz_sync_stats.txt",
    "/tmp/gz_sync_stats.txt.tmp",
    "/tmp/px4_gz_collect.log",
    "/tmp/gz_stats_watcher.log",
    "/tmp/px4_gz_collect.pgid",
    "/tmp/gz_stats_watcher.pgid",
    "/tmp/px4_auto_arm.sh",
    "/tmp/px4_auto_arm_loop.sh",
    "/tmp/px4_auto_arm.log",
    "/tmp/px4_lock-*",
)


def build_slx_cleanup_bash_cmd() -> str:
    """Tao lenh bash diet toan bo tien trinh con do .slx tao ra (PGID + pkill TERM -> KILL)."""
    pgid_list = " ".join(SLX_WSL_PGID_FILES)
    tmp_list = " ".join(SLX_WSL_TEMP_FILES)
    return (
        "SELF_PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' '); "
        f"for f in {pgid_list}; do "
        "  if [ -f \"$f\" ]; then "
        "    PGID=$(tr -dc '0-9' < \"$f\"); "
        "    if [ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ] && [ \"$PGID\" != \"$SELF_PGID\" ]; then "
        "      kill -TERM -- \"-$PGID\" 2>/dev/null || true; "
        "    fi; "
        "  fi; "
        "done; "
        f"pkill -TERM -f '{SLX_WSL_PROCESS_PATTERN}' 2>/dev/null || true; "
        "sleep 0.8; "
        f"for f in {pgid_list}; do "
        "  if [ -f \"$f\" ]; then "
        "    PGID=$(tr -dc '0-9' < \"$f\"); "
        "    if [ -n \"$PGID\" ] && [ \"$PGID\" -gt 1 ] && [ \"$PGID\" != \"$SELF_PGID\" ]; then "
        "      kill -KILL -- \"-$PGID\" 2>/dev/null || true; "
        "    fi; "
        "  fi; "
        "done; "
        f"pkill -KILL -f '{SLX_WSL_PROCESS_PATTERN}' 2>/dev/null || true; "
        f"rm -f {tmp_list} 2>/dev/null || true"
    )


def list_remaining_slx_wsl_processes(distro: str) -> List[str]:
    """Liet ke cac tien trinh con do .slx tao ra van con song trong WSL2."""
    check_cmd = f"pgrep -af '{SLX_WSL_PROCESS_PATTERN}' 2>/dev/null || true"
    try:
        res = run_wsl_bash(distro, check_cmd, timeout_sec=10.0)
        return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def kill_remaining_slx_wsl_processes(distro: str) -> None:
    run_wsl_bash(distro, build_slx_cleanup_bash_cmd(), timeout_sec=15.0)


def cleanup_orphaned_windows_wsl_pids(
    pid_file: Path,
    protected_pids: Set[int],
    logger: logging.Logger,
) -> int:
    """
    Kiem tra file PID do simulink_run_callbacks.m ghi lai (%TEMP%/simulink_x500_wsl_host_pids.txt)
    va diet cac tien trinh wsl.exe mo coi (tru 3 PID dich vu nen dang bao ve).
    """
    if os.name != "nt" or not pid_file.is_file():
        return 0

    killed_count = 0
    try:
        raw = pid_file.read_text(encoding="utf-8", errors="ignore")
        pids = sorted({int(tok) for tok in raw.split() if tok.isdigit()})
    except Exception:
        pids = []

    for pid in pids:
        if pid <= 0 or pid in protected_pids:
            continue
        try:
            chk = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=5.0,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if '"wsl.exe"' in chk.stdout.lower():
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(pid), "/T"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                killed_count += 1
                logger.info("[CLEANUP] Da diet tien trinh host wsl.exe mo coi (PID=%d).", pid)
        except Exception:
            pass

    try:
        pid_file.unlink(missing_ok=True)
    except Exception:
        pass
    return killed_count


def verify_and_clean_episode_processes(
    cfg: CollectorConfig,
    protected_win_pids: Set[int],
    logger: logging.Logger,
    eng: Optional[object] = None,
    max_attempts: int = 3,
) -> bool:
    """
    Kiem tra xem toan bo tien trinh do phien .slx tao ra da bi xoa het chua.
    Neu chua -> xoa sach va xac minh lai (toi da max_attempts lan).
    """
    # 1. Kiem tra & don timer MATLAB con sot (neu engine dang mo)
    if eng is not None:
        try:
            leftover_timers = int(
                eng.eval(
                    "numel(timerfindall('Name','SimulinkGzSyncTimer')) + "
                    "numel(timerfindall('Name','SimulinkInitGuardTimer')) + "
                    "numel(timerfindall('Name','SimulinkAutoArmTimer')) + "
                    "numel(timerfindall('Name','SimulinkPostStopSaver'))",
                    nargout=1,
                )
            )
            if leftover_timers > 0:
                logger.warning(
                    "[CHECK] Con %d MATLAB timer cua callback -> dang dung va xoa...",
                    leftover_timers,
                )
                eng.eval(
                    "tmrs = [timerfindall('Name','SimulinkGzSyncTimer'), "
                    "timerfindall('Name','SimulinkInitGuardTimer'), "
                    "timerfindall('Name','SimulinkAutoArmTimer'), "
                    "timerfindall('Name','SimulinkPostStopSaver')]; "
                    "for k=1:numel(tmrs), try stop(tmrs(k)); catch, end; "
                    "try delete(tmrs(k)); catch, end; end;",
                    nargout=0,
                )
        except Exception as exc:
            logger.warning("[CHECK] Khong kiem tra duoc MATLAB timer: %s", exc)

    # 2. Don Windows wsl.exe mo coi do simulink_run_callbacks.m ghi PID
    cleanup_orphaned_windows_wsl_pids(cfg.simulink_win_pid_file, protected_win_pids, logger)

    # 3. Kiem tra & xoa tien trinh trong WSL2 (PX4, Gazebo, watcher, arm...)
    for attempt in range(1, max_attempts + 1):
        alive = list_remaining_slx_wsl_processes(cfg.wsl_distro)
        if not alive:
            if attempt == 1:
                logger.info("[CHECK OK] Toan bo tien trinh phien .slx da duoc xoa sach.")
            else:
                logger.info(
                    "[CHECK OK] Da xoa sach tien trinh sot lai sau lan don thu %d.",
                    attempt - 1,
                )
            return True

        logger.warning(
            "[CHECK] Phat hien %d tien trinh .slx chua tat (lan %d/%d): %s",
            len(alive),
            attempt,
            max_attempts,
            " | ".join(alive[:4]),
        )
        kill_remaining_slx_wsl_processes(cfg.wsl_distro)
        time.sleep(1.0)

    still_alive = list_remaining_slx_wsl_processes(cfg.wsl_distro)
    if still_alive:
        logger.error(
            "[CHECK FAIL] Van con tien trinh .slx chua diet duoc: %s",
            " | ".join(still_alive[:4]),
        )
        return False
    return True


# =============================================================================
# 5. DEM SO MAU THEO 6 QUY DAO (ob_type_01 .. ob_type_06)
# =============================================================================

def count_samples_per_trajectory(cfg: CollectorConfig) -> List[int]:
    """Dem so file du lieu hop le hien co trong ob_type_01 .. ob_type_06."""
    counts: List[int] = []
    exts = tuple(e.lower() for e in cfg.sample_extensions)
    for traj_idx in range(1, len(cfg.traj_target_counts) + 1):
        subdir = cfg.dataset_root / f"ob_type_{traj_idx:02d}"
        if not subdir.is_dir():
            counts.append(0)
            continue
        n_files = sum(
            1
            for p in subdir.iterdir()
            if p.is_file()
            and p.suffix.lower() in exts
            and not p.name.startswith(".")
            and not p.name.endswith(".tmp")
        )
        counts.append(n_files)
    return counts


def is_all_targets_reached(counts: Sequence[int], targets: Sequence[int]) -> bool:
    return all(c >= t for c, t in zip(counts, targets))


def select_next_incomplete_trajectory(counts: Sequence[int], targets: Sequence[int]) -> Optional[int]:
    """
    Chon chi so quy dao (1..6) chua du mau va co ty le hoan thanh thap nhat.
    Tra ve None neu ca 6 quy dao deu da du.
    """
    candidates: List[Tuple[float, int]] = []
    for idx, (cur, tgt) in enumerate(zip(counts, targets), start=1):
        if cur < tgt and tgt > 0:
            candidates.append((cur / float(tgt), idx))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][1]


def log_progress_table(
    cfg: CollectorConfig,
    counts: Sequence[int],
    logger: logging.Logger,
) -> None:
    logger.info("================ TIEN DO THU THAP DATASET ================")
    total_cur = 0
    total_tgt = 0
    for idx, (cur, tgt) in enumerate(zip(counts, cfg.traj_target_counts), start=1):
        name = cfg.traj_names[idx - 1] if idx - 1 < len(cfg.traj_names) else f"Traj{idx}"
        rem = max(0, tgt - cur)
        total_cur += min(cur, tgt)
        total_tgt += tgt
        logger.info(
            "  ob_type_%02d (%-13s): %4d / %4d | Con thieu: %4d",
            idx, name, cur, tgt, rem,
        )
    logger.info("  TONG TIEN DO            : %4d / %4d", total_cur, total_tgt)
    logger.info("==========================================================")


# =============================================================================
# 6. DIEU KHIEN MATLAB ENGINE & VONG DOI SIMULINK (.SLX)
# =============================================================================

class MatlabSimulinkRunner:
    """Quan ly phien MATLAB Engine, chay .slx va don dep an toan khi dung."""

    def __init__(self, cfg: CollectorConfig, logger: logging.Logger) -> None:
        self.cfg = cfg
        self.logger = logger
        self.eng = None
        self._active_start_future = None
        self._matlab_pid: Optional[int] = None
        self._matlab_unresponsive = False

    @property
    def matlab_unresponsive(self) -> bool:
        return self._matlab_unresponsive

    def start_matlab(self) -> None:
        try:
            import matlab.engine  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Chua cai dat MATLAB Engine API for Python.\n"
                "Cai bang lenh: pip install matlabengine\n"
                "Hoac chay trong thu muc MATLAB: "
                "cd \"<MATLAB_ROOT>\\extern\\engines\\python\" && python -m pip install ."
            ) from exc

        opts = "-desktop" if self.cfg.show_matlab_desktop else ""
        self.logger.info(
            "[MATLAB] Dang khoi dong MATLAB Engine (desktop=%s)...",
            self.cfg.show_matlab_desktop,
        )
        self.eng = (
            matlab.engine.start_matlab(opts) if opts else matlab.engine.start_matlab()
        )
        self._matlab_pid = int(self.eng.eval("feature('getpid')", nargout=1))
        self.logger.info("[MATLAB] Engine process PID=%d.", self._matlab_pid)
        self.eng.cd(str(self.cfg.project_dir), nargout=0)
        self.eng.addpath(str(self.cfg.project_dir), nargout=0)

        self.eng.eval("bdclose('all');", nargout=0)
        slx_escaped = str(self.cfg.slx_path).replace("'", "''")
        if self.cfg.show_matlab_desktop:
            self.eng.eval(f"open_system('{slx_escaped}');", nargout=0)
        else:
            self.eng.eval(f"load_system('{slx_escaped}');", nargout=0)

        mdl = self.cfg.model_name
        self.eng.eval(f"set_param(0, 'CurrentSystem', '{mdl}');", nargout=0)
        self.eng.eval(build_sdf_random_ranges_matlab_command(), nargout=0)
        self.eng.eval(
            build_collect_paths_matlab_command(self.cfg.param_script, self.cfg.dataset_root), nargout=0
        )
        self.eng.eval(build_gz_headless_matlab_command(self.cfg.gz_headless), nargout=0)
        self.logger.info("[MATLAB] Gazebo: %s.", "HEADLESS (khong GUI)" if self.cfg.gz_headless else "co GUI")
        self.eng.eval("simulink_run_callbacks('install_flip_monitor');", nargout=0)
        self.logger.info("[MATLAB] Da kiem tra khoi dau do telemetry/giam sat lat (RuntimeObject, khong dung Scope).")
        self.logger.info("[MATLAB] Da nap thanh cong mo hinh: %s", mdl)

    def run_single_episode(
        self,
        target_ob_type: int,
        stop_event: threading.Event,
        watchdog: Optional["JointStateWatchdog"] = None,
    ) -> Tuple[bool, str]:
        """
        Chay 1 luot mo phong file .slx va cho luu du lieu PostStopSaver hoan tat.
        Tra ve (completed_ok, status_message).
        """
        if self.eng is None:
            raise RuntimeError("MATLAB Engine chua duoc khoi dong.")

        mdl = self.cfg.model_name
        slx_escaped = str(self.cfg.slx_path).replace("'", "''")

        # 1. Dam bao mo hinh dang o trang thai stopped va don bien output cu.
        #    Cac bien tham so episode duoc dat = NaN lam moc: neu InitFcn that bai truoc khi simulink_run_callbacks.m
        #    cong bo tham so, read_episode_vars() se tra NaN thay vi gia tri cu cua episode truoc.
        sentinel_cmd = "".join(f"assignin('base', '{var}', NaN); " for var in MATLAB_EPISODE_VARS)
        self.eng.eval(
            f"if ~bdIsLoaded('{mdl}'), load_system('{slx_escaped}'); end; "
            f"set_param(0, 'CurrentSystem', '{mdl}'); "
            f"if ~strcmp(get_param('{mdl}','SimulationStatus'),'stopped'), "
            f"  set_param('{mdl}','SimulationCommand','stop'); pause(1.0); "
            f"end; "
            f"evalin('base', 'clear out raw_log val_log stop_reason'); "
            f"{sentinel_cmd}"
            f"assignin('base', 'py_forced_ob_type', double({target_ob_type}));",
            nargout=0,
        )
        if stop_event.is_set():
            return False, "Stopped by user during Simulink preparation"

        # 2. Bat dau Simulink o background de Ctrl+C duoc xu ly khi khoi tao/bien dich.
        self.logger.info(
            "[SIM] Bat dau chay %s (goi y quy dao uu tien: ob_type=%d)...",
            mdl, target_ob_type,
        )
        self._active_start_future = self.eng.set_param(
            mdl, "SimulationCommand", "start", background=True, nargout=0
        )

        t_init0 = time.monotonic()
        while not self._active_start_future.done():
            if stop_event.is_set():
                self.logger.warning("[SIM] Nhan lenh dung trong luc Simulink khoi tao -> dang huy...")
                self._cancel_pending_start("Ctrl+C trong Simulink startup")
                return False, "Stopped by user during Simulink startup"

            if (time.monotonic() - t_init0) > self.cfg.sim_init_timeout_sec:
                self.logger.error(
                    "[SIM] Simulink startup/init/compile qua thoi gian (%.0fs) -> dang huy...",
                    self.cfg.sim_init_timeout_sec,
                )
                self._cancel_pending_start("Simulink startup timeout")
                return False, "Simulink startup timeout"

            time.sleep(0.25)

        try:
            self._active_start_future.result()
        except Exception as exc:
            return False, f"Loi khi start Simulink: {exc}"
        finally:
            self._active_start_future = None

        # 3. Theo doi trang thai mo phong cho den khi 'stopped'
        t_run0 = time.monotonic()
        timed_out = False
        joint_lost = False
        if watchdog is not None:
            watchdog.start()
        while True:
            if stop_event.is_set():
                self.logger.warning("[SIM] Nhan lenh dung trong luc mo phong -> se tat an toan...")
                if watchdog is not None:
                    watchdog.stop()
                return False, "Stopped by user during run"

            if watchdog is not None and watchdog.lost.is_set():
                self.logger.error("[SIM] Mat %s -> dung mo phong som de khong lang phi thoi gian.", JOINT_TOPIC)
                joint_lost = True
                self._stop_simulink_model_only()
                break

            self.eng.eval("drawnow limitrate;", nargout=0)
            status = str(
                self.eng.get_param(mdl, "SimulationStatus", nargout=1)
            ).strip().lower()

            if status == "stopped":
                break

            if (time.monotonic() - t_run0) > self.cfg.sim_run_timeout_sec:
                timed_out = True
                self.logger.error(
                    "[SIM] Mo phong vuot qua thoi gian toi da (%.0fs) -> gui lenh stop...",
                    self.cfg.sim_run_timeout_sec,
                )
                self._stop_simulink_model_only()
                break

            time.sleep(self.cfg.sim_poll_interval_sec)

        if watchdog is not None:
            watchdog.stop()

        # 4. Cho timer SimulinkPostStopSaver (trong StopFcn) luu .mat va don dep xong
        self._wait_for_post_stop_saver(stop_event)

        if joint_lost:
            return False, f"JOINT_LOST: {JOINT_TOPIC} khong co du lieu sau {watchdog.restarts if watchdog else 0} lan khoi dong lai bridge"
        if timed_out:
            return False, "Simulation run timeout"
        return True, f"Hoan tat sau {time.monotonic() - t_run0:.1f}s"

    def read_episode_vars(self) -> Dict[str, float]:
        """Doc tham so ngau nhien cua episode vua chay tu Base Workspace (NaN neu khong doc duoc / chua duoc cong bo)."""
        values = {var: math.nan for var in MATLAB_EPISODE_VARS}
        if self.eng is None or self._matlab_unresponsive:
            return values
        for var in MATLAB_EPISODE_VARS:
            try:
                values[var] = float(self.eng.workspace[var])
            except Exception as exc:
                self.logger.warning("[MATLAB] Khong doc duoc bien %s tu Base Workspace: %s", var, exc)
        return values

    def _cancel_pending_start(self, reason: str) -> bool:
        future = self._active_start_future
        if future is None:
            return True

        try:
            if future.done():
                self._consume_start_future(future, reason)
                return True
        except Exception as exc:
            self.logger.warning("[MATLAB] Khong kiem tra duoc trang thai start future: %s", exc)

        try:
            cancel_accepted = bool(future.cancel())
            self.logger.info(
                "[MATLAB] Gui yeu cau huy lenh start (%s, accepted=%s).",
                reason, cancel_accepted,
            )
        except Exception as exc:
            self.logger.warning("[MATLAB] Loi khi huy lenh start (%s): %s", reason, exc)

        deadline = time.monotonic() + self.cfg.sim_start_cancel_timeout_sec
        while time.monotonic() < deadline:
            try:
                if future.done():
                    self._consume_start_future(future, reason)
                    return True
            except Exception as exc:
                self.logger.warning("[MATLAB] Engine mat ket noi trong luc huy start: %s", exc)
                break
            time.sleep(0.1)

        self._matlab_unresponsive = True
        self.logger.error(
            "[MATLAB] Lenh start van chua ket thuc sau %.1fs; se dong truc tiep MATLAB PID=%s "
            "va bo qua cac lenh MATLAB dang cho.",
            self.cfg.sim_start_cancel_timeout_sec,
            self._matlab_pid,
        )
        return False

    def _consume_start_future(self, future, reason: str) -> None:
        try:
            future.result(timeout=0)
        except Exception as exc:
            self.logger.info("[MATLAB] Lenh start da dung (%s): %s", reason, exc)
        finally:
            if self._active_start_future is future:
                self._active_start_future = None

    def _wait_for_post_stop_saver(self, stop_event: threading.Event) -> None:
        if self.eng is None:
            return
        time.sleep(0.35)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < self.cfg.post_stop_save_timeout_sec:
            if stop_event.is_set():
                return
            try:
                self.eng.eval("drawnow;", nargout=0)
                pending = int(
                    self.eng.eval(
                        "numel(timerfindall('Name', 'SimulinkPostStopSaver'))",
                        nargout=1,
                    )
                )
                if pending == 0:
                    return
            except Exception:
                return
            time.sleep(0.25)
        self.logger.warning(
            "[SIM] SimulinkPostStopSaver van chua ket thuc sau %.1fs.",
            self.cfg.post_stop_save_timeout_sec,
        )

    def _stop_simulink_model_only(self) -> None:
        if self.eng is None:
            return
        mdl = self.cfg.model_name
        try:
            if bool(self.eng.bdIsLoaded(mdl, nargout=1)):
                status = str(
                    self.eng.get_param(mdl, "SimulationStatus", nargout=1)
                ).strip().lower()
                if status != "stopped":
                    self.eng.set_param(
                        mdl, "SimulationCommand", "stop", nargout=0
                    )

            t0 = time.monotonic()
            while (time.monotonic() - t0) < 15.0:
                self.eng.eval("drawnow;", nargout=0)
                if not bool(self.eng.bdIsLoaded(mdl, nargout=1)):
                    break
                st = str(
                    self.eng.get_param(mdl, "SimulationStatus", nargout=1)
                ).strip().lower()
                if st == "stopped":
                    break
                time.sleep(0.25)
        except Exception as exc:
            self.logger.warning("[MATLAB] Loi khi dung mo hinh Simulink: %s", exc)

    def shutdown_and_clear_all(self) -> None:
        """
        Tat Simulink, goi cleanup callback, xoa toan bo timer & bien trong Base Workspace,
        dong .slx va thoat MATLAB Engine.
        """
        if self.eng is None:
            return

        self.logger.info("[SHUTDOWN] Dang tat Simulink, xoa sach bien workspace va dong MATLAB...")
        if self._matlab_unresponsive:
            self._force_close_matlab()
            return

        completed = threading.Event()
        shutdown_errors: List[Exception] = []

        def orderly_shutdown() -> None:
            try:
                self._shutdown_matlab_session()
            except Exception as exc:
                shutdown_errors.append(exc)
            finally:
                completed.set()

        shutdown_thread = threading.Thread(
            target=orderly_shutdown,
            name="MatlabOrderlyShutdown",
            daemon=True,
        )
        shutdown_thread.start()
        if not completed.wait(timeout=self.cfg.matlab_shutdown_timeout_sec):
            self._matlab_unresponsive = True
            self.logger.error(
                "[SHUTDOWN] MATLAB cleanup qua %.1fs; chuyen sang dong process co gioi han.",
                self.cfg.matlab_shutdown_timeout_sec,
            )
            self._force_close_matlab()
            return

        if self._matlab_unresponsive:
            self._force_close_matlab()
        elif shutdown_errors:
            self.logger.error("[SHUTDOWN] MATLAB orderly cleanup loi: %s", shutdown_errors[0])

    def _shutdown_matlab_session(self) -> None:
        if self.eng is None:
            return

        if self._active_start_future is not None:
            if not self._cancel_pending_start("shutdown"):
                return

        # 1. Dung mo phong Simulink
        self._stop_simulink_model_only()

        # 2. Goi simulink_run_callbacks('cleanup') neu ton tai tren path
        try:
            self.eng.eval(
                "if exist('simulink_run_callbacks', 'file') == 2, "
                "  try simulink_run_callbacks('cleanup'); catch, end; "
                "end;",
                nargout=0,
            )
        except Exception as exc:
            self.logger.warning("[SHUTDOWN] Khong goi duoc simulink_run_callbacks('cleanup'): %s", exc)

        # 3. Dung & xoa toan bo MATLAB timer, dong .slx, xoa sach bien workspace & persistent
        try:
            self.eng.eval(
                "tmrs = timerfindall; "
                "for k = 1:numel(tmrs), "
                "  try stop(tmrs(k)); catch, end; "
                "  try delete(tmrs(k)); catch, end; "
                "end; "
                "try bdclose('all'); catch, end; "
                "try evalin('base', 'clearvars; clear global;'); catch, end; "
                "try clear('functions'); catch, end;",
                nargout=0,
            )
            self.logger.info("[SHUTDOWN] Da dong Simulink va xoa sach bien/timer trong MATLAB.")
        except Exception as exc:
            self.logger.warning("[SHUTDOWN] Loi khi xoa bien trong MATLAB: %s", exc)

        # 4. Thoat MATLAB Engine
        try:
            self.eng.quit()
            self.logger.info("[SHUTDOWN] Da tat MATLAB Engine thanh cong.")
        except Exception as exc:
            self.logger.warning("[SHUTDOWN] Loi khi dong MATLAB Engine: %s", exc)
        finally:
            self.eng = None

    def _force_close_matlab(self) -> None:
        pid = self._matlab_pid
        if pid is not None and os.name == "nt":
            parent_pid = os.getpid()
            command = (
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
                "if ($null -eq $p) { exit 0 }; "
                f"if ($p.Name -ne 'MATLAB.exe' -or $p.ParentProcessId -ne {parent_pid}) {{ exit 3 }}; "
                f"Stop-Process -Id {pid} -Force -ErrorAction Stop"
            )
            try:
                result = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        command,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                if result.returncode == 0:
                    self.logger.warning(
                        "[SHUTDOWN] Da dong MATLAB.exe PID=%d sau khi xac minh dung process.",
                        pid,
                    )
                else:
                    self.logger.error(
                        "[SHUTDOWN] Khong dong duoc MATLAB PID=%d (exit=%d): %s",
                        pid, result.returncode, result.stderr.strip(),
                    )
            except Exception as exc:
                self.logger.error("[SHUTDOWN] Loi khi dong MATLAB PID=%d: %s", pid, exc)
        else:
            eng = self.eng
            quit_done = threading.Event()

            def quit_engine() -> None:
                try:
                    if eng is not None:
                        eng.quit()
                except Exception as exc:
                    self.logger.warning("[SHUTDOWN] MATLAB Engine quit loi: %s", exc)
                finally:
                    quit_done.set()

            threading.Thread(target=quit_engine, name="MatlabEmergencyQuit", daemon=True).start()
            if not quit_done.wait(timeout=5.0):
                self.logger.error("[SHUTDOWN] MATLAB Engine khong phan hoi lenh quit.")

        # Khong huy Engine/Future cua tien trinh MATLAB da chet (huy co the treo vo han -> Ctrl+C bi ket)
        _ABANDONED_MATLAB_OBJECTS.extend(o for o in (self.eng, self._active_start_future) if o is not None)
        self.eng = None
        self._active_start_future = None


# =============================================================================
# 7. DIEU PHOI CHINH & XU LY TIN HIEU DUNG AN TOAN (GRACEFUL SHUTDOWN)
# =============================================================================

def install_graceful_signal_handlers(
    stop_event: threading.Event,
    shutdown_started: threading.Event,
) -> None:
    """
    Bat Ctrl+C (SIGINT), SIGTERM va SIGBREAK (Windows) de KHONG dung dot ngot.
    Thiet lap co stop_event de vong lap chinh thuc hien quy trinh tat sach.
    """
    def _handler(signum: int, _frame: object) -> None:
        if not stop_event.is_set():
            stop_event.set()
            sys.stderr.write(
                f"\n[STOP] Da nhan tin hieu dung (signal={signum}). "
                "Dang tat MATLAB Simulink, xoa sach bien va don dep tien trinh — vui long cho...\n"
            )
            sys.stderr.flush()
        else:
            sys.stderr.write(
                "[STOP] Ctrl+C lan hai: bo qua lenh dang cho va bat dau don dep ngay.\n"
            )
            sys.stderr.flush()
            if not shutdown_started.is_set():
                raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handler)


def check_model_initfcn(slx_path: Path, param_stem: str) -> None:
    """The saved model's InitFcn runs after simulink_run_callbacks('init'); if it still names an older parameter file, that file overrides the V5 gains."""
    import html
    import zipfile
    with zipfile.ZipFile(slx_path) as z:
        xml = z.read("simulink/blockdiagram.xml").decode("utf-8", "ignore")
    m = re.search(r'<P Name="InitFcn">(.*?)</P>', xml, flags=re.S)
    init_fcn = html.unescape(m.group(1)) if m else ""
    if not re.search(rf"\b{re.escape(param_stem)}\b", init_fcn):
        raise ValueError(f"InitFcn of the SAVED {slx_path.name} is {init_fcn!r}, it must call {param_stem}. "
                         f"Edit it in Simulink (Model Properties > Callbacks > InitFcn) and SAVE the model (Ctrl+S), then Run again.")


def validate_config(cfg: CollectorConfig) -> None:
    for name, values in (
        ("RANDOM_PAYLOAD_MASS_RANGE_KG", RANDOM_PAYLOAD_MASS_RANGE_KG),
        ("RANDOM_ROPE_LENGTH_RANGE_M", RANDOM_ROPE_LENGTH_RANGE_M),
        ("RANDOM_PAYLOAD_LX_RANGE_M", RANDOM_PAYLOAD_LX_RANGE_M),
        ("RANDOM_PAYLOAD_LY_RANGE_M", RANDOM_PAYLOAD_LY_RANGE_M),
    ):
        _validate_random_range(name, values)
    if RANDOM_PAYLOAD_MASS_RANGE_KG[0] < 0.0:
        raise ValueError("RANDOM_PAYLOAD_MASS_RANGE_KG khong duoc co khoi luong am.")
    if RANDOM_ROPE_LENGTH_RANGE_M[0] <= 0.0:
        raise ValueError("RANDOM_ROPE_LENGTH_RANGE_M phai co min > 0.")

    if len(cfg.traj_target_counts) != 6:
        raise ValueError(
            f"traj_target_counts phai gom dung 6 phan tu (hien co {len(cfg.traj_target_counts)})."
        )
    if any(n < 0 for n in cfg.traj_target_counts):
        raise ValueError("Cac gia tri trong traj_target_counts phai >= 0.")
    if not cfg.slx_path.is_file():
        raise FileNotFoundError(f"Khong tim thay file Simulink .slx tai: {cfg.slx_path}")
    if CHECK_MODEL_INITFCN:
        check_model_initfcn(cfg.slx_path, Path(COLLECT_PARAM_FILE).stem)
    for matlab_file in REQUIRED_MATLAB_FILES:
        if not (cfg.project_dir / matlab_file).is_file():
            raise FileNotFoundError(f"Khong tim thay file MATLAB {matlab_file} trong {cfg.project_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrator thu thap du lieu Collect V5 (profile fast, giam sat /joint_states).")
    parser.add_argument(
        "--max-episodes", type=int, default=DEFAULT_MAX_EPISODES,
        help="Dung (tat an toan) sau N episode; 0 = chay den khi du mau (mac dinh %(default)s).",
    )
    parser.add_argument(
        "--gz-headless", action=argparse.BooleanOptionalAction, default=GZ_HEADLESS_DEFAULT,
        help="Tat (--gz-headless) / bat (--no-gz-headless) giao dien Gazebo (mac dinh %(default)s).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = CollectorConfig(gz_headless=args.gz_headless)
    logger = setup_logger(cfg.log_dir)
    stop_event = threading.Event()
    shutdown_started = threading.Event()
    install_graceful_signal_handlers(stop_event, shutdown_started)

    try:
        validate_config(cfg)
    except Exception as exc:
        logger.error("[INIT] Loi cau hinh: %s", exc)
        return 1

    logger.info("[MODE] COLLECT_MODE=%s -> %s | mp %s kg | lx, ly %s m | ring min %.3f m | concentric share %.2f | targets %s",
                COLLECT_MODE, cfg.dataset_root.name, RANDOM_PAYLOAD_MASS_RANGE_KG, RANDOM_PAYLOAD_LX_RANGE_M, RANDOM_ECC_MIN_M,
                RANDOM_ECC_ZERO_FRACTION, tuple(cfg.traj_target_counts))
    cfg.dataset_root.mkdir(parents=True, exist_ok=True)
    counts = count_samples_per_trajectory(cfg)
    log_progress_table(cfg, counts, logger)

    if is_all_targets_reached(counts, cfg.traj_target_counts):
        logger.info("[DONE] Ca 6 quy dao deu da du so mau muc tieu! Khong can chay them.")
        return 0

    service_mgr = PersistentWslServiceManager(cfg, logger)
    matlab_runner = MatlabSimulinkRunner(cfg, logger)
    exit_code = 0

    try:
        # BUOC 0: Don dep cac tien trinh .slx cu (neu con sot truoc khi bat dau)
        verify_and_clean_episode_processes(
            cfg, protected_win_pids=set(), logger=logger, eng=None
        )

        # BUOC 1: Chay 1 lan 3 dich vu nen WSL2 (moi dich vu cho 2s on dinh)
        service_mgr.start_all(stop_event)

        # BUOC 2: Khoi dong MATLAB Engine va nap file .slx
        if stop_event.is_set():
            raise InterruptedError("Nhan lenh dung truoc khi khoi dong MATLAB.")
        matlab_runner.start_matlab()

        # BUOC 3: Lap lai chay file .slx cho den khi du so mau cho ca 6 quy dao
        episode_idx = 0
        consecutive_no_save = 0

        while not stop_event.is_set():
            counts = count_samples_per_trajectory(cfg)
            if is_all_targets_reached(counts, cfg.traj_target_counts):
                logger.info("[DONE] Hoan tat thu thap du mau cho toan bo 6 quy dao!")
                log_progress_table(cfg, counts, logger)
                break

            next_ob = select_next_incomplete_trajectory(counts, cfg.traj_target_counts)
            assert next_ob is not None

            episode_idx += 1
            logger.info(
                "\n-------------------- PHIEN THU #%d --------------------",
                episode_idx,
            )

            # Dam bao 3 dich vu nen van dang song truoc khi chay .slx
            service_mgr.ensure_all_alive(stop_event)
            if stop_event.is_set():
                break

            if JOINT_RESTART_BRIDGE_EACH_EPISODE:
                try:
                    service_mgr.restart_bridge(stop_event)
                except Exception as exc:
                    logger.error("[SERVICES] Khong khoi dong lai duoc ros_gz_bridge truoc episode: %s", exc)
            watchdog = (
                JointStateWatchdog(cfg, logger, lambda: service_mgr.restart_bridge(stop_event))
                if JOINT_WATCH_ENABLE else None
            )
            counts_before = list(counts)
            bridge_offset = bridge_log_size(cfg)
            episode_t0 = time.time()
            sim_ok, sim_msg = matlab_runner.run_single_episode(next_ob, stop_event, watchdog)

            if stop_event.is_set():
                logger.info("[LOOP] Thoat vong lap thu thap de thuc hien tat an toan.")
                break

            if matlab_runner.matlab_unresponsive:
                logger.error(
                    "[ABORT] MATLAB khong phan hoi sau khi huy khoi dong; dung collector de tranh "
                    "gui them lenh vao Engine dang ket."
                )
                exit_code = 2
                break

            # Doc tham so ngau nhien cua episode ngay sau khi chay (truoc khi don dep), ke ca episode fail
            ep_vars = matlab_runner.read_episode_vars()

            # BUOC 4: Kiem tra va xoa sach cac tien trinh do .slx tao ra
            cleaned = verify_and_clean_episode_processes(
                cfg,
                protected_win_pids=service_mgr.host_win_pids,
                logger=logger,
                eng=matlab_runner.eng,
            )
            if not cleaned:
                logger.warning(
                    "[WARN] Con tien trinh .slx chua xoa het sau phien #%d.", episode_idx
                )

            # BUOC 4b (V4): loai file cua episode bi huy vi mat /joint_states, hoac co nhan swing = 0
            joint_check = watchdog.status if watchdog is not None else "off"
            joint_restarts = watchdog.restarts if watchdog is not None else 0
            new_files = new_csv_files_since(cfg, episode_t0)
            if new_files:
                if watchdog is not None and watchdog.lost.is_set():
                    quarantine_files(cfg, new_files, logger, f"{JOINT_TOPIC} lost")
                    joint_check = "lost"
                else:
                    dead_files = [p for p in new_files if swing_labels_dead(p)]
                    if dead_files:
                        quarantine_files(cfg, dead_files, logger, "val_alpha/val_beta = 0 tren khong")
                        joint_check = "dead_labels"
                        sim_ok = False
                        sim_msg = f"{sim_msg} | DEAD_LABELS: file swing = 0 da chuyen vao {JOINT_QUARANTINE_DIR_NAME}"

            # BUOC 5: Cap nhat tien do va kiem tra co sinh mau moi hay khong
            counts_after = count_samples_per_trajectory(cfg)
            deltas = [a - b for a, b in zip(counts_after, counts_before)]
            total_new = sum(max(0, d) for d in deltas)

            # Tham so + k cua episode (OK hay NO_SAVE): 1 dong log + 1 dong CSV
            k_first, k_median, k_max, n_k = read_episode_k(cfg, bridge_offset)
            result_label = "OK" if (sim_ok and total_new > 0) else "NO_SAVE"
            logger.info(
                "[EP #%d PARAMS] ob_type=%.0f (goi y %d) | mp=%.3f kg L=%.3f m lx=%+.1f mm ly=%+.1f mm | "
                "lam=%.1f phi=%.2f | t_takeoff=%.1f s v_target=%.2f a_target=%.2f | joint=%s (%d restart) | "
                "k_first=%.2f k_median=%.2f k_max=%.2f (%d cua so Freq)",
                episode_idx, ep_vars["ob_type"], next_ob, ep_vars["mp"], ep_vars["L"],
                1e3 * ep_vars["lx"], 1e3 * ep_vars["ly"], ep_vars["lamda_rol"], ep_vars["phi_rol"], ep_vars["takeoff_s"], ep_vars["traj_v_target"],
                ep_vars["traj_a_target"], joint_check, joint_restarts, k_first, k_median, k_max, n_k,
            )
            try:
                append_episode_params_csv(cfg, {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "episode": episode_idx,
                    "result": result_label,
                    "hint_ob_type": next_ob,
                    "ob_type": ep_vars["ob_type"],
                    "mp_kg": ep_vars["mp"],
                    "L_m": ep_vars["L"],
                    "lx_m": ep_vars["lx"],
                    "ly_m": ep_vars["ly"],
                    "att_ki_rol": ep_vars["att_ki_rol"],
                    "att_ki_pit": ep_vars["att_ki_pit"],
                    "att_lam_rol": ep_vars["lamda_rol"],
                    "att_phi_rol": ep_vars["phi_rol"],
                    "takeoff_s": ep_vars["takeoff_s"],
                    "traj_v_target": ep_vars["traj_v_target"],
                    "traj_a_target": ep_vars["traj_a_target"],
                    "joint_check": joint_check,
                    "joint_restarts": joint_restarts,
                    "k_first": k_first,
                    "k_median": k_median,
                    "k_max": k_max,
                    "n_k_windows": n_k,
                    "sim_msg": sim_msg,
                })
            except OSError as exc:
                logger.warning("[EP #%d] Khong ghi duoc %s: %s", episode_idx, EPISODE_PARAMS_CSV_NAME, exc)

            if sim_ok and total_new > 0:
                consecutive_no_save = 0
                gained_info = ", ".join(
                    f"ob_type_{i:02d} (+{d})"
                    for i, d in enumerate(deltas, start=1)
                    if d > 0
                )
                logger.info("[EP #%d OK] %s | Mau moi: %s", episode_idx, sim_msg, gained_info)
            else:
                consecutive_no_save += 1
                logger.warning(
                    "[EP #%d NO_SAVE] %s | Khong co mau moi (%d/%d lien tiep).",
                    episode_idx,
                    sim_msg,
                    consecutive_no_save,
                    cfg.max_consecutive_no_save_fails,
                )
                if consecutive_no_save >= cfg.max_consecutive_no_save_fails:
                    logger.error(
                        "[ABORT] Da %d phien lien tiep khong sinh mau moi -> dung de kiem tra.",
                        consecutive_no_save,
                    )
                    exit_code = 2
                    break

            log_progress_table(cfg, counts_after, logger)

            if args.max_episodes > 0 and episode_idx >= args.max_episodes:
                logger.info("[LIMIT] Da chay %d episode theo --max-episodes -> thoat de tat an toan.", episode_idx)
                break

            # Nghi ngan giua 2 phien (co the ngat ngay khi bam dung)
            if stop_event.wait(timeout=cfg.between_episode_pause_sec):
                break

    except KeyboardInterrupt:
        stop_event.set()
        logger.info("[STOP] Da nhan Ctrl+C lan hai; chuyen thang sang cleanup.")
        exit_code = 130
    except InterruptedError as exc:
        logger.info("[STOP] %s", exc)
        exit_code = 130
    except Exception as exc:
        logger.exception("[ERROR] Loi khong mong muon trong qua trinh thu thap: %s", exc)
        exit_code = 1
    finally:
        shutdown_started.set()
        # QUY TRINH TAT AN TOAN BAT BUOC (CHAY DU DUNG THUONG, CTRL+C HAY LOI):
        # 1. Tat Simulink, xoa sach bien trong MATLAB, dong MATLAB Engine
        logger.info("[SHUTDOWN] Pha 1/3: dung MATLAB/Simulink.")
        try:
            matlab_runner.shutdown_and_clear_all()
        except Exception:
            logger.exception("[SHUTDOWN] Loi khong mong muon khi tat MATLAB.")
        finally:
            # 2. Kiem tra va xoa sach moi tien trinh con do .slx tao ra (PX4/Gazebo/watcher)
            logger.info("[SHUTDOWN] Pha 2/3: don tien trinh PX4/Gazebo do episode tao ra.")
            try:
                verify_and_clean_episode_processes(
                    cfg,
                    protected_win_pids=service_mgr.host_win_pids,
                    logger=logger,
                    eng=None,
                )
            except Exception:
                logger.exception("[SHUTDOWN] Loi khi don tien trinh episode.")
            finally:
                # 3. Tat 3 dich vu nen WSL2 (bridge -> gz_bridge -> MicroXRCEAgent)
                logger.info("[SHUTDOWN] Pha 3/3: tat 3 dich vu nen WSL2.")
                try:
                    service_mgr.stop_all()
                except Exception:
                    logger.exception("[SHUTDOWN] Loi khi tat dich vu nen WSL2.")

                # 4. Xoa tham chieu bien Python noi bo
                del matlab_runner
                del service_mgr
                logger.info(
                    "[SHUTDOWN] Hoan tat tat MATLAB Simulink, xoa bien va don dep toan bo tien trinh."
                )

    if stop_event.is_set() and exit_code == 0:
        exit_code = 130
    return exit_code


if __name__ == "__main__":
    exit_status = main()
    if _ABANDONED_MATLAB_OBJECTS:
        # Con Engine MATLAB da bi kill cuong buc: de interpreter tu don co the treo -> thoat thang sau khi ghi het log
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_status)
    sys.exit(exit_status)
