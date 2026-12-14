#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fly_interleaved_tcn.py - TCN OFF / TCN ON flight campaign (SITL, closed loop), selectable flight mode.

Per flight:
  1. Headless MATLAB Engine starts the flight model. The model InitFcn runs InitParam_v2 (writes the Gazebo
     model.sdf) and tcn_run_callback('init') (MicroXRCEAgent, ros_gz_bridge, px4_matlab_bridge, tcn_node in WSL).
  2. As soon as the SDF update is confirmed (MATLAB diary line and/or model.sdf modification time),
     PX4 SITL + Gazebo are started WITH the Gazebo GUI (WSLg).
  3. When Simulink is running, the TCN environment is ready and PX4 prints "Ready for takeoff!" (+ delay),
     the TCN gate is set for this flight (tcn_comp_cfg(1) = 0 or 1) and `px4-commander arm` is sent.
  4. The flight ends by itself (Stop Simulation block -> StopFcn -> collect_log). The new log is validated
     (JSON tcn_comp_cfg(1) must match the planned condition) and counted.
  5. PX4/Gazebo/TCN environment are torn down before the next flight.

FLIGHT_MODE (see USER SETTINGS) decides the order: interleaved (OFF, ON, OFF, ON, ...), off_then_on,
on_then_off, off_only, on_only. Flying continues until every selected condition has RUNS_PER_CONDITION valid logs.
Failed / aborted / mislabelled flights are NOT counted; their log files are moved to
matlab_simulink_log/_aborted/ (never deleted) and the condition is flown again.

Ctrl+C is safe: the script stops Simulink, runs the WSL cleanup (PX4, Gazebo, TCN environment, orphan
wsl.exe hosts), closes MATLAB and writes the campaign manifest. Press Ctrl+C only once; further presses are
ignored while cleanup is running.

Run from the project root, in the conda env that has the MATLAB Engine (huyndang_3.9):
    python fly_interleaved_tcn.py --dry-run
    python fly_interleaved_tcn.py                                   # uses USER SETTINGS
    python fly_interleaved_tcn.py --mode on_only --runs-per-condition 3

Important settings are the USER SETTINGS block right below the imports (each has a command-line option);
rarely changed internals are in the ADVANCED block below it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# =============================================================================
# USER SETTINGS - the values you are expected to change (each has a command-line option)
# =============================================================================
CONDITIONS = ("off", "on")                 # TCN compensation gate: off = baseline B0, on = B0 + TCN
FLIGHT_MODES = ("interleaved", "off_then_on", "on_then_off", "off_only", "on_only")
FLIGHT_MODE = "on_only"                # interleaved : OFF, ON, OFF, ON, ... (fewest valid logs first)
                                           # off_then_on : all OFF flights, then all ON flights
                                           # on_then_off : all ON flights, then all OFF flights
                                           # off_only    : only TCN OFF flights
                                           # on_only     : only TCN ON flights
RUNS_PER_CONDITION = 3                     # valid logs required per selected condition
FIRST_CONDITION = "off"                    # interleaved mode only: condition flown first
MAX_RETRIES = 4                            # extra flights allowed for failed / rejected ones
READY_EXTRA_S = 5.0                       # wait after 'Ready for takeoff!' before arming ('ESC failure' otherwise)
SIM_RUN_TIMEOUT_S = 600.0                  # max wall time of one flight
MIN_SAMPLES = 3000                         # shorter logs are rejected (125 Hz -> 24 s)
GAZEBO_GUI = True                          # True: Gazebo window visible (WSLg); False: headless
MODEL = "Quad_Pay_SMC_Adaptive_TCN_V2"
DISTRO = "Ubuntu-22.04"
PX4_DIR = "~/PX4-Autopilot"

# =============================================================================
# ADVANCED - internals, rarely changed
# =============================================================================
DEFAULT_SDF_TIMEOUT_S = 180.0              # max wait for the SDF-updated confirmation after starting Simulink
DEFAULT_SIM_START_TIMEOUT_S = 240.0        # max wait for the Simulink start command (InitFcn + compile) to return
DEFAULT_GZ_TIMEOUT_S = 240.0               # max wait for PX4 ready + TCN environment ready
DEFAULT_POST_STOP_TIMEOUT_S = 60.0         # max wait for the log files after Simulink stopped
DEFAULT_ARM_RETRIES = 15
DEFAULT_ARM_PERIOD_S = 0.8                 # pause between arm attempts
DEFAULT_COOLDOWN_S = 8.0                   # pause between flights

# ---- Project layout ----------------------------------------------------------------------------------------------
LOG_ROOT_DIRNAME = "matlab_simulink_log"   # collect_log.m writes <this>/<yyyyMMdd>/<stamp>.csv/.json
ABORTED_DIRNAME = "_aborted"               # parking place for failed / partial / mislabelled logs
CAMPAIGN_LOG_DIRNAME = "collector_logs"    # campaign log, manifest and MATLAB diary
CAMPAIGN_LOG_PREFIX = "fly_campaign_"
DIARY_PREFIX = "fly_matlab_diary_"
STAMP_FORMAT = "%Y%m%d_%H%M%S"
TIME_LOG_STEM_SUFFIX = "_time"             # collect_log time-probe side files: <stem>_time.csv/.json
INITPARAM_FILE = "InitParam_v2.m"
SDF_PATH_REGEX = r"^\s*sdf_path\s*=\s*'([^']+)'"        # how the SDF path is read from INITPARAM_FILE
SDF_PATH_FALLBACK = (r"\\wsl.localhost\Ubuntu-22.04\home\drone\PX4-Autopilot\Tools\simulation\gz\models"
                     r"\x500_payload\model.sdf")
WSL_FILE_DIR_NAME = "WSL File"             # sub-folder of the project holding the files that are copied to WSL
REQUIRED_PROJECT_FILES = (INITPARAM_FILE, "collect_log.m", "tcn_run_callback.m", "update_x500_payload_sdf.m",
                          WSL_FILE_DIR_NAME + "/tcn_node.py",
                          WSL_FILE_DIR_NAME + "/px4_matlab_bridge.py")   # the model .slx is added at run time

# ---- Flight-log JSON (written by collect_log.m) ------------------------------------------------------------------
JSON_PARAMS_KEY = "params"
JSON_GATE_KEY = "tcn_comp_cfg"             # vector; element GATE_ENABLE_INDEX is the enable flag
JSON_ENABLE_KEY = "tcn_comp_enable"        # fallback scalar
JSON_SAMPLES_KEY = "n_samples"
JSON_T_END_KEY = "t_end"
FROZEN_PARAM_KEYS = ("tcn_gain_max", "k_ts", "sdf_mp", "l", "sdf_lx", "sdf_ly")   # must stay equal across flights

# ---- MATLAB workspace names, tokens, statuses --------------------------------------------------------------------
GATE_VAR = "tcn_comp_cfg"                  # base-workspace vector feeding the TCN gate Constant block
GATE_ENABLE_VAR = "tcn_comp_enable"        # scalar kept consistent with GATE_VAR for the JSON log
GATE_ENABLE_INDEX = 1                      # MATLAB (1-based) index of the enable flag inside GATE_VAR
COLLECTOR_APPDATA = "x500_collector_active"  # if set, InitParam_v2 skips the SDF write; removed at start
LOG_RETRY_TIMER_NAME = "collect_log_retry" # timer collect_log.m uses when `out` is not yet in the workspace
RUN_VARS_TO_CLEAR = "out raw_log val_log stop_reason"   # base-workspace leftovers removed before each start
TIME_PROBE_START_CALL = "collect_log('time_start')"
TIME_PROBE_STOP_CALL = "collect_log('time_stop')"
ENV_STOP_CALL = "tcn_run_callback('stop')"
SDF_DIARY_TOKEN = "model.sdf da ghi"       # printed by InitParam_v2.m after update_x500_payload_sdf
PX4_READY_TOKEN = "Ready for takeoff!"
SIM_STATUS_RUNNING = "running"
SIM_STATUS_STOPPED = "stopped"
SDF_MTIME_EPS_S = 1e-6                     # SDF counts as rewritten when mtime grows by more than this

# ---- MATLAB timeouts and poll periods [s] ------------------------------------------------------------------------
MATLAB_ENGINE_START_TIMEOUT_S = 240.0
MATLAB_ENGINE_CANCEL_WAIT_S = 20.0         # after Ctrl+C while the engine is still starting
MATLAB_CALL_TIMEOUT_S = 60.0               # default for a MATLAB call
MATLAB_QUICK_CALL_TIMEOUT_S = 30.0         # getpid, status, stop command
MATLAB_LOAD_MODEL_TIMEOUT_S = 180.0
MATLAB_DIARY_TIMEOUT_S = 20.0
MATLAB_TIME_PROBE_TIMEOUT_S = 40.0
MATLAB_GATE_READBACK_TIMEOUT_S = 20.0
MATLAB_TIMER_QUERY_TIMEOUT_S = 15.0
MATLAB_START_CANCEL_WAIT_S = 15.0          # wait for a cancelled start command before declaring the engine dead
MATLAB_STOP_WAIT_S = 30.0                  # wait for SimulationStatus == stopped after the stop command
MATLAB_SHUTDOWN_TIMEOUT_S = 90.0           # orderly shutdown budget before the process is force-closed
MATLAB_SHUTDOWN_CALL_TIMEOUT_S = 60.0
MATLAB_FORCE_CLOSE_TIMEOUT_S = 10.0
STOP_SETTLE_PAUSE_S = 1.0                  # MATLAB pause after stopping a model left over from a previous run
ABORT_PARTIAL_LOG_WAIT_S = 10.0            # after an aborted flight: wait for the partial log before parking it
POLL_MATLAB_FUTURE_S = 0.1
POLL_ENGINE_START_S = 0.25
POLL_CANCEL_S = 0.2
POLL_STOP_STATUS_S = 0.3
POLL_TIMER_S = 0.4

# ---- Flight-loop poll periods and notices [s] --------------------------------------------------------------------
POLL_SDF_S = 0.3
POLL_READY_S = 0.5
POLL_FLIGHT_S = 0.5
POLL_NEW_LOG_S = 0.5
LOG_SETTLE_S = 1.0                         # after the CSV appears, let the JSON finish
FLIGHT_PROGRESS_PERIOD_S = 30.0

# ---- WSL / PX4 / Gazebo ------------------------------------------------------------------------------------------
WSL_CMD_TIMEOUT_S = 30.0
WSL_WRITE_TIMEOUT_S = 20.0
WSL_PROBE_TIMEOUT_S = 10.0
WSL_REACHABLE_TIMEOUT_S = 40.0
WSL_PX4_CHECK_TIMEOUT_S = 20.0
WSL_LEFTOVER_TIMEOUT_S = 15.0
WSL_CLEANUP_TIMEOUT_S = 40.0
WSL_FALLBACK_KILL_TIMEOUT_S = 15.0
WSL_ARM_TIMEOUT_S = 25.0                   # python-side timeout of one arm-script call
HOST_TERMINATE_WAIT_S = 2.0
TASKKILL_TIMEOUT_S = 8.0
TOP_CPU_COUNT = 3                          # busiest WSL processes printed before each flight

PX4_LAUNCH_COMMAND = "make px4_sitl gz_x500_payload"
PX4_BIN_SUBPATH = "build/px4_sitl_default/bin"
PX4_ROOTFS_SUBPATH = "build/px4_sitl_default/rootfs"
PX4_COMMANDER_BIN = "px4-commander"
PX4_LISTENER_BIN = "px4-listener"
GZ_GUI_ENV_LINES = (                       # WSLg display environment for the Gazebo GUI
    'export DISPLAY="${DISPLAY:-:0}"',
    'export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"',
    'export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}"',
    "export QT_X11_NO_MITSHM=1",
    "export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA",
)
GZ_HEADLESS_LINE = "export HEADLESS=1"
GZ_GUI_LINE = "unset HEADLESS"

WSL_TMP_DIR = "/tmp"
WSL_PX4_LAUNCH_SH = WSL_TMP_DIR + "/run_px4_gz_collect.sh"    # same names as the collector, so its cleanups still apply
WSL_PX4_LOG = WSL_TMP_DIR + "/px4_gz_collect.log"
WSL_PX4_PGID = WSL_TMP_DIR + "/px4_gz_collect.pgid"
WSL_WATCHER_PGID = WSL_TMP_DIR + "/gz_stats_watcher.pgid"
WSL_TCN_ENV_PGID = WSL_TMP_DIR + "/tcn_env.pgid"
WSL_TCN_ENV_DIR = WSL_TMP_DIR + "/tcn_env"
WSL_ARM_SH = WSL_TMP_DIR + "/px4_auto_arm.sh"
WSL_CLEANUP_SH = WSL_TMP_DIR + "/fly_cleanup.sh"
WSL_ENV_READY_NAME = "ready"               # created by tcn_run_callback's WSL launcher when the environment is up
WSL_ENV_FAILED_NAME = "failed"
WSL_EXTRA_TMP_FILES = (WSL_TMP_DIR + "/gz_sync_stats.txt", WSL_TMP_DIR + "/gz_sync_stats.txt.tmp",
                       WSL_TMP_DIR + "/gz_stats_watcher.log", WSL_TMP_DIR + "/px4_lock-*")

PROC_PATTERN_SIM = ("[g]z_stats_watcher|[r]un_px4_gz_collect|[m]ake px4_[s]itl|[s]itl_run|[b]in/px4([[:space:]]|$)"
                    "|[g]z sim|[g]z-sim|[r]uby.*gz|[g]z topic -e -t .*/stats")
NODE_PROC_PATTERN = "[t]cn_node[a-z0-9_]*[.]py|[g]ru_node[a-z0-9_]*[.]py"   # tcn_node.py, tcn_node_v2d.py, tcn_node_v3.py, gru_node_v1.py
PROC_PATTERN_ENV = ("[M]icroXRCEAgent udp4 -p 8888|[r]os_gz_bridge/parameter_bridge|[p]x4_matlab_bridge[.]py"
                    "|" + NODE_PROC_PATTERN + "|[t]cn_env_run[.]sh")
PROC_PATTERN_LEFTOVER = "[b]in/px4|[g]z sim|[M]icroXRCEAgent|" + NODE_PROC_PATTERN   # dry-run report only
PROC_PATTERN_FALLBACK_KILL = ("[b]in/px4", "[g]z sim", "[t]cn_node[a-z0-9_]*[.]py", "[g]ru_node[a-z0-9_]*[.]py")        # used when the cleanup script cannot be written
CLEANUP_POLL_COUNT = 15                    # TERM / KILL wait loops of the cleanup script ...
CLEANUP_POLL_S = 0.2                       # ... and their period
ARM_CMD_TIMEOUT_S = 3                      # inside the arm script: timeout of each px4 command
ARM_VERIFY_DELAY_S = 0.35                  # inside the arm script: delay before verifying ARMED
ARM_OK_TOKEN = "ARM_STATUS=ARMED"          # also matches ARMED_ALREADY
CLEANUP_OK_TOKEN = "CLEANUP_OK"
CLEANUP_INCOMPLETE_TOKEN = "CLEANUP_INCOMPLETE"
WSL_OK_TOKEN = "WSL_OK"
PX4_BIN_OK_TOKEN = "PX4_BIN_OK"

# ---- Flight sanity checks (a flight that "armed" but never took off is detected, diagnosed and flown again) ------
WSL_DDS_PROFILE = WSL_TMP_DIR + "/fastdds_wsl.xml"   # written by tcn_run_callback.m (moves WSL DDS unicast ports away from Windows ROS 2)
ROS_SETUP_LINES = ("source /opt/ros/humble/setup.bash", "source ~/ros2_px4_ws/install/setup.bash",
                   "export FASTRTPS_DEFAULT_PROFILES_FILE=" + WSL_DDS_PROFILE)   # probes must use the same ports as the env
WSL_PROBE_SH = WSL_TMP_DIR + "/fly_probe.sh"      # prints one field of one message of a ROS 2 topic
WSL_DIAG_SH = WSL_TMP_DIR + "/fly_diag.sh"        # collects a diagnostic snapshot of the whole data chain
TOPIC_SIMULINK_STATE = "/simulink/tcn_in"         # published BY Simulink; its attitude/rate fields come from PX4 data
SIMULINK_STATE_FIELDS = slice(1, 7)               # roll, pitch, yaw, p, q, r inside that message (index 0 is time)
TOPIC_PX4_LOCAL_POSITION = "/fmu/out/vehicle_local_position"
PX4_Z_FIELD = "z"                                 # NED down [m]; negative = above ground
INPUT_CHECK_TIMEOUT_S = 60.0                      # PX4 data must reach the bridge AND Simulink within this time before arming
INPUT_CHECK_LOG_PERIOD_S = 6.0                    # progress line of the pre-arm check
WSL_BRIDGE_LOG = WSL_TCN_ENV_DIR + "/px4_bridge.log"
BRIDGE_LOG_TAIL_LINES = 3                         # last bridge lines inspected (it prints one status line every 5 s)
BRIDGE_DATA_TOKEN = "Freq |"                      # bridge status line when PX4 topics arrive ...
BRIDGE_DATA_TOPIC = "vehicle_attitude"            # ... and this topic must be among them
BRIDGE_WAIT_TOKEN = "Waiting for data"            # bridge status line when nothing arrives
BRIDGE_RESTART_AFTER_S = 15.0                     # bridge still 'Waiting for data' this long into the check -> restart the ROS side once
WSL_TCN_ENV_RUN_SH = WSL_TMP_DIR + "/tcn_env_run.sh"      # written by tcn_run_callback.m (not by this script)
WSL_TCN_ENV_STOP_SH = WSL_TMP_DIR + "/tcn_env_stop.sh"
ENV_RESTART_TIMEOUT_S = 30.0                      # python-side timeout of the stop / start calls
ENV_RESTART_HOLD_S = 2                            # the start call stays alive this long (a start call that returns at once left no process behind)
ENV_RESTART_VERIFY_DELAY_S = 4.0                  # after the start call, before listing the ROS-side processes
TAKEOFF_Z_NED_M = -1.0                            # 'drone left the ground' when z is below this
TAKEOFF_CHECK_TIMEOUT_S = 60.0                    # after arming: time allowed to leave the ground (re-arms meanwhile)
TAKEOFF_POLL_S = 2.0
TOPIC_ECHO_TIMEOUT_S = 8                          # inside the probe script: `timeout` of one ros2 topic echo
DIAG_LOG_TAIL_LINES = 12
DIAG_FILE_PREFIX = "fly_diag_"
FLOAT_REGEX = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

# ---- Console ----------------------------------------------------------------------------------------------------
LOG_TIME_FORMAT = "%H:%M:%S"
LOG_LINE_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
SEPARATOR_WIDTH = 70
MESSAGE_TAIL_CHARS = 300                   # PX4 log tail shown in failure messages
CLEANUP_TAIL_CHARS = 400
ECHO_CHARS = 80                            # truncation of MATLAB expressions / short probe outputs in messages

# ---- Derived constants (do not edit) -----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
CREATE_FLAGS = (
    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if os.name == "nt" else 0
)


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Cfg:
    project_dir: Path
    model: str
    distro: str
    px4_dir: str
    sdf_path_win: str
    runs_per_condition: int
    first: str
    mode: str
    max_retries: int
    ready_extra_s: float
    sdf_timeout_s: float
    sim_start_timeout_s: float
    gz_timeout_s: float
    sim_run_timeout_s: float
    post_stop_timeout_s: float
    arm_retries: int
    arm_period_s: float
    cooldown_s: float
    min_samples: int
    headless_gz: bool
    time_probe: bool
    dry_run: bool

    @property
    def targets(self) -> Dict[str, int]:
        return condition_targets(self.mode, self.runs_per_condition)

    @property
    def share(self) -> str:
        return "\\\\wsl.localhost\\%s" % self.distro

    @property
    def share_tmp(self) -> str:
        return self.share + WSL_TMP_DIR.replace("/", "\\")

    @property
    def gz_log_win(self) -> str:
        return self.share + WSL_PX4_LOG.replace("/", "\\")

    @property
    def env_ready_win(self) -> str:
        return self.share + (WSL_TCN_ENV_DIR + "/" + WSL_ENV_READY_NAME).replace("/", "\\")

    @property
    def env_failed_win(self) -> str:
        return self.share + (WSL_TCN_ENV_DIR + "/" + WSL_ENV_FAILED_NAME).replace("/", "\\")

    @property
    def log_root(self) -> Path:
        return self.project_dir / LOG_ROOT_DIRNAME

    @property
    def campaign_dir(self) -> Path:
        return self.project_dir / CAMPAIGN_LOG_DIRNAME


class Aborted(Exception):
    """User requested stop (Ctrl+C / SIGTERM)."""


class RunFailed(Exception):
    """This flight failed; the campaign may continue after cleanup.
    restart_matlab=True asks the campaign to rebuild the MATLAB engine before the next flight."""

    def __init__(self, message: str, restart_matlab: bool = False) -> None:
        super().__init__(message)
        self.restart_matlab = restart_matlab


# =============================================================================
# Small utilities
# =============================================================================
def setup_logger(log_dir: Path, stamp: str) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fly_campaign")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(LOG_LINE_FORMAT, LOG_TIME_FORMAT)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_dir / (CAMPAIGN_LOG_PREFIX + stamp + ".log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def read_win_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def parse_sdf_path(project_dir: Path) -> str:
    """Take the SDF path from InitParam_v2.m so the two never diverge."""
    txt = read_win_text(str(project_dir / INITPARAM_FILE))
    if txt:
        m = re.search(SDF_PATH_REGEX, txt, re.M)
        if m:
            return m.group(1)
    return SDF_PATH_FALLBACK


def count_logs(root: Path) -> Set[str]:
    """All flight CSVs (not time-probe side files, not parked ones) as a set of absolute paths."""
    out: Set[str] = set()
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if d.is_dir() and not d.name.startswith("_"):
            for f in d.glob("*.csv"):
                if not f.stem.endswith(TIME_LOG_STEM_SUFFIX):
                    out.add(str(f))
    return out


def condition_targets(mode: str, n: int) -> Dict[str, int]:
    """Valid logs wanted per condition for a flight mode."""
    targets = {c: n for c in CONDITIONS}
    if mode == "off_only":
        targets["on"] = 0
    elif mode == "on_only":
        targets["off"] = 0
    return targets


def next_condition(mode: str, counts: Dict[str, int], targets: Dict[str, int], first: str) -> Optional[str]:
    """Condition to fly next, or None when every target is reached."""
    pending = [c for c in CONDITIONS if counts[c] < targets[c]]
    if not pending:
        return None
    if mode == "interleaved":                     # fewest valid logs first; tie -> `first`
        return min(pending, key=lambda c: (counts[c], c != first))
    order = {"on_then_off": ("on", "off"), "off_then_on": ("off", "on")}.get(mode, CONDITIONS)
    return next(c for c in order if c in pending)


def plan_order(mode: str, n: int, first: str) -> List[str]:
    """Flight order if every flight succeeds."""
    targets = condition_targets(mode, n)
    counts = {c: 0 for c in CONDITIONS}
    order: List[str] = []
    while True:
        c = next_condition(mode, counts, targets, first)
        if c is None:
            return order
        counts[c] += 1
        order.append(c)


def validate_log(csv_path: Path, expect_on: bool, min_samples: int) -> Tuple[bool, str, dict]:
    js = csv_path.with_suffix(".json")
    if not js.is_file():
        return False, "no JSON next to the CSV", {}
    try:
        meta = json.loads(js.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, "JSON unreadable: %s" % exc, {}
    p = meta.get(JSON_PARAMS_KEY, {}) or {}
    cfg = p.get(JSON_GATE_KEY)
    en = cfg[GATE_ENABLE_INDEX - 1] if isinstance(cfg, list) and len(cfg) >= GATE_ENABLE_INDEX else p.get(JSON_ENABLE_KEY)
    info = {"n_samples": meta.get(JSON_SAMPLES_KEY), "t_end": meta.get(JSON_T_END_KEY),
            "tcn_comp_enable_json": en}
    info.update({k: p.get(k) for k in FROZEN_PARAM_KEYS})
    if en is None:
        return False, "JSON has neither %s nor %s" % (JSON_GATE_KEY, JSON_ENABLE_KEY), info
    if int(round(float(en))) != int(expect_on):
        return False, "JSON %s=%s but the planned condition was %s" % (
            JSON_ENABLE_KEY, en, CONDITIONS[1].upper() if expect_on else CONDITIONS[0].upper()), info
    n = meta.get(JSON_SAMPLES_KEY) or 0
    if n < min_samples:
        return False, "only %d samples (< %d): flight too short" % (n, min_samples), info
    return True, "ok", info


# =============================================================================
# WSL helpers
# =============================================================================
class Wsl:
    def __init__(self, cfg: Cfg, log: logging.Logger) -> None:
        self.cfg = cfg
        self.log = log
        self.hosts: List[subprocess.Popen] = []   # wsl.exe processes started by this script

    def run(self, bash: str, timeout: float = WSL_CMD_TIMEOUT_S, input_text: Optional[str] = None) -> Tuple[int, str]:
        cmd = ["wsl.exe", "-d", self.cfg.distro, "--", "bash", "-c", bash]
        try:
            r = subprocess.run(
                cmd, input=None if input_text is None else input_text.encode("utf-8"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                creationflags=CREATE_FLAGS,
            )
        except subprocess.TimeoutExpired:
            return 124, "timeout after %.0fs" % timeout
        except OSError as exc:
            return 127, str(exc)
        return r.returncode, r.stdout.decode("utf-8", errors="replace")

    def write_file(self, path: str, text: str, executable: bool = True) -> bool:
        text = text.replace("\r\n", "\n")
        rc, out = self.run("cat > %s%s" % (path, " && chmod +x " + path if executable else ""),
                           timeout=WSL_WRITE_TIMEOUT_S, input_text=text)
        if rc != 0:
            self.log.error("cannot write %s in WSL: %s", path, out.strip())
        return rc == 0

    def start_host(self, bash_login: str, name: str) -> subprocess.Popen:
        """Long-lived wsl.exe host (own Windows process group, no console window, stdin closed)."""
        p = subprocess.Popen(
            ["wsl.exe", "-d", self.cfg.distro, "--", "bash", "-lc", bash_login],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_FLAGS,
        )
        self.hosts.append(p)
        self.log.info("[WSL] host '%s' started (Windows PID %d).", name, p.pid)
        return p

    def kill_hosts(self) -> None:
        for p in self.hosts:
            try:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=HOST_TERMINATE_WAIT_S)
                    except subprocess.TimeoutExpired:
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=TASKKILL_TIMEOUT_S, creationflags=CREATE_FLAGS)
            except Exception:
                pass
        self.hosts = []

    # ---- scripts ------------------------------------------------------------
    def px4_gz_script(self) -> str:
        lines = ["#!/usr/bin/env bash"]
        lines += list(GZ_GUI_ENV_LINES)
        lines += [
            GZ_HEADLESS_LINE if self.cfg.headless_gz else GZ_GUI_LINE,
            "PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')",
            'echo "${PGID:-$$}" > %s' % WSL_PX4_PGID,
            "cd %s && exec %s" % (self.cfg.px4_dir, PX4_LAUNCH_COMMAND),
        ]
        return "\n".join(lines) + "\n"

    def arm_script(self) -> str:
        lines = [
            "#!/usr/bin/env bash",
            "set -u",
            "PX4_DIR=$(eval echo %s)" % self.cfg.px4_dir,
            'PX4_BIN="${PX4_DIR}/%s"' % PX4_BIN_SUBPATH,
            'CMD_BIN="${PX4_BIN}/%s"' % PX4_COMMANDER_BIN,
            'LST_BIN="${PX4_BIN}/%s"' % PX4_LISTENER_BIN,
            'if [ ! -x "$CMD_BIN" ]; then echo "ARM_ERR=missing_commander_bin:$CMD_BIN"; exit 2; fi',
            "PX4_PID=$(pgrep -n -x px4 2>/dev/null || pgrep -n -f 'bin/px4([[:space:]]|$)' 2>/dev/null || true)",
            'if [ -z "$PX4_PID" ]; then echo "ARM_ERR=px4_not_running"; exit 3; fi',
            'PX4_CWD=$(readlink -f "/proc/${PX4_PID}/cwd" 2>/dev/null || true)',
            'if [ -n "$PX4_CWD" ] && [ -d "$PX4_CWD" ]; then cd "$PX4_CWD" || true;',
            'elif [ -d "${PX4_DIR}/%s" ]; then cd "${PX4_DIR}/%s" || true; fi' % (PX4_ROOTFS_SUBPATH, PX4_ROOTFS_SUBPATH),
            "check_armed() {",
            '    local out=""',
            '    if [ -x "$LST_BIN" ]; then',
            '        out=$(timeout %d "$LST_BIN" vehicle_status -n 1 2>/dev/null || true)' % ARM_CMD_TIMEOUT_S,
            "        if echo \"$out\" | grep -Eq 'arming_state:[[:space:]]*2([^0-9]|$)'; then return 0; fi",
            "    fi",
            '    out=$(timeout %d "$CMD_BIN" status 2>/dev/null || true)' % ARM_CMD_TIMEOUT_S,
            "    if echo \"$out\" | grep -Eqi 'arming[[:space:]_]*state:[[:space:]]*ARMED'; then return 0; fi",
            "    return 1",
            "}",
            'if check_armed; then echo "%s_ALREADY"; exit 0; fi' % ARM_OK_TOKEN,
            'CMD_OUT=$(timeout %d "$CMD_BIN" arm 2>&1 || true)' % ARM_CMD_TIMEOUT_S,
            "sleep %s" % ARM_VERIFY_DELAY_S,
            'if check_armed; then echo "%s"; exit 0; fi' % ARM_OK_TOKEN,
            "sleep %s" % ARM_VERIFY_DELAY_S,
            'if check_armed; then echo "%s"; exit 0; fi' % ARM_OK_TOKEN,
            'echo "ARM_STATUS=NOT_ARMED"',
            'if [ -n "$CMD_OUT" ]; then echo "CMD_OUT=${CMD_OUT}"; fi',
            "exit 1",
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def cleanup_script() -> str:
        # PX4 + Gazebo (own PGID file + patterns) and the TCN ROS 2 side (own PGID file + patterns).
        pgid_files = " ".join((WSL_PX4_PGID, WSL_WATCHER_PGID, WSL_TCN_ENV_PGID))
        rm_files = " ".join((WSL_PX4_LOG, WSL_PX4_PGID, WSL_WATCHER_PGID, WSL_TCN_ENV_PGID,
                             WSL_TCN_ENV_DIR + "/" + WSL_ENV_READY_NAME, WSL_TCN_ENV_DIR + "/" + WSL_ENV_FAILED_NAME)
                            + WSL_EXTRA_TMP_FILES)
        lines = [
            "#!/usr/bin/env bash",
            "SELF_PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')",
            "PAT_SIM='%s'" % PROC_PATTERN_SIM,
            "PAT_ENV='%s'" % PROC_PATTERN_ENV,
            "FILES='%s'" % pgid_files,
            "send_pgid_sig() {",
            '    local sig="$1"; local f="$2"',
            '    if [ -f "$f" ]; then',
            "        local pgid",
            "        pgid=$(tr -dc '0-9' < \"$f\")",
            '        if [ -n "$pgid" ] && [ "$pgid" -gt 1 ] && [ "$pgid" != "$SELF_PGID" ]; then',
            '            kill "-$sig" -- "-$pgid" 2>/dev/null || true',
            "        fi",
            "    fi",
            "}",
            "any_alive() {",
            '    if pgrep -f "$PAT_SIM" >/dev/null 2>&1; then return 0; fi',
            '    if pgrep -f "$PAT_ENV" >/dev/null 2>&1; then return 0; fi',
            "    for f in $FILES; do",
            '        if [ -f "$f" ]; then',
            "            local pgid",
            "            pgid=$(tr -dc '0-9' < \"$f\")",
            '            if [ -n "$pgid" ] && [ "$pgid" -gt 1 ] && [ "$pgid" != "$SELF_PGID" ]; then',
            '                if kill -0 -- "-$pgid" 2>/dev/null; then return 0; fi',
            "            fi",
            "        fi",
            "    done",
            "    return 1",
            "}",
            "for f in $FILES; do send_pgid_sig TERM \"$f\"; done",
            'pkill -TERM -f "$PAT_SIM" 2>/dev/null || true',
            'pkill -TERM -f "$PAT_ENV" 2>/dev/null || true',
            "for _ in $(seq 1 %d); do any_alive || break; sleep %s; done" % (CLEANUP_POLL_COUNT, CLEANUP_POLL_S),
            "if any_alive; then",
            '    for f in $FILES; do send_pgid_sig KILL "$f"; done',
            '    pkill -KILL -f "$PAT_SIM" 2>/dev/null || true',
            '    pkill -KILL -f "$PAT_ENV" 2>/dev/null || true',
            "    for _ in $(seq 1 %d); do any_alive || break; sleep %s; done" % (CLEANUP_POLL_COUNT, CLEANUP_POLL_S),
            "fi",
            "rm -f %s 2>/dev/null || true" % rm_files,
            "if any_alive; then echo %s; pgrep -af \"$PAT_SIM|$PAT_ENV\" | cut -c1-140; exit 1; fi"
            % CLEANUP_INCOMPLETE_TOKEN,
            "echo %s" % CLEANUP_OK_TOKEN,
            "exit 0",
        ]
        return "\n".join(lines) + "\n"

    def probe_script(self) -> str:
        lines = ["#!/usr/bin/env bash"] + list(ROS_SETUP_LINES)
        lines.append("timeout %d ros2 topic echo \"$1\" --once --field \"$2\" 2>/dev/null" % TOPIC_ECHO_TIMEOUT_S)
        return "\n".join(lines) + "\n"

    def diag_script(self) -> str:
        lines = ["#!/usr/bin/env bash"] + list(ROS_SETUP_LINES) + [
            "echo '--- processes'; pgrep -af '%s|%s' | cut -c1-140" % (PROC_PATTERN_ENV, PROC_PATTERN_SIM),
            "echo '--- /simulink/att (bridge -> Simulink input)'; timeout %d ros2 topic echo /simulink/att --once 2>&1 | head -8"
            % TOPIC_ECHO_TIMEOUT_S,
            "echo '--- %s (Simulink -> WSL output)'; timeout %d ros2 topic echo %s --once 2>&1 | head -8"
            % (TOPIC_SIMULINK_STATE, TOPIC_ECHO_TIMEOUT_S, TOPIC_SIMULINK_STATE),
            "echo '--- /simulink/armed'; timeout %d ros2 topic echo /simulink/armed --once 2>&1 | head -4" % TOPIC_ECHO_TIMEOUT_S,
            "echo '--- vehicle_status'; timeout %d ros2 topic echo /fmu/out/vehicle_status --once 2>&1 "
            "| grep -E 'arming_state|nav_state:|failsafe'" % TOPIC_ECHO_TIMEOUT_S,
        ]
        for name in ("px4_bridge", "agent", "tcn_node"):
            lines.append("echo '--- %s.log'; tail -n %d %s/%s.log | cut -c1-260" % (name, DIAG_LOG_TAIL_LINES, WSL_TCN_ENV_DIR, name))
        lines.append("echo '--- px4/gazebo log'; tail -n %d %s | cut -c1-200" % (DIAG_LOG_TAIL_LINES, WSL_PX4_LOG))
        return "\n".join(lines) + "\n"

    def probe_floats(self, topic: str, field: str) -> List[float]:
        """Numbers of one field of one message (empty list when the topic is silent)."""
        rc, out = self.run("bash %s %s %s" % (WSL_PROBE_SH, topic, field), timeout=TOPIC_ECHO_TIMEOUT_S + WSL_PROBE_TIMEOUT_S)
        return [float(x) for x in re.findall(FLOAT_REGEX, out)] if rc == 0 else []

    def cleanup(self, why: str) -> bool:
        self.log.info("[WSL] cleanup (%s): PX4, Gazebo, TCN environment...", why)
        if not self.write_file(WSL_CLEANUP_SH, self.cleanup_script()):
            # last resort: plain pkill
            self.run("; ".join("pkill -KILL -f '%s'" % p for p in PROC_PATTERN_FALLBACK_KILL) + "; true",
                     timeout=WSL_FALLBACK_KILL_TIMEOUT_S)
            return False
        rc, out = self.run("bash " + WSL_CLEANUP_SH, timeout=WSL_CLEANUP_TIMEOUT_S)
        ok = CLEANUP_OK_TOKEN in out
        if not ok:
            self.log.warning("[WSL] cleanup incomplete: %s", out.strip()[-CLEANUP_TAIL_CHARS:])
        return ok

    def px4_log(self) -> str:
        txt = read_win_text(self.cfg.gz_log_win)
        if txt is not None:
            return txt
        rc, out = self.run("cat %s 2>/dev/null" % WSL_PX4_LOG, timeout=WSL_PROBE_TIMEOUT_S)
        return out if rc == 0 else ""

    def top_cpu(self) -> str:
        rc, out = self.run("ps -eo pcpu,comm --sort=-pcpu | head -%d | tail -%d | tr -s ' ' | tr '\\n' ';'"
                           % (TOP_CPU_COUNT + 1, TOP_CPU_COUNT), timeout=WSL_PROBE_TIMEOUT_S)
        return out.strip() if rc == 0 else "?"


# =============================================================================
# MATLAB (headless engine)
# =============================================================================
class Matlab:
    def __init__(self, cfg: Cfg, log: logging.Logger, stop: threading.Event) -> None:
        self.cfg = cfg
        self.log = log
        self.stop = stop
        self.eng = None
        self.pid: Optional[int] = None
        self.start_future = None
        self.dead = False                      # engine considered unresponsive
        self.diary_path = ""

    # ---- generic call with abort / timeout ----------------------------------
    def call(self, expr: str, nargout: int = 0, timeout: float = MATLAB_CALL_TIMEOUT_S, abortable: bool = True):
        fut = self.eng.eval(expr, nargout=nargout, background=True)
        t0 = time.monotonic()
        while not fut.done():
            if abortable and self.stop.is_set():
                fut.cancel()
                raise Aborted()
            if time.monotonic() - t0 > timeout:
                fut.cancel()
                raise RunFailed("MATLAB call timed out (%.0fs): %s" % (timeout, expr[:ECHO_CHARS]))
            time.sleep(POLL_MATLAB_FUTURE_S)
        return fut.result()

    def status(self) -> str:
        return str(self.call("get_param('%s','SimulationStatus')" % self.cfg.model, nargout=1,
                             timeout=MATLAB_QUICK_CALL_TIMEOUT_S, abortable=False)).strip().lower()

    # ---- life cycle ---------------------------------------------------------
    def start(self, diary_path: Path) -> None:
        try:
            import matlab.engine  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MATLAB Engine for Python is not installed in this interpreter (%s). "
                "Use the conda env that has it, e.g. 'conda activate huyndang_3.9'." % sys.executable) from exc
        self.log.info("[MATLAB] starting headless engine (no desktop)...")
        fut = matlab.engine.start_matlab(background=True)
        t0 = time.monotonic()
        while not fut.done():
            if self.stop.is_set():
                fut.cancel()
                end = time.monotonic() + MATLAB_ENGINE_CANCEL_WAIT_S
                while time.monotonic() < end and not fut.done():
                    time.sleep(POLL_CANCEL_S)
                if fut.done():
                    try:
                        fut.result().quit()
                    except Exception:
                        pass
                raise Aborted()
            if time.monotonic() - t0 > MATLAB_ENGINE_START_TIMEOUT_S:
                raise RuntimeError("MATLAB engine did not start within %.0f s" % MATLAB_ENGINE_START_TIMEOUT_S)
            time.sleep(POLL_ENGINE_START_S)
        self.eng = fut.result()
        self.pid = int(self.call("feature('getpid')", nargout=1, timeout=MATLAB_QUICK_CALL_TIMEOUT_S))
        self.log.info("[MATLAB] engine PID=%d", self.pid)

        proj = str(self.cfg.project_dir).replace("'", "''")
        mdl = self.cfg.model
        slx = str(self.cfg.project_dir / (mdl + ".slx")).replace("'", "''")
        self.call("cd('%s'); addpath('%s'); bdclose('all'); "
                  "if isappdata(0,'%s'), rmappdata(0,'%s'); end" % (proj, proj, COLLECTOR_APPDATA, COLLECTOR_APPDATA))
        self.call("load_system('%s'); set_param(0,'CurrentSystem','%s');" % (slx, mdl),
                  timeout=MATLAB_LOAD_MODEL_TIMEOUT_S)
        self.diary_path = str(diary_path)
        dp = self.diary_path.replace("'", "''")
        try:
            self.call("diary off; if exist('%s','file'), delete('%s'); end; diary('%s'); diary on;" % (dp, dp, dp),
                      timeout=MATLAB_DIARY_TIMEOUT_S)
        except RunFailed:
            self.log.warning("[MATLAB] diary could not be enabled; SDF update is detected from model.sdf mtime only.")
        if self.cfg.time_probe:
            try:
                self.call("try, %s; catch ME, fprintf('[fly] time probe not started: %%s\\n', ME.message); end"
                          % TIME_PROBE_START_CALL, timeout=MATLAB_TIME_PROBE_TIMEOUT_S)
            except RunFailed:
                self.log.warning("[MATLAB] %s timed out; continuing without time probe.", TIME_PROBE_START_CALL)
        self.log.info("[MATLAB] model '%s' loaded.", mdl)

    def prepare_run(self) -> None:
        mdl = self.cfg.model
        self.call("if ~strcmp(get_param('%s','SimulationStatus'),'%s'), "
                  "set_param('%s','SimulationCommand','stop'); pause(%s); end; "
                  "evalin('base','clear %s');" % (mdl, SIM_STATUS_STOPPED, mdl, STOP_SETTLE_PAUSE_S, RUN_VARS_TO_CLEAR))

    def begin_start(self) -> None:
        self.start_future = self.eng.set_param(self.cfg.model, "SimulationCommand", "start",
                                               background=True, nargout=0)

    def start_done(self) -> bool:
        return self.start_future is None or self.start_future.done()

    def start_result(self) -> None:
        fut, self.start_future = self.start_future, None
        if fut is not None:
            fut.result()

    def set_tcn_gate(self, on: bool) -> None:
        """Set the gate enable flag in the base workspace and push it into the running model."""
        mdl = self.cfg.model
        v = 1 if on else 0
        self.call("c = evalin('base','%s'); c(%d) = %d; assignin('base','%s',c); assignin('base','%s',%d); "
                  "set_param('%s','SimulationCommand','update');"
                  % (GATE_VAR, GATE_ENABLE_INDEX, v, GATE_VAR, GATE_ENABLE_VAR, v, mdl))
        back = float(self.call("evalin('base','%s(%d)')" % (GATE_VAR, GATE_ENABLE_INDEX), nargout=1,
                               timeout=MATLAB_GATE_READBACK_TIMEOUT_S))
        if int(round(back)) != v:
            raise RunFailed("%s(%d) read back %s, expected %d" % (GATE_VAR, GATE_ENABLE_INDEX, back, v))

    def diary_text_from(self, offset: int) -> str:
        try:
            with open(self.diary_path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                return f.read()
        except OSError:
            return ""

    def diary_size(self) -> int:
        try:
            return os.path.getsize(self.diary_path)
        except OSError:
            return 0

    def stop_model(self) -> None:
        """Stop the simulation (this triggers StopFcn: collect_log + tcn_run_callback('stop'))."""
        if self.eng is None or self.dead:
            return
        mdl = self.cfg.model
        fut = self.start_future
        if fut is not None and not fut.done():
            fut.cancel()
            end = time.monotonic() + MATLAB_START_CANCEL_WAIT_S
            while time.monotonic() < end and not fut.done():
                time.sleep(POLL_CANCEL_S)
            if not fut.done():
                self.dead = True
                self.log.error("[MATLAB] start command still blocked after cancel -> engine marked unresponsive.")
                return
        self.start_future = None
        try:
            self.call("if bdIsLoaded('%s') && ~strcmp(get_param('%s','SimulationStatus'),'%s'), "
                      "set_param('%s','SimulationCommand','stop'); end;" % (mdl, mdl, SIM_STATUS_STOPPED, mdl),
                      timeout=MATLAB_QUICK_CALL_TIMEOUT_S, abortable=False)
            t0 = time.monotonic()
            while time.monotonic() - t0 < MATLAB_STOP_WAIT_S:
                if self.status() == SIM_STATUS_STOPPED:
                    break
                time.sleep(POLL_STOP_STATUS_S)
        except Exception as exc:
            self.log.warning("[MATLAB] stop_model: %s", exc)

    def wait_post_stop(self, timeout: float) -> None:
        """Wait for the asynchronous collect_log retry timer to finish writing the log."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                n = int(self.call("numel(timerfindall('Name','%s'))" % LOG_RETRY_TIMER_NAME, nargout=1,
                                  timeout=MATLAB_TIMER_QUERY_TIMEOUT_S, abortable=False))
            except Exception:
                return
            if n == 0:
                return
            time.sleep(POLL_TIMER_S)

    def shutdown(self) -> None:
        if self.eng is None:
            return
        self.log.info("[MATLAB] shutting down (stop sim, %s, clear timers/variables, quit)...", ENV_STOP_CALL)
        if not self.dead:
            self.stop_model()
        if not self.dead:
            done = threading.Event()
            err: List[BaseException] = []

            def worker() -> None:
                try:
                    self.call("try, %s; catch, end; try, %s; catch, end; try, diary off; catch, end; "
                              "tmrs = timerfindall; for k = 1:numel(tmrs), try, stop(tmrs(k)); catch, end; "
                              "try, delete(tmrs(k)); catch, end; end; "
                              "try, bdclose('all'); catch, end; "
                              "try, evalin('base','clearvars; clear global;'); catch, end;"
                              % (ENV_STOP_CALL, TIME_PROBE_STOP_CALL),
                              timeout=MATLAB_SHUTDOWN_CALL_TIMEOUT_S, abortable=False)
                    self.eng.quit()
                except BaseException as exc:  # noqa: BLE001
                    err.append(exc)
                finally:
                    done.set()

            threading.Thread(target=worker, daemon=True, name="MatlabShutdown").start()
            if not done.wait(MATLAB_SHUTDOWN_TIMEOUT_S):
                self.dead = True
                self.log.error("[MATLAB] orderly shutdown exceeded %.0f s.", MATLAB_SHUTDOWN_TIMEOUT_S)
            elif err:
                self.log.warning("[MATLAB] shutdown error: %s", err[0])
        if self.dead:
            self.force_close()
        self.eng = None

    def force_close(self) -> None:
        pid = self.pid
        if pid is None or os.name != "nt":
            return
        ps = ("$p = Get-CimInstance Win32_Process -Filter 'ProcessId=%d'; if ($null -eq $p) { exit 0 }; "
              "if ($p.Name -ne 'MATLAB.exe' -or $p.ParentProcessId -ne %d) { exit 3 }; "
              "Stop-Process -Id %d -Force -ErrorAction Stop" % (pid, os.getpid(), pid))
        try:
            r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                               capture_output=True, text=True, timeout=MATLAB_FORCE_CLOSE_TIMEOUT_S,
                               creationflags=CREATE_FLAGS)
            self.log.warning("[MATLAB] force close PID %d -> exit %d %s", pid, r.returncode, r.stderr.strip())
        except Exception as exc:  # noqa: BLE001
            self.log.error("[MATLAB] force close failed: %s", exc)


# =============================================================================
# Campaign
# =============================================================================
class Campaign:
    def __init__(self, cfg: Cfg, log: logging.Logger, stop: threading.Event, stamp: str) -> None:
        self.cfg = cfg
        self.log = log
        self.stop = stop
        self.stamp = stamp
        self.wsl = Wsl(cfg, log)
        self.mat = Matlab(cfg, log, stop)
        self.runs: List[dict] = []
        self.valid: Dict[str, List[str]] = {c: [] for c in CONDITIONS}
        self.manifest_path = cfg.campaign_dir / (CAMPAIGN_LOG_PREFIX + stamp + ".json")
        self.frozen: Optional[dict] = None
        self._shutdown_done = False
        self.restart_matlab = False

    # ---- helpers -------------------------------------------------------------
    def nap(self, seconds: float) -> None:
        if self.stop.wait(seconds):
            raise Aborted()

    def check_abort(self) -> None:
        if self.stop.is_set():
            raise Aborted()

    def counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.valid.items()}

    def target_reached(self) -> bool:
        targets = self.cfg.targets
        return all(n >= targets[c] for c, n in self.counts().items())

    def dump_diagnostics(self, idx: int, reason: str) -> str:
        """Write a snapshot of the whole data chain to collector_logs/ and return its file name."""
        path = self.cfg.campaign_dir / ("%s%s_run%d.txt" % (DIAG_FILE_PREFIX, self.stamp, idx))
        rc, out = self.wsl.run("bash " + WSL_DIAG_SH, timeout=WSL_CLEANUP_TIMEOUT_S * 3)
        try:
            sim = self.mat.status() if self.mat.eng is not None and not self.mat.dead else "n/a"
        except Exception:  # noqa: BLE001
            sim = "n/a"
        try:
            path.write_text("reason: %s\nSimulink status: %s\n%s\n" % (reason, sim, out), encoding="utf-8")
            self.log.error("[DIAG] snapshot written to %s", path.name)
        except OSError as exc:
            self.log.warning("diagnostics not written: %s", exc)
        return path.name

    def bridge_state(self) -> str:
        """'data' = bridge receives PX4 topics, 'waiting' = bridge prints 'Waiting for data', 'unknown' = no usable line."""
        rc, out = self.wsl.run("tail -n %d %s 2>/dev/null" % (BRIDGE_LOG_TAIL_LINES, WSL_BRIDGE_LOG),
                               timeout=WSL_PROBE_TIMEOUT_S)
        if rc != 0:
            return "unknown"
        lines = [ln for ln in out.splitlines() if BRIDGE_DATA_TOKEN in ln or BRIDGE_WAIT_TOKEN in ln]
        if not lines:
            return "unknown"
        last = lines[-1]
        return "data" if (BRIDGE_DATA_TOKEN in last and BRIDGE_DATA_TOPIC in last) else "waiting"

    def restart_ros_side(self) -> None:
        """Stop and start the WSL ROS 2 side (agent, gz bridge, px4 bridge, tcn_node) with the scripts of tcn_run_callback.m.
        Two separate calls: the stop script kills every process whose command line mentions the run script."""
        rc, out = self.wsl.run("bash " + WSL_TCN_ENV_STOP_SH, timeout=ENV_RESTART_TIMEOUT_S)
        self.log.warning("[CHECK] ROS side stopped (rc=%d): %s", rc, out.strip()[-CLEANUP_TAIL_CHARS:])
        rc, out = self.wsl.run("nohup setsid bash %s >/dev/null 2>&1 </dev/null & sleep %d" % (WSL_TCN_ENV_RUN_SH, ENV_RESTART_HOLD_S),
                               timeout=ENV_RESTART_TIMEOUT_S)
        self.nap(ENV_RESTART_VERIFY_DELAY_S)
        _, out2 = self.wsl.run("pgrep -af '%s' | cut -c1-90" % PROC_PATTERN_ENV, timeout=WSL_PROBE_TIMEOUT_S)
        self.log.warning("[CHECK] ROS side started again (rc=%d); processes: %s", rc,
                         " | ".join(out2.strip().splitlines()) or "NONE")

    def check_simulink_inputs(self, idx: int) -> None:
        """Before arming, two stages (reported separately): (1) the WSL bridge receives PX4 topics, (2) Simulink publishes
        non-zero PX4 attitude/rate data. If (1) does not happen the ROS side is restarted once; still nothing -> diagnose."""
        t0 = time.monotonic()
        t_wait = t0                                   # start of the current 'bridge has no PX4 data' period
        t_note = t0 - INPUT_CHECK_LOG_PERIOD_S
        restarted = False
        stage = "bridge"
        while time.monotonic() - t0 < INPUT_CHECK_TIMEOUT_S:
            self.check_abort()
            now = time.monotonic()
            bridge = self.bridge_state()
            vals: List[float] = []
            if bridge == "data":
                if stage == "bridge":
                    stage = "simulink"
                    self.log.info("[CHECK] 1/2 WSL bridge receives PX4 data (%.0f s into the check).", now - t0)
                vals = self.wsl.probe_floats(TOPIC_SIMULINK_STATE, "data")[SIMULINK_STATE_FIELDS]
                if vals and any(v != 0.0 for v in vals):
                    self.log.info("[CHECK] 2/2 Simulink receives PX4 data (%s state fields non-zero).", TOPIC_SIMULINK_STATE)
                    return
            else:
                stage = "bridge"
                if not restarted and now - t_wait > BRIDGE_RESTART_AFTER_S:
                    self.log.warning("[CHECK] bridge got no PX4 data for %.0f s although PX4 is ready; restarting the ROS side "
                                     "once...", now - t_wait)
                    self.restart_ros_side()
                    restarted = True
                    t_wait = time.monotonic()
            if now - t_note >= INPUT_CHECK_LOG_PERIOD_S:
                t_note = now
                self.log.info("[CHECK] %.0f s: bridge=%s, Simulink state=%s%s", now - t0, bridge,
                              "non-zero" if (vals and any(v != 0.0 for v in vals)) else ("zero/silent" if bridge == "data" else "-"),
                              " (ROS side restarted)" if restarted else "")
            self.nap(TAKEOFF_POLL_S)
        where = ("the WSL bridge never received PX4 data (restart tried: %s)" % restarted if stage == "bridge"
                 else "Simulink publishes only zeros although the bridge receives PX4 data")
        self.dump_diagnostics(idx, where)
        raise RunFailed("PX4 data does not reach Simulink: " + where, restart_matlab=True)

    def arm_until_takeoff(self, idx: int) -> None:
        """Arm (re-arming when PX4 disarms itself) until the drone has left the ground."""
        cfg, log = self.cfg, self.log
        t0 = time.monotonic()
        armed_once = False
        while time.monotonic() - t0 < TAKEOFF_CHECK_TIMEOUT_S + cfg.arm_retries * cfg.arm_period_s:
            self.check_abort()
            rc, out = self.wsl.run("bash " + WSL_ARM_SH, timeout=WSL_ARM_TIMEOUT_S)
            ok = rc == 0 and ARM_OK_TOKEN in out
            text = " | ".join(out.strip().splitlines())[:MESSAGE_TAIL_CHARS]
            if ok and not armed_once:
                armed_once = True
                t0 = time.monotonic()                      # the takeoff clock starts at the first successful arm
                log.info("[ARM] armed: %s", text)
            elif ok and "ALREADY" not in out:
                log.warning("[ARM] PX4 had disarmed; re-armed: %s", text)
            elif not ok:
                log.warning("[ARM] not armed yet: %s", text)
            if armed_once:
                z = self.wsl.probe_floats(TOPIC_PX4_LOCAL_POSITION, PX4_Z_FIELD)
                if z and z[0] < TAKEOFF_Z_NED_M:
                    log.info("[CHECK] drone left the ground (z = %.1f m NED).", z[0])
                    return
            if self.mat.status() == SIM_STATUS_STOPPED:
                raise RunFailed("Simulink stopped right after arming")
            self.nap(TAKEOFF_POLL_S if armed_once else cfg.arm_period_s)
        self.dump_diagnostics(idx, "armed=%s but the drone did not leave the ground" % armed_once)
        raise RunFailed("drone %s" % ("did not take off after arming (Simulink not commanding?)" if armed_once
                                      else "could not be armed"), restart_matlab=armed_once)

    def save_manifest(self, state: str) -> None:
        data = {
            "state": state,
            "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
            "runs_per_condition": self.cfg.runs_per_condition,
            "mode": self.cfg.mode,
            "first": self.cfg.first,
            "targets": self.cfg.targets,
            "valid_counts": self.counts(),
            "valid_logs": self.valid,
            "runs": self.runs,
        }
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            self.log.warning("manifest not written: %s", exc)

    def move_to_aborted(self, paths: List[str], reason: str) -> List[str]:
        dest = self.cfg.log_root / ABORTED_DIRNAME
        dest.mkdir(parents=True, exist_ok=True)
        moved: List[str] = []
        for p in paths:
            src = Path(p)
            for f in src.parent.glob(src.stem + "*"):          # csv, json, *_time.csv, *_time.json
                try:
                    shutil.move(str(f), str(dest / f.name))
                    moved.append(f.name)
                except OSError as exc:
                    self.log.warning("cannot move %s: %s", f, exc)
        if moved:
            self.log.warning("[LOG] moved to %s/%s (%s): %s", LOG_ROOT_DIRNAME, ABORTED_DIRNAME, reason,
                             ", ".join(moved))
        return moved

    # ---- one flight ----------------------------------------------------------
    def fly_one(self, idx: int, cond: str) -> dict:
        cfg, log, mat, wsl = self.cfg, self.log, self.mat, self.wsl
        on = cond == CONDITIONS[1]
        rec = {"run": idx, "condition": cond, "status": "started",
               "t_wall_start": dt.datetime.now().isoformat(timespec="seconds")}
        self.runs.append(rec)
        before = count_logs(cfg.log_root)
        counts = self.counts()
        log.info("=" * SEPARATOR_WIDTH)
        log.info("FLIGHT %d | TCN %s | valid so far: %s", idx, cond.upper(),
                 " ".join("%s=%d/%d" % (c.upper(), counts[c], cfg.targets[c]) for c in CONDITIONS))
        log.info("=" * SEPARATOR_WIDTH)

        try:
            wsl.cleanup("pre-flight clean slate")
            log.info("[WSL] top CPU before flight: %s", wsl.top_cpu())
            if not wsl.write_file(WSL_PX4_LAUNCH_SH, wsl.px4_gz_script()):
                raise RunFailed("cannot write PX4 launch script")
            if not wsl.write_file(WSL_ARM_SH, wsl.arm_script()):
                raise RunFailed("cannot write arm script")
            if not (wsl.write_file(WSL_PROBE_SH, wsl.probe_script()) and wsl.write_file(WSL_DIAG_SH, wsl.diag_script())):
                raise RunFailed("cannot write probe/diagnostic scripts")
            # a stale 'ready' file from a previous run must not be mistaken for this run's
            wsl.run("rm -f %s/%s %s/%s" % (WSL_TCN_ENV_DIR, WSL_ENV_READY_NAME, WSL_TCN_ENV_DIR, WSL_ENV_FAILED_NAME),
                    timeout=WSL_PROBE_TIMEOUT_S)

            mat.prepare_run()
            try:
                sdf_mtime0 = os.stat(cfg.sdf_path_win).st_mtime
            except OSError:
                sdf_mtime0 = None
            diary_off = mat.diary_size()
            t_start = time.monotonic()

            # --- 1. start Simulink (InitFcn: InitParam_v2 -> SDF, tcn_run_callback('init')) -----
            log.info("[SIM] starting Simulink (InitFcn will update the SDF and start the TCN environment)...")
            mat.begin_start()

            # --- 2. wait for the SDF-updated log, then launch PX4 + Gazebo (GUI) ---------------
            how = None
            while how is None:
                self.check_abort()
                if SDF_DIARY_TOKEN in mat.diary_text_from(diary_off):
                    how = "MATLAB log line '%s'" % SDF_DIARY_TOKEN
                else:
                    try:
                        m = os.stat(cfg.sdf_path_win).st_mtime
                        if sdf_mtime0 is None or m > sdf_mtime0 + SDF_MTIME_EPS_S:
                            how = "model.sdf modification time"
                    except OSError:
                        pass
                if how is None:
                    if mat.start_done():
                        mat.start_result()   # raises if InitFcn failed
                        raise RunFailed("Simulink started but no SDF update was observed")
                    if time.monotonic() - t_start > cfg.sdf_timeout_s:
                        raise RunFailed("SDF update not confirmed within %.0f s" % cfg.sdf_timeout_s)
                    time.sleep(POLL_SDF_S)
            log.info("[SDF] update confirmed via %s (%.1f s after start).", how, time.monotonic() - t_start)

            log.info("[GZ] launching PX4 SITL + Gazebo (%s)...", "HEADLESS" if cfg.headless_gz else "with GUI")
            wsl.run("rm -f " + WSL_PX4_LOG, timeout=WSL_PROBE_TIMEOUT_S)
            px4_host = wsl.start_host(
                "chmod +x %s && exec setsid -w %s > %s 2>&1" % (WSL_PX4_LAUNCH_SH, WSL_PX4_LAUNCH_SH, WSL_PX4_LOG),
                "px4_gz")

            # --- 3. wait: Simulink running + env ready + 'Ready for takeoff!' ----------------
            env_ok = False
            t_gz = time.monotonic()
            ready_seen = False
            sim_running = False
            gate_set = False
            while True:
                self.check_abort()
                if px4_host.poll() is not None:
                    raise RunFailed("PX4/Gazebo host exited early (code %s). Log tail: %s" % (
                        px4_host.returncode, wsl.px4_log()[-MESSAGE_TAIL_CHARS:].strip()))
                if not mat.start_done():
                    if time.monotonic() - t_start > cfg.sim_start_timeout_s:
                        raise RunFailed("Simulink start did not finish within %.0f s" % cfg.sim_start_timeout_s)
                else:
                    if mat.start_future is not None:
                        mat.start_result()
                    if not sim_running:
                        st = mat.status()
                        if st == SIM_STATUS_RUNNING:
                            sim_running = True
                            log.info("[SIM] Simulink is running (%.1f s after start).", time.monotonic() - t_start)
                        elif st == SIM_STATUS_STOPPED:
                            raise RunFailed("Simulink stopped before takeoff (InitFcn/model error?)")
                    if sim_running and not gate_set:
                        mat.set_tcn_gate(on)
                        gate_set = True
                        log.info("[TCN] gate set for this flight: %s(%d) = %d (TCN %s).", GATE_VAR,
                                 GATE_ENABLE_INDEX, int(on), cond.upper())
                if not env_ok:
                    if os.path.isfile(cfg.env_failed_win):
                        raise RunFailed("TCN environment failed: %s" % (read_win_text(cfg.env_failed_win) or "").strip())
                    env_ok = os.path.isfile(cfg.env_ready_win)
                    if env_ok:
                        log.info("[TCN ENV] ready.")
                if not ready_seen and PX4_READY_TOKEN in wsl.px4_log():
                    ready_seen = True
                    log.info("[PX4] '%s' after %.1f s.", PX4_READY_TOKEN, time.monotonic() - t_gz)
                if ready_seen and env_ok and sim_running and gate_set:
                    break
                if time.monotonic() - t_gz > cfg.gz_timeout_s:
                    raise RunFailed("not ready after %.0f s (px4_ready=%s env=%s sim_running=%s)" % (
                        cfg.gz_timeout_s, ready_seen, env_ok, sim_running))
                time.sleep(POLL_READY_S)

            log.info("[ARM] waiting %.0f s after '%s' (avoids 'ESC failure detected')...", cfg.ready_extra_s,
                     PX4_READY_TOKEN)
            self.nap(cfg.ready_extra_s)
            if mat.status() != SIM_STATUS_RUNNING:
                raise RunFailed("Simulink is no longer running before arming")

            # --- 4. verify Simulink sees PX4, then arm until the drone has really left the ground ------------
            self.check_simulink_inputs(idx)
            self.arm_until_takeoff(idx)
            rec["t_armed_wall"] = dt.datetime.now().isoformat(timespec="seconds")

            # --- 5. fly until Simulink stops itself ----------------------------------------
            log.info("[FLIGHT] in progress (timeout %.0f s)...", cfg.sim_run_timeout_s)
            t_fly = time.monotonic()
            last_note = t_fly
            while True:
                self.check_abort()
                if mat.status() == SIM_STATUS_STOPPED:
                    break
                if px4_host.poll() is not None:
                    raise RunFailed("PX4/Gazebo host died during the flight")
                el = time.monotonic() - t_fly
                if el > cfg.sim_run_timeout_s:
                    raise RunFailed("flight exceeded %.0f s" % cfg.sim_run_timeout_s)
                if time.monotonic() - last_note > FLIGHT_PROGRESS_PERIOD_S:
                    last_note = time.monotonic()
                    log.info("[FLIGHT] %.0f s elapsed...", el)
                time.sleep(POLL_FLIGHT_S)
            log.info("[FLIGHT] Simulink stopped after %.0f s wall time.", time.monotonic() - t_fly)

            # --- 6. collect + validate the new log ------------------------------------------
            mat.wait_post_stop(cfg.post_stop_timeout_s)
            new: List[str] = []
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < cfg.post_stop_timeout_s:
                new = sorted(count_logs(cfg.log_root) - before)
                if new:
                    time.sleep(LOG_SETTLE_S)
                    new = sorted(count_logs(cfg.log_root) - before)
                    break
                self.nap(POLL_NEW_LOG_S)
            if not new:
                raise RunFailed("no new log file appeared after the flight")
            if len(new) > 1:
                log.warning("[LOG] %d new CSVs after one flight: %s", len(new), new)
            csv = Path(new[-1])
            ok, why, info = validate_log(csv, on, cfg.min_samples)
            rec.update({"csv": str(csv.relative_to(cfg.project_dir)), **info})
            if not ok:
                rec["status"] = "rejected"
                rec["reason"] = why
                log.error("[LOG] %s REJECTED: %s", csv.name, why)
                self.move_to_aborted(new, why)
                return rec
            frozen = {k: info.get(k) for k in FROZEN_PARAM_KEYS}
            if self.frozen is None:
                self.frozen = frozen
            elif frozen != self.frozen:
                log.warning("[LOG] frozen parameters differ from the first flight: %s vs %s", frozen, self.frozen)
                rec["frozen_params_changed"] = True
            rec["status"] = "valid"
            self.valid[cond].append(rec["csv"])
            counts = self.counts()
            log.info("[LOG] VALID %s (%s samples, t_end %.1f s). Counts: %s", csv.name, info.get("n_samples"),
                     float(info.get("t_end") or 0.0), " ".join("%s=%d" % (c.upper(), counts[c]) for c in CONDITIONS))
            return rec

        except Aborted:
            rec["status"] = "aborted"
            self._abort_flight_cleanup(rec, before, "aborted by user")
            raise
        except RunFailed as exc:
            rec["status"] = "failed"
            rec["reason"] = str(exc)
            if exc.restart_matlab:
                self.restart_matlab = True
            log.error("[RUN] flight %d failed: %s", idx, exc)
            self._abort_flight_cleanup(rec, before, str(exc))
            return rec
        finally:
            rec["t_wall_end"] = dt.datetime.now().isoformat(timespec="seconds")
            self.save_manifest("running")
            try:
                wsl.cleanup("post-flight")
                wsl.kill_hosts()
            except Exception as exc:  # noqa: BLE001
                log.warning("post-flight cleanup problem: %s", exc)

    def _abort_flight_cleanup(self, rec: dict, before: Set[str], reason: str) -> None:
        """Stop the model (this makes StopFcn write a partial log), then park that partial log."""
        if self.mat.eng is not None and not self.mat.dead:
            self.mat.stop_model()
            self.mat.wait_post_stop(ABORT_PARTIAL_LOG_WAIT_S)
        partial = sorted(count_logs(self.cfg.log_root) - before)
        if partial:
            self.move_to_aborted(partial, reason)
            rec["partial_logs_moved"] = [Path(p).name for p in partial]

    # ---- campaign loop -------------------------------------------------------
    def run(self) -> int:
        cfg, log = self.cfg, self.log
        targets = cfg.targets
        max_attempts = sum(targets.values()) + cfg.max_retries
        diary = cfg.campaign_dir / (DIARY_PREFIX + self.stamp + ".txt")
        try:
            self.mat.start(diary)
            attempts = 0
            while not self.target_reached():
                self.check_abort()
                if attempts >= max_attempts:
                    log.error("Attempt budget (%d) exhausted before reaching the target.", max_attempts)
                    break
                cond = next_condition(cfg.mode, self.counts(), targets, cfg.first)
                attempts += 1
                if self.restart_matlab:
                    log.warning("[MATLAB] rebuilding the engine after a flight that never got PX4 data / never took off...")
                    self.mat.shutdown()
                    self.mat = Matlab(cfg, log, self.stop)
                    self.mat.start(diary)
                    self.restart_matlab = False
                self.fly_one(attempts, cond)
                if not self.target_reached():
                    self.nap(cfg.cooldown_s)
            done = self.target_reached()
            counts = self.counts()
            log.info("CAMPAIGN %s (%s): valid %s, attempts=%d", "COMPLETE" if done else "INCOMPLETE", cfg.mode,
                     " ".join("%s=%d/%d" % (c.upper(), counts[c], targets[c]) for c in CONDITIONS), attempts)
            self.save_manifest("complete" if done else "incomplete")
            return 0 if done else 2
        except Aborted:
            log.warning("Stopped by user.")
            self.save_manifest("aborted")
            return 130
        except Exception as exc:  # noqa: BLE001
            log.exception("Campaign error: %s", exc)
            self.save_manifest("error")
            return 1

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self.log.info("[SHUTDOWN] closing MATLAB and WSL processes...")
        try:
            self.mat.shutdown()
        except Exception as exc:  # noqa: BLE001
            self.log.warning("[SHUTDOWN] MATLAB: %s", exc)
        try:
            self.wsl.cleanup("final")
        except Exception as exc:  # noqa: BLE001
            self.log.warning("[SHUTDOWN] WSL cleanup: %s", exc)
        self.wsl.kill_hosts()
        self.log.info("[SHUTDOWN] done.")


# =============================================================================
# Dry run, signals, CLI
# =============================================================================
def dry_run(cfg: Cfg, log: logging.Logger) -> int:
    problems = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal problems
        log.info("[%s] %s %s", "OK " if ok else "FAIL", name, detail)
        if not ok:
            problems += 1

    try:
        import matlab.engine  # type: ignore  # noqa: F401
        check("MATLAB Engine for Python", True, "(%s)" % sys.executable)
    except ImportError:
        check("MATLAB Engine for Python", False, "-> use the conda env huyndang_3.9 (interpreter: %s)" % sys.executable)
    for f in (cfg.model + ".slx",) + REQUIRED_PROJECT_FILES:
        check("project file " + f, (cfg.project_dir / f).is_file())
    wsl = Wsl(cfg, log)
    rc, out = wsl.run("echo " + WSL_OK_TOKEN, timeout=WSL_REACHABLE_TIMEOUT_S)
    check("WSL distro '%s' reachable" % cfg.distro, rc == 0 and WSL_OK_TOKEN in out, out.strip()[:ECHO_CHARS])
    rc, out = wsl.run("test -x %s/%s/%s && echo %s" % (cfg.px4_dir, PX4_BIN_SUBPATH, PX4_COMMANDER_BIN, PX4_BIN_OK_TOKEN),
                      timeout=WSL_PX4_CHECK_TIMEOUT_S)
    check("PX4 SITL build (%s)" % cfg.px4_dir, PX4_BIN_OK_TOKEN in out, "" if PX4_BIN_OK_TOKEN in out
          else "-> run '%s' once manually" % PX4_LAUNCH_COMMAND)
    check("WSL share readable", os.path.isdir(cfg.share_tmp), cfg.share)
    check("SDF file reachable", os.path.isfile(cfg.sdf_path_win), cfg.sdf_path_win)
    rc, out = wsl.run("pgrep -af '%s' | cut -c1-110" % PROC_PATTERN_LEFTOVER, timeout=WSL_LEFTOVER_TIMEOUT_S)
    stale = out.strip()
    log.info("[INFO] leftover PX4/Gazebo/TCN processes: %s", stale if stale else "none")
    if stale:
        log.warning("The campaign cleans these automatically (including a PX4 you started by hand).")
    log.info("[INFO] top CPU in WSL: %s", wsl.top_cpu())
    order = plan_order(cfg.mode, cfg.runs_per_condition, cfg.first)
    log.info("[PLAN] mode=%s: %d flights, order: %s", cfg.mode, len(order), " ".join(c.upper() for c in order))
    log.info("[PLAN] existing logs under %s: %d", cfg.log_root, len(count_logs(cfg.log_root)))
    log.info("Dry run finished: %s", "no problems" if problems == 0 else "%d problem(s)" % problems)
    return 0 if problems == 0 else 1


def install_signal_handlers(stop: threading.Event) -> None:
    def handler(signum, _frame) -> None:
        if not stop.is_set():
            stop.set()
            sys.stderr.write("\n[STOP] signal %s received: stopping Simulink, closing PX4/Gazebo/MATLAB. "
                             "Please wait; do not press Ctrl+C again.\n" % signum)
        else:
            sys.stderr.write("\n[STOP] cleanup already running, please wait...\n")

    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handler)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Interleaved TCN OFF/ON SITL flight campaign.")
    ap.add_argument("--runs-per-condition", type=int, default=RUNS_PER_CONDITION,
                    help="valid logs required per condition (default %(default)s)")
    ap.add_argument("--mode", choices=FLIGHT_MODES, default=FLIGHT_MODE, help="flight mode (default %(default)s)")
    ap.add_argument("--first", choices=CONDITIONS, default=FIRST_CONDITION,
                    help="interleaved mode: condition flown first (default %(default)s)")
    ap.add_argument("--max-retries", type=int, default=MAX_RETRIES,
                    help="extra flights allowed for failed/rejected ones (default %(default)s)")
    ap.add_argument("--ready-extra-s", type=float, default=READY_EXTRA_S,
                    help="wait after 'Ready for takeoff!' before arming (default %(default)s)")
    ap.add_argument("--sdf-timeout-s", type=float, default=DEFAULT_SDF_TIMEOUT_S)
    ap.add_argument("--sim-start-timeout-s", type=float, default=DEFAULT_SIM_START_TIMEOUT_S)
    ap.add_argument("--gz-timeout-s", type=float, default=DEFAULT_GZ_TIMEOUT_S, help="PX4 ready / TCN env ready timeout")
    ap.add_argument("--sim-run-timeout-s", type=float, default=SIM_RUN_TIMEOUT_S, help="max wall time of one flight")
    ap.add_argument("--post-stop-timeout-s", type=float, default=DEFAULT_POST_STOP_TIMEOUT_S)
    ap.add_argument("--arm-retries", type=int, default=DEFAULT_ARM_RETRIES)
    ap.add_argument("--arm-period-s", type=float, default=DEFAULT_ARM_PERIOD_S)
    ap.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S, help="pause between flights")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES, help="shorter logs are rejected")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--distro", default=DISTRO)
    ap.add_argument("--px4-dir", default=PX4_DIR)
    ap.add_argument("--headless-gz", action="store_true", help="run Gazebo without GUI (default: GAZEBO_GUI setting)")
    ap.add_argument("--no-time-probe", action="store_true", help="skip %s" % TIME_PROBE_START_CALL)
    ap.add_argument("--dry-run", action="store_true", help="check prerequisites and print the plan; fly nothing")
    return ap.parse_args(argv)


def build_cfg(a: argparse.Namespace) -> Cfg:
    return Cfg(
        project_dir=PROJECT_DIR, model=a.model, distro=a.distro, px4_dir=a.px4_dir,
        sdf_path_win=parse_sdf_path(PROJECT_DIR), runs_per_condition=a.runs_per_condition, first=a.first, mode=a.mode,
        max_retries=a.max_retries, ready_extra_s=a.ready_extra_s, sdf_timeout_s=a.sdf_timeout_s,
        sim_start_timeout_s=a.sim_start_timeout_s, gz_timeout_s=a.gz_timeout_s,
        sim_run_timeout_s=a.sim_run_timeout_s, post_stop_timeout_s=a.post_stop_timeout_s,
        arm_retries=a.arm_retries, arm_period_s=a.arm_period_s, cooldown_s=a.cooldown_s,
        min_samples=a.min_samples, headless_gz=a.headless_gz or not GAZEBO_GUI, time_probe=not a.no_time_probe, dry_run=a.dry_run,
    )


def main() -> int:
    cfg = build_cfg(parse_args())
    stamp = dt.datetime.now().strftime(STAMP_FORMAT)
    log = setup_logger(cfg.campaign_dir, stamp)
    if cfg.runs_per_condition < 1:
        log.error("--runs-per-condition must be >= 1")
        return 1
    if cfg.dry_run:
        return dry_run(cfg, log)

    stop = threading.Event()
    install_signal_handlers(stop)
    camp = Campaign(cfg, log, stop, stamp)
    log.info("Campaign: mode=%s, targets=%s, first=%s, model=%s", cfg.mode, cfg.targets, cfg.first, cfg.model)
    log.info("SDF path: %s", cfg.sdf_path_win)
    try:
        rc = camp.run()
    finally:
        camp.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
