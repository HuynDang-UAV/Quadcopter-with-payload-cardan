#!/usr/bin/env python3
"""
tcn_input_ablation.py - which TCN input drives the static tau_comp output? (read-only, offline replay)

Replays the ON flight through the deployed TcnStreamCore, once as flown and once per input group replaced by the values
of an OFF flight (aligned by time since take-off). If replacing a group restores the OFF-flight output, that group is
what the compensator really reacts to. Also reports the output sensitivity to a constant offset on sp_roll/sp_pitch.

Run from the project root (torch env):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\tcn_input_ablation.py <on_log.csv> <off_log.csv>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEPLOY_DIR = PROJECT_DIR / "Deploy" / "tcn_deploy"
ARMED_U1_MIN_N = 1.0
CRUISE_WINDOW_S = (13.0, 90.0)   # [s after take-off] window over which the output is averaged
MSG_COLS = ["time", "att_roll", "att_pitch", "att_yaw", "rate_p", "rate_q", "rate_r", "acc_x", "acc_y", "acc_z",
            "sp_roll", "sp_pitch", "tau_x", "tau_y", "tau_z", "u1N", "mp_hat", "true_l"]   # same order as eval_flight_log
GROUPS = {
    "as flown": [],
    "tau_x,y,z": ["tau_x", "tau_y", "tau_z"],
    "sp_roll,sp_pitch": ["sp_roll", "sp_pitch"],
    "att_roll,att_pitch": ["att_roll", "att_pitch"],
    "rate_p,q,r": ["rate_p", "rate_q", "rate_r"],
    "acc_x,y,z": ["acc_x", "acc_y", "acc_z"],
    "u1N": ["u1N"],
    "mp_hat": ["mp_hat"],
}
SP_OFFSETS_DEG = (0.3, -0.3)     # constant offsets added to sp_roll / sp_pitch for the sensitivity test
# ----------------------------------------------------------------------------------------------------------------------

sys.path.insert(0, str(PROJECT_DIR / "WSL File"))     # tcn_node.py lives in <project>/WSL File (copied to WSL)
from tcn_node import TcnStreamCore  # noqa: E402


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["tr"] = d.time - d.time.values[int(np.argmax(d.u1N.values > ARMED_U1_MIN_N))]
    return d


def replay(core: TcnStreamCore, d: pd.DataFrame) -> np.ndarray:
    msgs = d[MSG_COLS].to_numpy(dtype=np.float64)
    core.reset()
    return np.asarray([core.step(m)["tau"] for m in msgs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("on_log", type=Path)
    ap.add_argument("off_log", type=Path)
    args = ap.parse_args()
    on, off = load(args.on_log), load(args.off_log)
    core = TcnStreamCore(DEPLOY_DIR)
    mask = ((on.tr >= CRUISE_WINDOW_S[0]) & (on.tr <= CRUISE_WINDOW_S[1])).values
    m_off = ((off.tr >= CRUISE_WINDOW_S[0]) & (off.tr <= CRUISE_WINDOW_S[1])).values
    ref = replay(core, off)[m_off].mean(axis=0)
    print(f"OFF flight, replayed: tcn raw tau (x, y) = ({ref[0]:.3f}, {ref[1]:.3f}) N.m   (cruise mean)")
    for name, cols in GROUPS.items():
        d = on.copy()
        for c in cols:
            d[c] = np.interp(on.tr.values, off.tr.values, off[c].values)
        o = replay(core, d)[mask].mean(axis=0)
        print(f"ON flight, {name:18s} <- OFF values: tcn raw tau = ({o[0]:.3f}, {o[1]:.3f})")
    print("\nSensitivity: OFF flight with constant offset added to the attitude set-point")
    for dr, dp in [(0, 0)] + [(s, 0) for s in SP_OFFSETS_DEG] + [(0, s) for s in SP_OFFSETS_DEG]:
        d = off.copy()
        d["sp_roll"] += np.radians(dr)
        d["sp_pitch"] += np.radians(dp)
        o = replay(core, d)[m_off].mean(axis=0)
        print(f"  sp offset (roll {dr:+.1f}, pitch {dp:+.1f}) deg -> tau raw = ({o[0]:.3f}, {o[1]:.3f})")


if __name__ == "__main__":
    main()
