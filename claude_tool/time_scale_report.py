#!/usr/bin/env python3
"""
time_scale_report.py - measures how much faster the PX4/Gazebo plant clock runs than the Simulink clock (factor k).

    k = (PX4 seconds) / (Simulink seconds)      k = 1: in sync;  k > 1: Simulink runs slower than the plant.

Usage:
    python time_scale_report.py matlab_simulink_log/20261207/20261207_1601.csv [more.csv ...]
    python time_scale_report.py matlab_simulink_log/20261208/*.csv

For every flight CSV it prints
  * k_vel   : regression of d(pos)/dt_sim on the logged vel (x and y). Needs only the flight CSV (works on old logs).
  * k_px4   : from <stem>_time.csv/.json when present (collect_log time probe): PX4 clock span of the run divided by
              the Simulink duration. The run start/end are taken from the batched-callback regime of MATLAB
              (MATLAB services callbacks every ~0.25 s while the model runs); uncertainty about +/-2 %.
  * px4/wall: Gazebo real-time factor from the time probe (expected 1.000).
Read-only: nothing is written. Dataset episodes (Dataset_Simulink_Auto) have the same columns, so k_vel works there too.
"""
import json
import os
import sys

import numpy as np


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return {k: a[:, i] for i, k in enumerate(header)}


def _smooth(x, n=25):
    return np.convolve(x, np.ones(n) / n, mode="same")


def k_from_velocity(c, t_skip_start=25.0, t_skip_end=12.0):
    """Returns (k_x, k_y); nan where the signal has too little motion."""
    t = c["time"]
    dt = float(np.median(np.diff(t)))
    m = (t > t[0] + t_skip_start) & (t < t[-1] - t_skip_end)
    out = []
    for ax in ("x", "y"):
        p, v = _smooth(c["pos_" + ax]), _smooth(c["vel_" + ax])
        dp = np.gradient(p, dt)
        den = float(np.dot(v[m], v[m]))
        out.append(float(np.dot(dp[m], v[m]) / den) if den > 5.0 else float("nan"))
    return out[0], out[1]


def _slope(x, y):
    xc = x - x.mean()
    den = float(np.dot(xc, xc))
    return float(np.dot(xc, y - y.mean()) / den) if den > 0 else float("nan")


def k_from_time_probe(time_csv, time_json):
    """Returns dict(px4_per_wall, k_px4, run_wall_s) or None."""
    T = np.genfromtxt(time_csv, delimiter=",", skip_header=1)
    if T.ndim != 2 or T.shape[0] < 100:
        return None
    ml, px4, wall = T[:, 0], T[:, 1], T[:, 2]
    with open(time_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    sim_dur = float(meta["sim_t_end"]) - float(meta["sim_t_start"])
    gaps = np.where(np.diff(ml) > 0.1)[0]            # MATLAB callback batches while the model runs
    if gaps.size < 10 or sim_dur <= 0:
        return {"px4_per_wall": _slope(wall, px4), "k_px4": float("nan"), "run_wall_s": float("nan")}
    run_wall = float(wall[gaps[-1]] - wall[gaps[0]])
    run_px4 = float(px4[gaps[-1]] - px4[gaps[0]])
    return {"px4_per_wall": _slope(wall, px4), "k_px4": run_px4 / sim_dur, "run_wall_s": run_wall}


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    print(f"{'log':34s} {'sim_s':>6s} {'k_vel(x,y)':>12s} {'k_px4':>7s} {'px4/wall':>9s} {'run_wall_s':>10s}")
    for path in argv:
        if path.endswith("_time.csv"):
            continue
        try:
            c = _load(path)
            kx, ky = k_from_velocity(c)
        except Exception as e:                      # keep going over a list of logs
            print(f"{os.path.basename(path):34s} skipped: {e}")
            continue
        stem = path[:-4]
        tp = None
        if os.path.isfile(stem + "_time.csv") and os.path.isfile(stem + "_time.json"):
            try:
                tp = k_from_time_probe(stem + "_time.csv", stem + "_time.json")
            except Exception as e:
                print(f"  (time probe of {os.path.basename(path)} unreadable: {e})")
        k_px4 = f"{tp['k_px4']:.2f}" if tp else "-"
        rtf = f"{tp['px4_per_wall']:.3f}" if tp else "-"
        rw = f"{tp['run_wall_s']:.1f}" if tp else "-"
        print(f"{os.path.basename(path):34s} {c['time'][-1]:6.1f} {kx:5.2f},{ky:5.2f}  {k_px4:>7s} {rtf:>9s} {rw:>10s}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
