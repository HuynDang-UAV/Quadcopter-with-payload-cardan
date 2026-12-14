#!/usr/bin/env python3
"""
dataset_file_metrics.py - one row of flight-regime metrics per raw dataset CSV (read-only; first step of a dataset merge plan).

Scans every `ob_type_XX` sub-folder of the given dataset folders (folders starting with `_` such as `_quarantine` are skipped, like
preprocess_dataset_v3.py) and writes one CSV with, per file: the physical parameters (mp, L, lx, ly = median of true_*), duration, and
core-segment metrics (core = rows with altitude >= CORE_ALT_FRAC x median altitude): horizontal speed (mean, P95, max, fraction above
FAST_SPEED_MS), horizontal acceleration P95, tilt P95, payload swing P95 (from val_alpha/val_beta when the file has them),
attitude-torque mean/RMS (the static hook moment in the collection runs, no TCN in the loop) and mean thrust.

Run from the project root (training environment, needs pandas):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\dataset_file_metrics.py
        [--datasets Dataset_Simulink_Auto Dataset_Simulink_Auto_V2] [--out claude_tool\\compare_out\\dataset_file_metrics.csv] [--workers 12]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- PARAMETERS
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASETS = ["Dataset_Simulink_Auto", "Dataset_Simulink_Auto_V2"]
DEFAULT_OUT = PROJECT_DIR / "claude_tool" / "compare_out" / "dataset_file_metrics.csv"
DEFAULT_WORKERS = 12
EXCLUDED_DIR_PREFIX = "_"
CORE_ALT_FRAC = 0.85
ALT_FLOOR_FRAC = 0.5            # rows above this fraction of the maximum altitude enter the median altitude
FAST_SPEED_MS = 2.0
USE_COLS = ["time", "pos_z", "vel_x", "vel_y", "acc_x", "acc_y", "att_roll", "att_pitch", "tau_x", "tau_y", "u1N",
            "true_mp", "true_l", "true_lx", "true_ly", "val_alpha", "val_beta"]
# -----------------------------------------------------------------------------


def file_row(path: Path) -> dict:
    d = pd.read_csv(path, usecols=lambda c: c in USE_COLS)
    z = -d["pos_z"].to_numpy()
    zm = float(np.median(z[z > ALT_FLOOR_FRAC * z.max()])) if (z > 0).any() else float("nan")
    core = z >= CORE_ALT_FRAC * zm if np.isfinite(zm) else np.zeros(len(d), bool)
    c = d[core]
    row = {"dataset": path.parents[1].name, "ob_type": path.parent.name, "file": path.name, "n_rows": len(d),
           "dur_s": float(d["time"].iloc[-1] - d["time"].iloc[0]), "dt_s": float(d["time"].diff().median()),
           "mp": float(d["true_mp"].median()), "L": float(d["true_l"].median()),
           "lx": float(d["true_lx"].median()), "ly": float(d["true_ly"].median()), "alt_m": zm, "core_s": len(c) * float(d["time"].diff().median())}
    if len(c) < 10:
        return row
    v = np.hypot(c["vel_x"], c["vel_y"]).to_numpy()
    a = np.hypot(c["acc_x"], c["acc_y"]).to_numpy()
    tilt = np.degrees(np.hypot(c["att_roll"], c["att_pitch"]).to_numpy())
    row.update({"speed_mean": float(v.mean()), "speed_p95": float(np.percentile(v, 95)), "speed_max": float(v.max()),
                "frac_fast": float((v > FAST_SPEED_MS).mean()), "acc_p95": float(np.percentile(a, 95)),
                "tilt_p95_deg": float(np.percentile(tilt, 95)),
                "tau_x_mean": float(c["tau_x"].mean()), "tau_y_mean": float(c["tau_y"].mean()),
                "tau_rms": float(np.sqrt((c["tau_x"] ** 2 + c["tau_y"] ** 2).mean())), "u1N_mean": float(c["u1N"].mean())})
    if "val_alpha" in c and float(np.abs(c["val_alpha"]).max()) > 0:
        sw = np.degrees(np.hypot(c["val_alpha"], c["val_beta"]).to_numpy())
        row.update({"swing_p95_deg": float(np.percentile(sw, 95)), "swing_rms_deg": float(np.sqrt((sw ** 2).mean()))})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = ap.parse_args()
    files = []
    for ds in args.datasets:
        root = PROJECT_DIR / ds
        files += sorted(p for sub in root.iterdir() if sub.is_dir() and not sub.name.startswith(EXCLUDED_DIR_PREFIX)
                        for p in sub.glob("*.csv"))
    print(f"{len(files)} files in {args.datasets}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(file_row, files, chunksize=8), 1):
            rows.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
