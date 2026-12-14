#!/usr/bin/env python3
"""
run_v3_ablation.py   (claude_tool/)
Runs the V3 ablation matrix sequentially: train_tcn_v3.py once per (configuration, seed).

  A0  v2 recipe            : no drag correction, no velocity input, no mask
  A1  + drag (H1)          : drag-corrected T_psi + v_psi inputs, no mask
  A2  + mask (H3)          : no drag, sp_roll/sp_pitch hidden from the encoder
  A3  + drag + mask        : both

Run from the project root (conda env torch_gpu):
    python claude_tool\\run_v3_ablation.py [--seeds 42 43 44] [--only A0 A3] [--workers 2] [--epochs 50] [--dry-run]

A run whose out_dir already holds eval_summary_v3.json is skipped, so the script can be
interrupted (Ctrl+C) and restarted. Seed-major order: every configuration gets seed 1 before
any gets seed 2, so a partial matrix is always balanced.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ============================== PARAMETERS ==============================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = PROJECT_ROOT / "Training" / "train_tcn_v3.py"
OUT_ROOT = PROJECT_ROOT / "Training" / "checkpoints_v3_ablation"      # new folder: never touches checkpoints_v2c / checkpoints_v3
DATASET_FILE = "norm_dataset.npz"
STATS_FILE = "norm_stats.json"
SUMMARY_FILE = "eval_summary_v3.json"                                  # written by train_tcn_v3.py at the end of a run
LOG_FILE = "train.log"
DEFAULT_SEEDS = (42,)
DEFAULT_WORKERS = 2          # concurrent training processes: one run uses ~42 % of the GPU and ~2.8 GB VRAM (8 GB card -> max 2)
DEFAULT_EPOCHS = 35          # forwarded as --epochs (cosine schedule shrinks with it); 0 = keep the train_tcn_v3.py default
MASK_NONE = ("none",)
MASK_SP = ("sp_roll", "sp_pitch")
DATASET_DRAG = PROJECT_ROOT / "Training" / "norm_dataset_v3"           # 21 inputs (drag-corrected T_psi + v_psi_x/y)
DATASET_NODRAG = PROJECT_ROOT / "Training" / "norm_dataset_v3_nodrag"  # 19 inputs (v2 layout)
# name -> (dataset dir, mask features)
CONFIGS = {
    "A0": (DATASET_NODRAG, MASK_NONE),
    "A1": (DATASET_DRAG, MASK_NONE),
    "A2": (DATASET_NODRAG, MASK_SP),
    "A3": (DATASET_DRAG, MASK_SP),
}
COMMON_TRAIN_ARGS = ()                                                 # report figures are ALWAYS written (never pass --no_figures here)
BEST_CKPT_FILE = "best_tcn_v3.pt"                                      # resumed by --figures-only
NO_RESUME_TOKEN = "none"                                               # train_tcn_v3.py has a default RESUME_CHECKPOINT; every matrix run starts from scratch
CHILD_ENV = {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
ABOVE_NORMAL_PRIORITY_FLAG = 0x00008000                                # Windows ABOVE_NORMAL_PRIORITY_CLASS
# =======================================================================


def build_command(name: str, seed: int, extra_args: list) -> tuple:
    dataset_dir, mask = CONFIGS[name]
    out_dir = OUT_ROOT / f"{name}_s{seed}"
    cmd = [
        sys.executable, "-u", str(TRAIN_SCRIPT),
        "--dataset", str(dataset_dir / DATASET_FILE),
        "--stats", str(dataset_dir / STATS_FILE),
        "--out_dir", str(out_dir),
        "--seed", str(seed),
        "--resume", NO_RESUME_TOKEN,
        "--mask_features", *mask,
        *COMMON_TRAIN_ARGS, *extra_args,
    ]
    return cmd, out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="V3 ablation matrix runner")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--only", nargs="+", choices=sorted(CONFIGS), default=sorted(CONFIGS))
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--figures-only", action="store_true",
                    help="no training: resume each finished run at its last epoch, so only evaluation, report figures and export are redone "
                         "(--epochs must equal the epoch count the runs were trained with)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    ap.add_argument("train_args", nargs="*", help="extra arguments forwarded to train_tcn_v3.py (after --)")
    args = ap.parse_args()

    for name in args.only:
        for f in (DATASET_FILE, STATS_FILE):
            p = CONFIGS[name][0] / f
            if not p.is_file():
                print(f"[ERROR] missing {p}")
                return 1

    plan = [(name, seed) for seed in args.seeds for name in args.only]
    env = {**os.environ, **CHILD_ENV}
    flags = ABOVE_NORMAL_PRIORITY_FLAG if os.name == "nt" else 0
    extra = list(args.train_args) + (["--epochs", str(args.epochs)] if args.epochs > 0 else [])
    print(f"[PLAN] {len(plan)} runs on {args.workers} worker(s): " + ", ".join(f"{n}_s{s}" for n, s in plan))
    t_all = time.time()
    print_lock = threading.Lock()

    def say(msg: str) -> None:
        with print_lock:
            print(msg, flush=True)

    def run_one(job: tuple) -> int:
        idx, (name, seed) = job
        cmd, out_dir = build_command(name, seed, extra)
        if args.figures_only:
            if not (out_dir / BEST_CKPT_FILE).is_file():
                say(f"[SKIP] {idx}/{len(plan)} {name}_s{seed}: no {BEST_CKPT_FILE} to resume")
                return 0
            cmd += ["--resume", str(out_dir / BEST_CKPT_FILE)]
        elif (out_dir / SUMMARY_FILE).is_file():
            say(f"[SKIP] {idx}/{len(plan)} {name}_s{seed}: {SUMMARY_FILE} exists")
            return 0
        say(f"[RUN ] {idx}/{len(plan)} {name}_s{seed} -> {out_dir}")
        if args.dry_run:
            say("       " + " ".join(cmd))
            return 0
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(out_dir / (LOG_FILE if not args.figures_only else "figures.log"), "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=flags)
        say(f"[{'DONE' if rc == 0 else 'FAIL'}] {name}_s{seed} rc={rc} in {(time.time() - t0) / 60:.1f} min"
            + ("" if rc == 0 else f" | see {out_dir / LOG_FILE}"))
        return rc

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(run_one, enumerate(plan, 1)))
    print(f"[ALL ] finished in {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
