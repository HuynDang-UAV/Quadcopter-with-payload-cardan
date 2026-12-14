#!/usr/bin/env python3
"""
tcn_capacity_bench.py  -  cost of the V3 TCN as a function of width (V3 item 5: capacity vs the Raspberry Pi 4 budget).

For every width multiplier it builds PhysicsInformedPayloadTCN (random weights: latency and MACs do not depend on the weights),
exports the O(1) streaming ONNX graph (train_tcn_v3.export_and_verify_streaming_onnx, which also asserts the PyTorch /
ONNX Runtime equivalence < 1e-5) and reports parameters, analytical streaming MACs/tick and ORT 1-thread latency on THIS host.

The Raspberry Pi 4 number is NOT measured here: the table only shows the host latency and the fraction of the 8 ms tick it
would use under the assumed host-to-Pi slowdown factors in PI_SLOWDOWN_ASSUMED (an assumption, to be replaced by a measurement
of tcn_node_v3.py on the board).

Run from the project root (separate shell from a running data collection; it pins 1 thread and lowers its priority only if
psutil is available):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\tcn_capacity_bench.py [--widths 1 2 3 4] [--stats Training\\norm_dataset_v3\\norm_stats.json]
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_DIR / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import train_tcn_v3 as t  # noqa: E402

# PARAMETERS ---------------------------------------------------------------------------------------------
STATS_DEFAULT = TRAINING_DIR / "norm_dataset_v3" / "norm_stats.json"
WIDTHS_DEFAULT = (1.0, 1.5, 2.0, 3.0)
BASE_FAST_CH = t.FAST_CHANNELS
BASE_SLOW_CH = t.SLOW_CHANNELS
BASE_FUSION = t.FUSION_DIM
TICK_BUDGET_MS = 8.0                        # 125 Hz
PI_SLOWDOWN_ASSUMED = (3.0, 6.0)            # assumed Pi 4 / host single-thread ratio (NOT measured)
BENCH_EXTRA_STEPS = 400                     # random samples beyond the receptive field for the equivalence / latency loop
SEED = 0
# --------------------------------------------------------------------------------------------------------


def build(width: float, stats: dict, in_dim: int, names: list, with_unc: bool):
    win = stats["window_config"]
    k = t.KERNEL_SIZE
    fast_len, slow_len, stride = int(win["fast_len"]), int(win["slow_len"]), int(win["slow_stride"])
    fast_d, _ = t.select_matched_dilations(fast_len, k)
    slow_d, _ = t.select_matched_dilations(slow_len, k)
    ctx_idx = [names.index(n) for n in t.CTX_FEATURE_NAMES]
    r8 = lambda v: int(max(8, 8 * round(v / 8)))  # noqa: E731  channel counts in multiples of 8
    fc, sc, fu = r8(BASE_FAST_CH * width), r8(BASE_SLOW_CH * width), r8(BASE_FUSION * width)
    model = t.PhysicsInformedPayloadTCN(
        in_dim, fast_d, slow_d, fc, sc, fu, k, 0.0, t.HORIZONS, ctx_idx, np.zeros(in_dim), np.ones(in_dim),
        float(win["x_clip"]), win["x_clip_mode"], float(win["soft_clip_knee_ratio"]),
        np.zeros(4), np.ones(4), np.zeros(2), np.ones(2), 0.05,
        float(stats["physical_params"]["mq"]), float(stats["physical_params"]["g"]), float(stats["physical_params"]["lz"]),
        input_mask=None, with_unc=with_unc, deploy_idx=t.HORIZONS.index(t.DEPLOYMENT_HORIZON),
    ).eval()
    return model, (fast_len, slow_len, stride), (fc, sc, fu)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=float, nargs="+", default=list(WIDTHS_DEFAULT))
    ap.add_argument("--stats", type=Path, default=STATS_DEFAULT)
    ap.add_argument("--no_unc", action="store_true")
    args = ap.parse_args()
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    torch.set_num_threads(1)
    torch.manual_seed(SEED)

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    names = list(stats["input_features"])
    in_dim = len(names)
    rng = np.random.default_rng(SEED)
    rows = []
    for w in args.widths:
        model, (fl, sl, st), (fc, sc, fu) = build(w, stats, in_dim, names, not args.no_unc)
        n_par = sum(p.numel() for p in model.parameters())
        _, macs = t.count_analytical_macs(model, fl, sl)
        n_steps = max(fl, (sl - 1) * st) + BENCH_EXTRA_STEPS
        x = np.clip(rng.standard_normal((n_steps, in_dim)), -5, 5).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            info = t.export_and_verify_streaming_onnx(model, x, fl, sl, st, Path(tmp), tag="bench")
            wall = time.perf_counter() - t0
        rows.append({"width": w, "fast": fc, "slow": sc, "fusion": fu, "params": n_par, "macs": macs,
                     "ort_ms": info["ort_1thread_stream_ms"], "max_diff": info["onnxruntime_max_diff"], "bench_wall_s": wall})

    base = rows[0]
    print("\n" + "=" * 100)
    print(f"{'width':>5} {'fast/slow/fusion':>17} {'params':>9} {'MACs/tick':>10} {'x MACs':>7} {'host ORT ms':>12} "
          + " ".join(f"{'Pi x' + format(f, 'g') + ' %tick':>14}" for f in PI_SLOWDOWN_ASSUMED))
    for r in rows:
        pcts = " ".join(f"{100 * r['ort_ms'] * f / TICK_BUDGET_MS:14.1f}" if r["ort_ms"] is not None else f"{'n/a':>14}" for f in PI_SLOWDOWN_ASSUMED)
        ms = f"{r['ort_ms']:12.3f}" if r["ort_ms"] is not None else f"{'n/a':>12}"
        print(f"{r['width']:5.2f} {str(r['fast']) + '/' + str(r['slow']) + '/' + str(r['fusion']):>17} {r['params']:9,d} {r['macs']:10,d} "
              f"{r['macs'] / base['macs']:7.2f} {ms} {pcts}")
    print(f"Tick budget {TICK_BUDGET_MS:g} ms @125 Hz. Pi columns = host latency x assumed slowdown (assumption, not a measurement).")
    print("=" * 100)


if __name__ == "__main__":
    main()
