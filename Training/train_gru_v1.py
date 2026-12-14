#!/usr/bin/env python3
"""
train_gru_v1.py  -  GRU baseline with the SAME inputs, outputs, heads, losses, data, schedule and deployment interface as the TCN.

Everything except the two temporal encoders is train_tcn_v3.py: this script imports it, replaces CausalTCNEncoder by a GRU
encoder and calls its main(). The model class (PhysicsInformedPayloadTCN: fusion gate, physics FiLM, rod prior, structured tau,
uncertainty head), the losses, the EMA, the warm-up + cosine schedule, the gradient clip, the splits, the evaluation, the speed-binned
report, the uncertainty calibration and the figures are therefore identical by construction. train_tcn_v3.py is not modified.

Encoder (same windows as the TCN):
    fast branch: last fast_len (64) samples at 125 Hz        -> GRU -> hidden state of the last step (fast_ch)
    slow branch: slow_len (125) samples at stride 5 (5 s)    -> GRU -> hidden state of the last step (slow_ch)
    hidden state starts at zero for every window ("windowed GRU"): this is what makes it trainable on independent windows and
    what the training data, the cold-start padding (zeros before the episode) and the evaluation all assume.

Deployment (what replaces export_and_verify_streaming_onnx, which is TCN specific):
    The TCN is exactly streamable with O(1) work per tick because its receptive field is finite. A GRU started from zero on every
    window is NOT: its output depends on all 64 / 125 steps of the window, so an exact deployment recomputes both windows at every
    125 Hz tick. The exported ONNX graph keeps the state as ONE ring buffer of the last (slow_len-1)*slow_stride+1 = 621 masked
    input samples (zeros before the episode start, as in training), shifts it by one sample and runs both GRUs over the windows.
    I/O convention = the TCN streaming graph (inputs x_t, slow_phase, <state>; outputs the model heads, slow_phase_next,
    <state>_next; file names dual_rate_tcn_v3_streaming.onnx / _init.npz), so WSL File/tcn_node_v3.py and
    claude_tool/export_tcn_deploy_config_v3.py work unchanged:
        python claude_tool\\export_tcn_deploy_config_v3.py --ckpt_dir Training\\checkpoints_gru_v1 --out_dir gru_deploy_v1
        python tcn_node_v3.py --deploy_dir gru_deploy_v1        (on WSL, after copying gru_deploy_v1 next to the node)
    A GRU that carries its hidden state across ticks (O(1) per tick) would be a different model: it would have to be TRAINED on
    long sequences with that state. That variant is not implemented here; the numbers it would give are only the theoretical
    "macs_stream" below, never a measured, equivalent deployment.

Reported in eval_summary_v3.json["streaming_verification"] (same keys as the TCN where they exist):
    macs_batch  = analytical MACs of ONE tick of the deployed graph (both windows recomputed)  [TCN: batched windows]
    macs_stream = MACs of one stateful GRU step per tick (theoretical lower bound, NOT deployed) [TCN: the deployed streaming number]
    ort_1thread_stream_ms (+ _p50 / _p99 / _max), torch/ORT equivalence, parameter counts.

Run from the project root (or press Run in VS Code: the defaults below are what is used):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe Training\\train_gru_v1.py [--gru_layers 2] [any train_tcn_v3.py option]
Only options of train_tcn_v3.py plus --gru_layers exist; --fast_ch / --slow_ch are the GRU hidden sizes.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import train_tcn_v3 as t  # noqa: E402

# ==============================================================================
# USER CONFIGURATION (everything train_tcn_v3.py reads at parse time is overridden here; the command line still wins)
# ==============================================================================
OUTPUT_DIR = TRAINING_DIR / "checkpoints_gru_v1"                      # new folder per variant: change the name for another experiment
RESUME_CHECKPOINT: Optional[Path] = OUTPUT_DIR / "last_tcn_v3.pt"    # .pt to continue from (the layer count is read from it); None = from scratch (CLI: --resume none)
RUN_EPOCHS = 100                                                     # same as the A1 run it is compared with
DATASET_PATH = TRAINING_DIR / "norm_dataset_v3" / "norm_dataset.npz"  # 21 inputs = A1 layout (drag-corrected T_psi + velocity)
STATS_PATH = TRAINING_DIR / "norm_dataset_v3" / "norm_stats.json"
MASK_FEATURES = ("none",)                                            # A1: no input mask
GRU_LAYERS = 2                                                       # stacked GRU layers per branch
GRU_FAST_HIDDEN: Optional[int] = None                                # None = the hidden size whose MACs per step are closest to the TCN fast encoder
GRU_SLOW_HIDDEN: Optional[int] = None                                # None = same for the slow encoder (--fast_ch / --slow_ch on the command line win)
ENCODER_KIND = "gru_windowed"                                        # stored in checkpoint config["encoder"]
TCN_REF_FAST_CH = t.FAST_CHANNELS                                    # the TCN V3 encoders the GRU is matched to (captured before any override)
TCN_REF_SLOW_CH = t.SLOW_CHANNELS
TCN_ENCODER_CLS = t.CausalTCNEncoder
CAPACITY_TOL = 0.03                                                  # max relative MAC difference GRU vs TCN (per encoder step and whole model per tick)
HIDDEN_SEARCH_RANGE = (8, 512)
PROTECTED_FILES = ("last_tcn_v3.pt", "best_tcn_v3.pt")                # a run without --resume moves the folder aside when it holds any of these
BACKUP_SUFFIX = "_prev_"                                             # backup folder = <out_dir name> + suffix + timestamp
BACKUP_TIME_FORMAT = "%Y%m%d_%H%M%S"

ONNX_TAG = "v3"                                                      # file names expected by tcn_node_v3.py / export_tcn_deploy_config_v3.py
ONNX_OPSET = 17
HIST_BUFFER_NAME = "hist_buf"                                        # state tensor name; "<name>_next" is the updated state
EXTRA_VERIFY_STEPS = 120                                             # equivalence check length = history length + this (as the TCN check)
EQUIV_TOL_TORCH = 1e-5                                               # deployed wrapper vs batched model (same torch ops: expected ~0)
EQUIV_TOL_ORT = 1e-4                                                 # ORT GRU kernel vs torch over a 189-step recurrence (measured value is reported)
BENCH_STEPS = t.CPU_BENCHMARK_STEPS
BENCH_WARMUP_STEPS = 50
# ==============================================================================


class GRUEncoder(nn.Module):
    """Drop-in for CausalTCNEncoder: (B, C, T) -> (B, hidden), the hidden state of the last layer at the last step."""

    def __init__(self, in_ch: int, hidden_ch: int, dilations: Sequence[int] = (), kernel_size: int = 0, dropout: float = 0.0):
        super().__init__()
        self.in_ch, self.hidden_ch, self.n_layers = int(in_ch), int(hidden_ch), int(GRU_LAYERS)
        self.gru = nn.GRU(self.in_ch, self.hidden_ch, num_layers=self.n_layers, batch_first=True,
                          dropout=float(dropout) if self.n_layers > 1 else 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x.transpose(1, 2))
        return out[:, -1, :]


class GRUWindowONNXWrapper(nn.Module):
    """One 125 Hz tick of the deployed graph: shift the input ring buffer, rebuild both windows, run the model heads."""

    def __init__(self, model: nn.Module, fast_len: int, slow_len: int, slow_stride: int):
        super().__init__()
        self.model = model
        self.fast_len, self.slow_len, self.slow_stride = int(fast_len), int(slow_len), int(slow_stride)
        self.hist_len = (self.slow_len - 1) * self.slow_stride + 1
        if self.hist_len < self.fast_len:
            raise ValueError(f"history {self.hist_len} shorter than the fast window {self.fast_len}")
        self.register_buffer("ctx_index", torch.tensor(list(model.ctx_idx), dtype=torch.long))

    def initial_state(self, batch_size: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        in_dim = int(self.model.in_dim)
        return torch.zeros((), dtype=torch.long), torch.zeros(batch_size, in_dim, self.hist_len, dtype=torch.float32)

    def forward(self, x_t: torch.Tensor, slow_phase: torch.Tensor, hist_buf: torch.Tensor):
        x_enc = x_t * self.model.input_mask.view(1, -1)                      # encoders see the masked sample
        hist_next = torch.cat([hist_buf[:, :, 1:], x_enc.unsqueeze(-1)], dim=2)
        hf = self.model.fast_encoder(hist_next[:, :, -self.fast_len:])
        hs = self.model.slow_encoder(hist_next[:, :, 0::self.slow_stride])    # t-620, t-615, ..., t  (125 samples)
        ctx = torch.index_select(x_t, 1, self.ctx_index)                     # physics context from the UNMASKED sample
        heads = self.model.forward_heads(hf, hs, ctx)
        next_phase = torch.remainder(slow_phase + 1, self.slow_stride)
        return (*heads, next_phase, hist_next)


def _window_inputs(ep: torch.Tensor, t_idx: int, fast_len: int, slow_len: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Training-time windows at tick t_idx (zeros before the episode start), shaped (1, C, T)."""
    c = ep.shape[1]
    f_idx = torch.arange(t_idx - fast_len + 1, t_idx + 1)
    xf = torch.zeros(fast_len, c)
    ok = f_idx >= 0
    xf[ok] = ep[f_idx[ok]]
    s_idx = torch.arange(t_idx - (slow_len - 1) * stride, t_idx + 1, stride)
    xs = torch.zeros(slow_len, c)
    ok = s_idx >= 0
    xs[ok] = ep[s_idx[ok]]
    return xf.T.unsqueeze(0), xs.T.unsqueeze(0)


def _gru_step_macs(in_dim: int, hidden: int, layers: int) -> int:
    return sum(3 * ((in_dim if layer == 0 else hidden) * hidden + hidden * hidden) for layer in range(layers))


def _count_macs(model: nn.Module, fast_len: int, slow_len: int, slow_stride: int) -> Dict[str, int]:
    in_dim = int(model.in_dim)
    layers = int(model.fast_encoder.n_layers)
    f_step = _gru_step_macs(in_dim, model.fast_encoder.hidden_ch, layers)
    s_step = _gru_step_macs(in_dim, model.slow_encoder.hidden_ch, layers)
    head = sum(m.in_features * m.out_features for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and not n.startswith(("fast_encoder", "slow_encoder")))
    return {
        "macs_batch": fast_len * f_step + slow_len * s_step + head,                  # deployed: both windows recomputed each tick
        "macs_stream": f_step + s_step // slow_stride + head,                        # theoretical stateful GRU (NOT deployed)
        "gru_step_macs_fast": f_step, "gru_step_macs_slow": s_step, "head_macs": head,
    }


@torch.no_grad()
def verify_gru_and_benchmark(
    model: nn.Module,
    sample_episode_x: np.ndarray,
    fast_len: int,
    slow_len: int,
    slow_stride: int,
    sample_rate_hz: float,
    out_dir: Path,
    tag: str = ONNX_TAG,
) -> Dict[str, Any]:
    """Replacement of train_tcn_v3.verify_streaming_and_benchmark for the GRU encoders (same call signature, same result keys)."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    wrapper = GRUWindowONNXWrapper(model_cpu, fast_len, slow_len, slow_stride).eval()
    n_head = len(model_cpu.HEAD_OUTPUT_NAMES)
    hist_len = wrapper.hist_len
    n_steps = min(len(sample_episode_x), hist_len + EXTRA_VERIFY_STEPS)
    if n_steps == 0:
        raise ValueError("no sample episode to verify the GRU export")
    ep = torch.from_numpy(np.ascontiguousarray(sample_episode_x[:n_steps], dtype=np.float32))

    # ---- 1) deployed wrapper (ring buffer) == training-time model on zero-padded windows, cold start included
    phase, hist = wrapper.initial_state(1)
    max_cold, max_steady = 0.0, 0.0
    for k in range(n_steps):
        xf, xs = _window_inputs(ep, k, fast_len, slow_len, slow_stride)
        ref = model_cpu(xf, xs)
        outs = wrapper(ep[k].view(1, -1), phase, hist)
        phase, hist = outs[n_head], outs[n_head + 1]
        diff = max(float((o - r).abs().max()) for o, r in zip(outs[:n_head], ref))
        if k < hist_len - 1:
            max_cold = max(max_cold, diff)
        else:
            max_steady = max(max_steady, diff)
    if max(max_cold, max_steady) >= EQUIV_TOL_TORCH:
        raise AssertionError(f"GRU ring-buffer wrapper != batched model: cold={max_cold:.3e} steady={max_steady:.3e}")

    # ---- 2) ONNX export in the TCN streaming convention
    in_names = ["x_t", "slow_phase", HIST_BUFFER_NAME]
    out_names = list(model_cpu.HEAD_OUTPUT_NAMES) + ["slow_phase_next", f"{HIST_BUFFER_NAME}_next"]
    init_phase, init_hist = wrapper.initial_state(1)
    onnx_path = out_dir / f"dual_rate_tcn_{tag}_streaming.onnx"
    init_path = out_dir / f"dual_rate_tcn_{tag}_streaming_init.npz"
    np.savez(init_path, slow_phase=init_phase.numpy(), **{HIST_BUFFER_NAME: init_hist.numpy()})
    dyn_axes = {n: {0: "batch"} for n in in_names + out_names if "slow_phase" not in n}
    torch.onnx.export(wrapper, (ep[0].view(1, -1), init_phase, init_hist), str(onnx_path), input_names=in_names,
                      output_names=out_names, opset_version=ONNX_OPSET, dynamic_axes=dyn_axes)

    # ---- 3) ONNX Runtime == torch wrapper, then latency of one tick (1 thread, state fed back like the node does)
    max_ort, ort_stats = None, {}
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        print("[WARN] onnxruntime is not installed: ONNX graph exported but not verified / timed")
    else:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        phase, hist = wrapper.initial_state(1)
        o_phase, o_hist = init_phase.numpy().copy(), init_hist.numpy().copy()
        max_ort = 0.0
        for k in range(n_steps):
            x1 = ep[k].view(1, -1)
            ref = wrapper(x1, phase, hist)
            phase, hist = ref[n_head], ref[n_head + 1]
            got = sess.run(None, {"x_t": x1.numpy(), "slow_phase": o_phase, HIST_BUFFER_NAME: o_hist})
            max_ort = max(max_ort, max(float(np.max(np.abs(r.numpy() - g))) for r, g in zip(ref, got)))
            o_phase, o_hist = got[n_head], got[n_head + 1]
        if max_ort >= EQUIV_TOL_ORT:
            raise AssertionError(f"ONNX Runtime GRU graph != torch wrapper: max|diff|={max_ort:.3e} (tolerance {EQUIV_TOL_ORT:g})")

        o_phase, o_hist = init_phase.numpy().copy(), init_hist.numpy().copy()
        ms: List[float] = []
        for k in range(BENCH_WARMUP_STEPS + BENCH_STEPS):
            feed = {"x_t": ep[k % n_steps].view(1, -1).numpy(), "slow_phase": o_phase, HIST_BUFFER_NAME: o_hist}
            t0 = time.perf_counter()
            got = sess.run(None, feed)
            dt_ms = (time.perf_counter() - t0) * 1e3
            o_phase, o_hist = got[n_head], got[n_head + 1]
            if k >= BENCH_WARMUP_STEPS:
                ms.append(dt_ms)
        arr = np.asarray(ms)
        ort_stats = {"ort_1thread_stream_ms": float(arr.mean()), "ort_1thread_stream_ms_p50": float(np.percentile(arr, 50)),
                     "ort_1thread_stream_ms_p99": float(np.percentile(arr, 99)), "ort_1thread_stream_ms_max": float(arr.max())}

    # ---- 4) host torch latency of the same tick, complexity and parameter counts
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    phase, hist = wrapper.initial_state(1)
    t0 = time.perf_counter()
    for k in range(BENCH_STEPS):
        outs = wrapper(ep[k % n_steps].view(1, -1), phase, hist)
        phase, hist = outs[n_head], outs[n_head + 1]
    host_ms = (time.perf_counter() - t0) * 1e3 / BENCH_STEPS
    torch.set_num_threads(prev_threads)

    macs = _count_macs(model_cpu, fast_len, slow_len, slow_stride)
    n_enc = sum(p.numel() for m in (model_cpu.fast_encoder, model_cpu.slow_encoder) for p in m.parameters())
    n_all = sum(p.numel() for p in model_cpu.parameters())
    budget_ms = 1e3 / float(sample_rate_hz)
    print("\n" + "=" * 78)
    print("[GRU WINDOWED DEPLOYMENT VERIFICATION]")
    print(f"  - encoder: {model_cpu.fast_encoder.n_layers}-layer GRU, hidden fast/slow = "
          f"{model_cpu.fast_encoder.hidden_ch}/{model_cpu.slow_encoder.hidden_ch} | params encoders {n_enc:,} / total {n_all:,}")
    print(f"  - ring buffer wrapper vs batched model max|diff|: cold {max_cold:.2e} | steady {max_steady:.2e}")
    print(f"  - Deployed tick (both windows recomputed): {macs['macs_batch'] / 1e6:.3f} M MACs -> "
          f"{2 * macs['macs_batch'] * sample_rate_hz / 1e9:.3f} GFLOP/s at {sample_rate_hz:g} Hz")
    print(f"  - Stateful GRU step (theoretical, NOT deployed, not equivalent to training): {macs['macs_stream'] / 1e6:.3f} M MACs")
    if ort_stats:
        print(f"  - ORT 1-thread tick: mean {ort_stats['ort_1thread_stream_ms']:.3f} ms | p50 {ort_stats['ort_1thread_stream_ms_p50']:.3f} | "
              f"p99 {ort_stats['ort_1thread_stream_ms_p99']:.3f} | max {ort_stats['ort_1thread_stream_ms_max']:.3f} ms "
              f"(budget {budget_ms:.1f} ms) | torch-vs-ORT max|diff| {max_ort:.2e}")
    print(f"  - Host PyTorch 1-thread tick: {host_ms:.3f} ms (host machine, other jobs may be running)")
    print(f"[ONNX] {onnx_path}  (init: {init_path.name})")
    print("=" * 78)
    return {
        "encoder": ENCODER_KIND, "capacity_match": CAPACITY_REPORT, "gru_layers": int(model_cpu.fast_encoder.n_layers),
        "gru_hidden_fast": int(model_cpu.fast_encoder.hidden_ch), "gru_hidden_slow": int(model_cpu.slow_encoder.hidden_ch),
        "params_encoders": int(n_enc), "params_total": int(n_all),
        "max_diff_cold": max_cold, "max_diff_steady": max_steady, **macs, "host_1thread_stream_ms": host_ms,
        "streaming_onnx": {"path": str(onnx_path), "init_states_path": str(init_path), "state_buffer": HIST_BUFFER_NAME,
                           "history_len": hist_len, "torch_max_diff": max(max_cold, max_steady),
                           "onnxruntime_max_diff": max_ort, **ort_stats},
    }


# ==============================================================================
# Capacity matching: same windows (they come from the same dataset), GRU MACs == TCN MACs
# ==============================================================================
CAPACITY_REPORT: Dict[str, Any] = {}


def _data_layout(dataset_path: Path, stats_path: Path) -> Tuple[int, int, int, int, List[str]]:
    """(in_dim, fast_len, slow_len, slow_stride, feature names) exactly as load_dataset_splits resolves them."""
    meta = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    win = dict(t.DEFAULT_WINDOW_CONFIG)
    win.update(meta.get("window_config", {}))
    with np.load(dataset_path) as data:
        lens = {k: int(data[k]) if k in data.files else int(win[k]) for k in ("fast_len", "slow_len", "slow_stride")}
    names = list(meta["input_features"])
    return len(names), lens["fast_len"], lens["slow_len"], lens["slow_stride"], names


def _tcn_encoder_step_macs(in_dim: int, ch: int, window: int, kernel: int) -> int:
    dils, _ = t.select_matched_dilations(window, kernel)
    enc = TCN_ENCODER_CLS(in_dim, ch, dils, kernel, 0.0)
    total = 0
    for blk in enc.blocks:
        for c in (blk.conv1.conv, blk.conv2.conv):
            total += c.in_channels * c.out_channels * c.kernel_size[0]
        if blk.downsample is not None:
            total += blk.downsample.in_channels * blk.downsample.out_channels
    return total


def _pick_hidden(target_step_macs: int, in_dim: int, layers: int) -> int:
    lo, hi = HIDDEN_SEARCH_RANGE
    return min(range(lo, hi + 1), key=lambda h: abs(_gru_step_macs(in_dim, h, layers) - target_step_macs))


def _reference_model(kind: str, a: argparse.Namespace, in_dim: int, names: List[str], fast_ch: int, slow_ch: int) -> nn.Module:
    """Full PhysicsInformedPayloadTCN with synthetic normalisation (only shapes matter for params / MACs)."""
    horizons = tuple(sorted(set(a.horizons)))
    fd, _ = t.select_matched_dilations(int(a.fast_len_ref), a.kernel_size)
    sd, _ = t.select_matched_dilations(int(a.slow_len_ref), a.kernel_size)
    ctx = [names.index(n) for n in t.CTX_FEATURE_NAMES]
    saved = t.CausalTCNEncoder
    t.CausalTCNEncoder = GRUEncoder if kind == "gru" else TCN_ENCODER_CLS
    try:
        return t.PhysicsInformedPayloadTCN(
            in_dim, fd, sd, fast_ch, slow_ch, a.fusion_dim, a.kernel_size, a.dropout, horizons, ctx,
            np.zeros(in_dim), np.ones(in_dim), 10.0, "soft_tanh", 0.7, np.zeros(4), np.ones(4), np.zeros(2), np.ones(2),
            0.05, 2.075, 9.81, 0.05, input_mask=np.ones(in_dim, dtype=np.float32), with_unc=a.w_unc > 0.0,
            deploy_idx=horizons.index(t.DEPLOYMENT_HORIZON)).eval()
    finally:
        t.CausalTCNEncoder = saved


def resolve_hidden(probe: argparse.Namespace, explicit_fast: bool, explicit_slow: bool, layers: int) -> Tuple[int, int]:
    in_dim, fast_len, slow_len, _, _ = _data_layout(probe.dataset, probe.stats)
    f_target = _tcn_encoder_step_macs(in_dim, TCN_REF_FAST_CH, fast_len, probe.kernel_size)
    s_target = _tcn_encoder_step_macs(in_dim, TCN_REF_SLOW_CH, slow_len, probe.kernel_size)
    fast = probe.fast_ch if explicit_fast else (GRU_FAST_HIDDEN or _pick_hidden(f_target, in_dim, layers))
    slow = probe.slow_ch if explicit_slow else (GRU_SLOW_HIDDEN or _pick_hidden(s_target, in_dim, layers))
    return int(fast), int(slow)


def check_capacity(a: argparse.Namespace, layers: int, allow_mismatch: bool, resumed: bool) -> Dict[str, Any]:
    """Print the TCN-vs-GRU capacity table; refuse to train when the MACs differ by more than CAPACITY_TOL."""
    in_dim, fast_len, slow_len, stride, names = _data_layout(a.dataset, a.stats)
    a.fast_len_ref, a.slow_len_ref = fast_len, slow_len
    f_tcn = _tcn_encoder_step_macs(in_dim, TCN_REF_FAST_CH, fast_len, a.kernel_size)
    s_tcn = _tcn_encoder_step_macs(in_dim, TCN_REF_SLOW_CH, slow_len, a.kernel_size)
    f_gru = _gru_step_macs(in_dim, a.fast_ch, layers)
    s_gru = _gru_step_macs(in_dim, a.slow_ch, layers)
    m_tcn = _reference_model("tcn", a, in_dim, names, TCN_REF_FAST_CH, TCN_REF_SLOW_CH)
    m_gru = _reference_model("gru", a, in_dim, names, a.fast_ch, a.slow_ch)
    tcn_batch, tcn_stream = t.count_analytical_macs(m_tcn, fast_len, slow_len)
    gru_macs = _count_macs(m_gru, fast_len, slow_len, stride)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    rel = {"fast_encoder_step": f_gru / f_tcn - 1.0, "slow_encoder_step": s_gru / s_tcn - 1.0,
           "model_per_tick_windowed": gru_macs["macs_batch"] / tcn_batch - 1.0}
    rep = {
        "windows": {"fast_len": fast_len, "slow_len": slow_len, "slow_stride": stride, "history_samples": (slow_len - 1) * stride + 1},
        "tcn": {"fast_ch": TCN_REF_FAST_CH, "slow_ch": TCN_REF_SLOW_CH, "fast_step_macs": f_tcn, "slow_step_macs": s_tcn,
                "macs_windowed_per_tick": tcn_batch, "macs_streaming_per_tick_deployed": tcn_stream, "params_total": n(m_tcn)},
        "gru": {"layers": layers, "fast_hidden": a.fast_ch, "slow_hidden": a.slow_ch, "fast_step_macs": f_gru, "slow_step_macs": s_gru,
                "macs_windowed_per_tick_deployed": gru_macs["macs_batch"], "macs_stateful_step_theoretical": gru_macs["macs_stream"],
                "params_total": n(m_gru)},
        "relative_difference": rel, "tolerance": CAPACITY_TOL,
    }
    print("=" * 78)
    print(f"[CAPACITY MATCH] windows: fast {fast_len} @125 Hz | slow {slow_len} @stride {stride} (history {rep['windows']['history_samples']} samples)")
    print(f"  {'':34s}{'TCN V3':>14s}{'GRU V1':>14s}{'GRU/TCN-1':>12s}")
    print(f"  {'fast encoder MACs / step':34s}{f_tcn:14,d}{f_gru:14,d}{rel['fast_encoder_step']:+12.1%}")
    print(f"  {'slow encoder MACs / step':34s}{s_tcn:14,d}{s_gru:14,d}{rel['slow_encoder_step']:+12.1%}")
    print(f"  {'model MACs / tick, window recomputed':34s}{tcn_batch:14,d}{gru_macs['macs_batch']:14,d}{rel['model_per_tick_windowed']:+12.1%}")
    print(f"  {'parameters (whole model)':34s}{n(m_tcn):14,d}{n(m_gru):14,d}{n(m_gru) / n(m_tcn) - 1.0:+12.1%}")
    print(f"  deployed TCN streaming graph: {tcn_stream:,} MACs/tick (O(1) per tick: only a finite receptive field allows it) | "
          f"stateful GRU (not implemented): {gru_macs['macs_stream']:,}")
    print("=" * 78)
    worst = max(abs(v) for v in rel.values())
    if worst > CAPACITY_TOL and not resumed and not allow_mismatch:
        raise SystemExit(f"[CAPACITY] GRU differs from the TCN by {worst:.1%} (> {CAPACITY_TOL:.0%}): drop --fast_ch/--slow_ch to let the script "
                         f"pick matching hidden sizes, or pass --allow_capacity_mismatch for a deliberate capacity sweep.")
    return rep


def _split_own_cli(argv: List[str]) -> Tuple[argparse.Namespace, List[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gru_layers", type=int, default=None)
    ap.add_argument("--allow_capacity_mismatch", action="store_true")
    return ap.parse_known_args(argv)


def _peek_resume_layers(argv: List[str]) -> Optional[int]:
    """Layer count stored in the checkpoint that --resume (or RESUME_CHECKPOINT) points to, so that a resume cannot mismatch."""
    path = RESUME_CHECKPOINT
    if "--resume" in argv and argv.index("--resume") + 1 < len(argv):
        value = argv[argv.index("--resume") + 1]
        path = None if value.strip().lower() in t.NO_PATH_TOKENS else Path(value)
    if path is None or not Path(path).is_file():
        return None
    enc = torch.load(path, map_location="cpu", weights_only=False).get("config", {}).get("encoder")
    return int(enc["layers"]) if isinstance(enc, dict) and "layers" in enc else None


def protect_previous_run(out_dir: Path, resume: Optional[Path]) -> None:
    """A run without --resume must never overwrite an earlier run: move the old folder aside (nothing is deleted)."""
    out_dir = Path(out_dir)
    if resume is not None or not any((out_dir / name).is_file() for name in PROTECTED_FILES):
        return
    backup = out_dir.with_name(f"{out_dir.name}{BACKUP_SUFFIX}{time.strftime(BACKUP_TIME_FORMAT)}")
    out_dir.rename(backup)
    print(f"[SAFE] {out_dir.name} already holds a run and --resume is off: moved to {backup.name} (pass --resume {out_dir / PROTECTED_FILES[0]} to continue it)")


def main() -> None:
    global GRU_LAYERS, CAPACITY_REPORT
    own, rest = _split_own_cli(sys.argv[1:])
    resumed_layers = _peek_resume_layers(rest)
    GRU_LAYERS = own.gru_layers if own.gru_layers is not None else (resumed_layers or GRU_LAYERS)
    if resumed_layers is not None and GRU_LAYERS != resumed_layers:
        raise SystemExit(f"--gru_layers {GRU_LAYERS} != {resumed_layers} stored in the resume checkpoint")
    sys.argv = [sys.argv[0]] + rest

    # train_tcn_v3.py reads these module globals when it builds the model / parses its arguments
    t.CausalTCNEncoder = GRUEncoder
    t.verify_streaming_and_benchmark = verify_gru_and_benchmark
    t.V4_OUTPUT_DIR, t.V4_EPOCHS, t.RESUME_CHECKPOINT = OUTPUT_DIR, RUN_EPOCHS, RESUME_CHECKPOINT
    t.DATASET_PATH, t.STATS_PATH, t.V3_MASK_FEATURES_DEFAULT = DATASET_PATH, STATS_PATH, MASK_FEATURES

    # hidden sizes: matched to the TCN encoders' MACs unless given explicitly; then the capacity table / gate
    flag_given = lambda name: any(arg == name or arg.startswith(name + "=") for arg in rest)  # noqa: E731
    t.FAST_CHANNELS, t.SLOW_CHANNELS = resolve_hidden(t.parse_args(), flag_given("--fast_ch"), flag_given("--slow_ch"), GRU_LAYERS)
    final_args = t.parse_args()
    CAPACITY_REPORT = check_capacity(final_args, GRU_LAYERS, own.allow_capacity_mismatch, resumed_layers is not None)

    original_save = t.save_checkpoint_atomic

    def save_with_encoder_tag(payload: Dict[str, Any], target_path: Path) -> None:
        cfg = payload.get("config") if isinstance(payload, dict) else None
        if isinstance(cfg, dict):
            cfg["encoder"] = {"type": ENCODER_KIND, "layers": int(GRU_LAYERS)}
        original_save(payload, target_path)

    t.save_checkpoint_atomic = save_with_encoder_tag
    protect_previous_run(final_args.out_dir, final_args.resume)
    print(f"[GRU] encoder={ENCODER_KIND} layers={GRU_LAYERS} hidden fast/slow={t.FAST_CHANNELS}/{t.SLOW_CHANNELS} | out_dir default={OUTPUT_DIR}")
    t.main()


if __name__ == "__main__":
    main()
