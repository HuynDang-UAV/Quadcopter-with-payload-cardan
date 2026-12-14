#!/usr/bin/env python3
"""
compare_v2_v3_offline.py  -  V2 (checkpoints_v2c) vs V3 (A1) on the SAME test windows, plus the ladder in between.

The own-test numbers in the two eval_summary files are not comparable: V2 was tested on episodes of the old collection (8 % of
the rows with > 20 deg swing, zero-estimator angle RMSE 9 deg), V3 on the Collect V2 split (2 %, 5 deg). This tool evaluates every
model on the test episodes of the Collect V2 split (identical rows, identical labels, EMA weights as in train_tcn_v3.main):

    V2     Training/checkpoints_v2c       19 inputs, trained on the old data. Its inputs are rebuilt from the 19-channel dataset by
                                          inverting the soft-tanh clip and re-normalising with the checkpoint's own x_mean/x_std.
    A0     checkpoints_v3_ablation/A0_s42 v2 recipe on the new data (35 epochs): effect of the DATA
    A1e35  checkpoints_v3_a1_e35_frozen   + drag-corrected T_psi and velocity inputs (21 inputs), 35 epochs: effect of H1
    V3     checkpoints_v3_ablation/A1_s42 same, 100 epochs: effect of training length

Metrics (steady rows, deployment horizon for tau): pooled / winsorised / per-episode angle RMSE, rate RMSE, tau RMSE and reduction
vs zero, errors by horizontal-speed bin and by swing amplitude, the speed-proportional bias (slope of the angle error against the
yaw-free velocity, the signature found in campaign E1), the rod prior and zero baselines, paired episode bootstrap of the differences.

Run from the project root with the training environment (GPU optional):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\compare_v2_v3_offline.py [--no_figures] [--bootstrap 2000]
Writes claude_tool/compare_out/compare_v2_v3.json (+ figures).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_DIR / "Training"
sys.path.insert(0, str(TRAINING_DIR))

import train_tcn_v3 as t  # noqa: E402

# PARAMETERS ---------------------------------------------------------------------------------------------
DS_DRAG = TRAINING_DIR / "norm_dataset_v3"               # 21 inputs (drag-corrected T_psi + v_psi_x/y)
DS_NODRAG = TRAINING_DIR / "norm_dataset_v3_nodrag"      # 19 inputs (v2 layout), same episodes and split
DATASET_FILE, STATS_FILE = "norm_dataset.npz", "norm_stats.json"
# key, label, checkpoint, dataset the checkpoint's inputs come from
MODELS = [
    ("V2", "V2 (v2c, old data)", TRAINING_DIR / "checkpoints_v2c" / "best_tcn_v4.pt", DS_NODRAG),
    ("A0", "A0: v2 recipe, new data, 35 ep", TRAINING_DIR / "checkpoints_v3_ablation" / "A0_s42" / "best_tcn_v3.pt", DS_NODRAG),
    ("A1e35", "A1 +drag, 35 ep", TRAINING_DIR / "checkpoints_v3_a1_e35_frozen" / "best_tcn_v3.pt", DS_DRAG),
    ("V3", "V3 = A1 +drag, 100 ep", TRAINING_DIR / "checkpoints_v3_ablation" / "A1_s42" / "best_tcn_v3.pt", DS_DRAG),
]
AUX_MODEL_KEY = "V3"                                    # its 21-channel store supplies the yaw-free velocity and the NED speed
PAIRS = [("V3", "V2"), ("V3", "A0"), ("V3", "A1e35"), ("A0", "V2")]   # (new, reference) for the bootstrap
SPEED_BINS_MS = t.V3_SPEED_BIN_EDGES_MS
SPEED_BIN_MIN_ROWS = t.V3_SPEED_BIN_MIN_ROWS
AMP_BINS_DEG = (0.0, 5.0, 20.0, 1e9)
WINSOR_PERCENTILE = 99.0
VEL_FEATURES = ("v_psi_x", "v_psi_y")
BOOTSTRAP_DEFAULT = 2000
BOOTSTRAP_SEED = 0
OUT_DIR = PROJECT_DIR / "claude_tool" / "compare_out"
DAMP_CFG = {"kappa": 1.0, "zeta": 1.0, "a_max": 2.5}    # only used to build the (unused here) damping labels of the store
COLORS = {"V2": "#D55E00", "A0": "#E69F00", "A1e35": "#56B4E9", "V3": "#0072B2"}   # Okabe-Ito
# --------------------------------------------------------------------------------------------------------


def normalize_x(raw: np.ndarray, mean, std, clip: float, mode: str, knee_ratio: float) -> np.ndarray:
    """Same arithmetic as tcn_node_v3.normalize / preprocess (verified there to 0.0)."""
    x = (np.asarray(raw, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)
    if clip > 0.0:
        if mode == "soft_tanh":
            knee = clip * knee_ratio
            margin = clip - knee
            excess = np.abs(x) - knee
            alt = excess > 0.0
            x[alt] = np.sign(x[alt]) * (knee + margin * np.tanh(excess[alt] / margin))
        elif mode == "tanh":
            x = clip * np.tanh(x / clip)
        else:
            x = np.clip(x, -clip, clip)
    return x


def load_ds(folder: Path) -> Dict[str, Any]:
    return t.load_dataset_splits(folder / DATASET_FILE, folder / STATS_FILE)


def test_inputs_for(ds: Dict[str, Any], norm: Dict[str, Any]) -> Tuple[List[np.ndarray], bool]:
    """Test-episode inputs in the normalisation of the checkpoint (re-normalised when it differs from the dataset's)."""
    same = (np.allclose(np.asarray(norm["x_mean"]), ds["x_mean"], rtol=1e-5, atol=1e-8)
            and np.allclose(np.asarray(norm["x_std"]), ds["x_std"], rtol=1e-5, atol=1e-8))
    if same:
        return list(ds["test"][0]), False
    win = ds["window_config"]
    out = []
    for x in ds["test"][0]:
        raw = t.unnormalize_x(x, ds["x_mean"], ds["x_std"], x_clip=float(win["x_clip"]), x_clip_mode=str(win["x_clip_mode"]),
                              soft_clip_knee_ratio=float(win["soft_clip_knee_ratio"]))
        out.append(normalize_x(raw, norm["x_mean"], norm["x_std"], float(norm["x_clip"]), str(norm["x_clip_mode"]),
                               float(norm["soft_clip_knee_ratio"])).astype(np.float32))
    return out, True


def build_store(ds: Dict[str, Any], x_list: List[np.ndarray], device: torch.device, dyn_fn, horizons) -> Any:
    win, pp = ds["window_config"], ds["physical_params"]
    names = ds["feature_names"]
    ctx = [names.index(n) for n in t.CTX_FEATURE_NAMES]
    x_norm_cfg = {"x_mean": ds["x_mean"], "x_std": ds["x_std"], "x_clip": win["x_clip"], "x_clip_mode": win["x_clip_mode"],
                  "soft_clip_knee_ratio": win["soft_clip_knee_ratio"], "mp_idx": ctx[0], "l_idx": ctx[1]}
    return t.GPUResidentEpisodeStoreV4(
        x_list, ds["test"][1], int(ds["fast_len"]), int(ds["slow_len"]), int(ds["slow_stride"]), horizons, device,
        episodes_taut=ds["test_taut"], episodes_in3=ds["test_in3"], episodes_physics_state=ds["test_physics_state"],
        episodes_traj_type=ds["test_traj_type"], physical_params=pp, x_norm_cfg=x_norm_cfg, dyn_fn=dyn_fn, limits=pp, damp_cfg=DAMP_CFG)


def build_model(ck: Dict[str, Any], ds: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Any, int]:
    cfg, norm, pp, win = ck["config"], ck["norm"], ds["physical_params"], ds["window_config"]
    names = ds["feature_names"]
    in_dim = int(cfg["in_dim"])
    if in_dim != len(names):
        raise ValueError(f"checkpoint has {in_dim} inputs, dataset {len(names)}")
    horizons = tuple(int(h) for h in cfg["horizons"])
    dep_idx = horizons.index(t.DEPLOYMENT_HORIZON)
    ctx = [names.index(n) for n in t.CTX_FEATURE_NAMES]
    mask = np.asarray(cfg["input_mask"], dtype=np.float32) if "input_mask" in cfg else np.ones(in_dim, dtype=np.float32)
    model = t.PhysicsInformedPayloadTCN(
        in_dim, cfg["fast_dilations"], cfg["slow_dilations"], int(cfg["fast_ch"]), int(cfg["slow_ch"]), int(cfg["fusion_dim"]),
        int(cfg["kernel_size"]), float(cfg["dropout"]), horizons, ctx, np.asarray(norm["x_mean"]), np.asarray(norm["x_std"]),
        float(norm["x_clip"]), str(norm["x_clip_mode"]), float(norm["soft_clip_knee_ratio"]),
        np.asarray(norm["y_mean"])[2:6], np.maximum(np.asarray(norm["y_std"])[2:6], 1e-6),
        np.asarray(norm["y_mean"])[:2], np.maximum(np.asarray(norm["y_std"])[:2], 1e-6),
        float(norm["offset_scale"]), pp["mq"], pp["g"], pp["lz"],
        input_mask=mask, with_unc=bool(cfg.get("with_unc", False)), deploy_idx=dep_idx).to(device)
    missing, unexpected = model.load_state_dict(ck["ema_state_dict"]["module"], strict=False)
    if unexpected or set(missing) - {"input_mask"}:
        raise ValueError(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    nrm = t.V4Norms({"y_mean": np.asarray(norm["y_mean"]), "y_std": np.asarray(norm["y_std"])},
                    np.asarray(norm["a_damp_mean"]), np.asarray(norm["a_damp_std"]), device, float(norm["offset_scale"]))
    return model.eval(), nrm, dep_idx


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def summarize(P: Dict[str, np.ndarray], speed: np.ndarray, ep_id: np.ndarray, v_psi: np.ndarray) -> Dict[str, Any]:
    deg = 180.0 / np.pi
    e_ang = P["sw_pred"][:, :2] - P["sw_true"][:, :2]
    e_rate = P["sw_pred"][:, 2:] - P["sw_true"][:, 2:]
    e_tau = P["comp_pred"][:, :2] - P["comp_true"][:, :2]
    ang_se = np.mean(e_ang ** 2, axis=1)
    tau_se = np.mean(e_tau ** 2, axis=1)
    cap = np.percentile(np.abs(e_ang), WINSOR_PERCENTILE)
    n_ep = int(ep_id.max()) + 1
    n_k = np.bincount(ep_id, minlength=n_ep).astype(np.float64)
    ang_ss = np.bincount(ep_id, weights=ang_se, minlength=n_ep)
    tau_ss = np.bincount(ep_id, weights=tau_se, minlength=n_ep)
    ep_rmse_deg = np.sqrt(ang_ss / n_k) * deg
    zero_tau = _rmse(P["comp_true"][:, :2])
    out: Dict[str, Any] = {
        "n_rows": int(len(speed)), "n_episodes": n_ep,
        "angle_rmse_deg": float(np.sqrt(ang_se.mean()) * deg),
        "angle_rmse_deg_w99": _rmse(np.clip(e_ang, -cap, cap)) * deg,
        "angle_mae_deg": float(np.mean(np.abs(e_ang)) * deg),
        "angle_episode_median_deg": float(np.median(ep_rmse_deg)), "angle_episode_p90_deg": float(np.percentile(ep_rmse_deg, 90)),
        "angle_episode_max_deg": float(ep_rmse_deg.max()),
        "angle_top5_episode_share_of_sq_err": float(np.sort(ang_ss)[-5:].sum() / ang_ss.sum()),
        "rate_rmse_rads": _rmse(e_rate),
        "tau_rmse_deploy_nm": _rmse(e_tau), "tau_zero_rmse_nm": zero_tau,
        "tau_reduction_vs_zero_pct": float(100.0 * (1.0 - _rmse(e_tau) / max(zero_tau, 1e-12))),
        "zero_angle_rmse_deg": _rmse(P["sw_true"][:, :2]) * deg,
        "rod_prior_angle_rmse_deg": _rmse(P["prior"] - P["sw_true"][:, :2]) * deg,
        "_per_episode": {"n": n_k.tolist(), "ang_ss": ang_ss.tolist(), "tau_ss": tau_ss.tolist()},
    }
    bins = []
    for lo, hi in zip(SPEED_BINS_MS[:-1], SPEED_BINS_MS[1:]):
        m = (speed >= lo) & (speed < hi)
        if m.sum() < SPEED_BIN_MIN_ROWS:
            bins.append({"lo": lo, "hi": hi, "n": int(m.sum())})
            continue
        z = _rmse(P["comp_true"][m, :2])
        bins.append({"lo": lo, "hi": hi, "n": int(m.sum()), "angle_rmse_deg": _rmse(e_ang[m]) * deg,
                     "rod_prior_deg": _rmse(P["prior"][m] - P["sw_true"][m, :2]) * deg, "zero_deg": _rmse(P["sw_true"][m, :2]) * deg,
                     "tau_rmse_nm": _rmse(e_tau[m]), "tau_reduction_pct": float(100.0 * (1.0 - _rmse(e_tau[m]) / max(z, 1e-12)))})
    out["by_speed"] = bins
    amp = np.degrees(np.max(np.abs(P["sw_true"][:, :2]), axis=1))
    out["by_swing_amplitude"] = []
    for lo, hi in zip(AMP_BINS_DEG[:-1], AMP_BINS_DEG[1:]):
        m = (amp >= lo) & (amp < hi)
        out["by_swing_amplitude"].append({"lo_deg": lo, "hi_deg": hi, "n": int(m.sum()), "fraction": float(m.mean()),
                                          "angle_rmse_deg": _rmse(e_ang[m]) * deg if m.sum() else float("nan")})
    # speed-proportional bias: alpha error against the yaw-free vy, beta error against vx (campaign E1: beta ~ -1.45 deg per m/s * vx)
    slopes = {}
    for name, e_col, v_col in (("beta_vs_vx", 1, 0), ("alpha_vs_vy", 0, 1)):
        v, e = v_psi[:, v_col], e_ang[:, e_col] * deg
        a = np.vstack([v, np.ones_like(v)]).T
        coef, *_ = np.linalg.lstsq(a, e, rcond=None)
        res = e - a @ coef
        slopes[name] = {"slope_deg_per_mps": float(coef[0]), "intercept_deg": float(coef[1]),
                        "r2": float(1.0 - res.var() / max(e.var(), 1e-12))}
    out["speed_bias"] = slopes
    return out


def bootstrap_diff(ss_new: np.ndarray, ss_ref: np.ndarray, n_k: np.ndarray, n_boot: int, scale: float) -> Dict[str, float]:
    """Paired episode bootstrap of pooled RMSE(new) - RMSE(ref) and of the ratio."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(n_k), size=(n_boot, len(n_k)))
    den = n_k[idx].sum(axis=1)
    r_new = np.sqrt(ss_new[idx].sum(axis=1) / den) * scale
    r_ref = np.sqrt(ss_ref[idx].sum(axis=1) / den) * scale
    d, ratio = r_new - r_ref, r_new / r_ref
    return {"diff_mean": float(d.mean()), "diff_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "ratio_mean": float(ratio.mean()), "ratio_ci95": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
            "p_new_better": float((d < 0).mean())}


def print_report(keys: List[str], labels: Dict[str, str], R: Dict[str, Dict[str, Any]]) -> None:
    w = 12
    head = f"{'':44s}" + "".join(f"{k:>{w}s}" for k in keys)
    print("\n" + "=" * len(head))
    print("TEST SPLIT OF COLLECT V2 (same rows for every model), steady state, EMA weights")
    for k in keys:
        print(f"  {k:6s}= {labels[k]}")
    print("=" * len(head))
    print(head)

    def row(title: str, fn, fmt: str = "{:.3f}") -> None:
        print(f"{title:44s}" + "".join(f"{fmt.format(fn(R[k])):>{w}s}" for k in keys))

    row("angle RMSE pooled [deg]", lambda r: r["angle_rmse_deg"])
    row("angle RMSE winsorised P99 [deg]", lambda r: r["angle_rmse_deg_w99"])
    row("angle RMSE per-episode median [deg]", lambda r: r["angle_episode_median_deg"])
    row("angle RMSE per-episode p90 [deg]", lambda r: r["angle_episode_p90_deg"])
    row("top-5 episodes' share of sq. error", lambda r: r["angle_top5_episode_share_of_sq_err"], "{:.2f}")
    row("swing-rate RMSE [rad/s]", lambda r: r["rate_rmse_rads"], "{:.4f}")
    row("tau RMSE at deploy horizon [N.m]", lambda r: r["tau_rmse_deploy_nm"], "{:.4f}")
    row("tau reduction vs zero [%]", lambda r: r["tau_reduction_vs_zero_pct"], "{:.1f}")
    k0 = keys[0]
    print(f"{'baselines (model independent):':44s}zero angle {R[k0]['zero_angle_rmse_deg']:.2f} deg | rod prior {R[k0]['rod_prior_angle_rmse_deg']:.2f} deg "
          f"| zero tau {R[k0]['tau_zero_rmse_nm']:.4f} N.m")
    print("\nangle RMSE [deg] by horizontal speed (rows, then per model)")
    for i, b in enumerate(R[k0]["by_speed"]):
        if "angle_rmse_deg" not in b:
            continue
        print(f"  {b['lo']:.1f}-{b['hi']:.1f} m/s  n={b['n']:7d}".ljust(44) + "".join(f"{R[k]['by_speed'][i]['angle_rmse_deg']:{w}.3f}" for k in keys)
              + f"   (rod prior {b['rod_prior_deg']:.2f}, zero {b['zero_deg']:.2f})")
    print("\ntau reduction vs zero [%] by horizontal speed")
    for i, b in enumerate(R[k0]["by_speed"]):
        if "tau_reduction_pct" in b:
            print(f"  {b['lo']:.1f}-{b['hi']:.1f} m/s".ljust(44) + "".join(f"{R[k]['by_speed'][i]['tau_reduction_pct']:{w}.1f}" for k in keys))
    print("\nangle RMSE [deg] by true swing amplitude")
    for i, b in enumerate(R[k0]["by_swing_amplitude"]):
        hi = "inf" if b["hi_deg"] > 1e6 else f"{b['hi_deg']:.0f}"
        print(f"  {b['lo_deg']:.0f}-{hi} deg  rows {100 * b['fraction']:.1f}%".ljust(44)
              + "".join(f"{R[k]['by_swing_amplitude'][i]['angle_rmse_deg']:{w}.3f}" for k in keys))
    print("\nspeed-proportional angle bias (error = slope * yaw-free velocity + intercept), deg per m/s [R2]")
    for name in ("beta_vs_vx", "alpha_vs_vy"):
        print(f"  {name}".ljust(44) + "".join(f"{R[k]['speed_bias'][name]['slope_deg_per_mps']:+7.2f} [{R[k]['speed_bias'][name]['r2']:.2f}]".rjust(w)
                                           for k in keys))


def make_figures(keys: List[str], labels: Dict[str, str], R: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k0 = keys[0]
    bins = [i for i, b in enumerate(R[k0]["by_speed"]) if "angle_rmse_deg" in b]
    xs = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for k in keys:
        y = [R[k]["by_speed"][i]["angle_rmse_deg"] for i in bins]
        ax.plot(xs, y, "-o", color=COLORS[k], lw=1.6, ms=6, mec="white", mew=1.0, label=labels[k])
    ax.plot(xs, [R[k0]["by_speed"][i]["rod_prior_deg"] for i in bins], "--", color="#555555", lw=1.2, label="rod prior (no learning)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{R[k0]['by_speed'][i]['lo']:g}-{R[k0]['by_speed'][i]['hi']:g}" for i in bins])
    ax.set_xlabel("horizontal speed [m/s]")
    ax.set_ylabel("swing-angle RMSE [deg]")
    ax.set_title("Swing-angle error by speed, same test rows (Collect V2 test split)")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_angle_by_speed.png", dpi=160)
    plt.close(fig)

    # per-episode RMSE: V3 against V2 and against A0
    n_k = np.asarray(R[k0]["_per_episode"]["n"])
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, ref in zip(axs, ("V2", "A0")):
        if ref not in R or "V3" not in R:
            continue
        a = np.degrees(np.sqrt(np.asarray(R[ref]["_per_episode"]["ang_ss"]) / n_k))
        b = np.degrees(np.sqrt(np.asarray(R["V3"]["_per_episode"]["ang_ss"]) / n_k))
        lim = (min(a.min(), b.min()) * 0.8, max(a.max(), b.max()) * 1.25)
        ax.scatter(a, b, s=22, color=COLORS["V3"], edgecolor="white", linewidth=0.5, alpha=0.9)
        ax.plot(lim, lim, color="#555555", lw=1.0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"{ref} per-episode angle RMSE [deg]")
        ax.set_ylabel("V3 per-episode angle RMSE [deg]")
        ax.set_title(f"V3 below the line = better ({int((b < a).sum())}/{len(a)} episodes)", fontsize=9)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_per_episode.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    datasets: Dict[Path, Dict[str, Any]] = {}
    dyn_fn, _ = t.load_payload_dynamics()
    R: Dict[str, Dict[str, Any]] = {}
    labels = {k: lab for k, lab, _, _ in MODELS}
    ref_rows: Optional[np.ndarray] = None
    ref_truth: Optional[np.ndarray] = None
    aux: Dict[str, np.ndarray] = {}
    notes: Dict[str, str] = {}

    for key, label, ckpt, ds_dir in MODELS:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        ds = datasets.setdefault(ds_dir, load_ds(ds_dir))
        x_list, converted = test_inputs_for(ds, ck["norm"])
        notes[key] = f"inputs re-normalised with the checkpoint's own x_mean/x_std" if converted else "inputs as stored in the dataset"
        horizons = tuple(int(h) for h in ck["config"]["horizons"])
        store = build_store(ds, x_list, device, dyn_fn, horizons)
        model, nrm, dep_idx = build_model(ck, ds, device)
        P = t.collect_predictions(model, store, nrm, store.steady_idx, dep_idx, t.EVAL_BATCH_SIZE)
        idx_cpu = store.steady_idx.cpu().numpy()
        if ref_rows is None:
            ref_rows, ref_truth = idx_cpu, P["sw_true"]
        elif not (np.array_equal(ref_rows, idx_cpu) and np.allclose(ref_truth, P["sw_true"], atol=1e-6)):
            raise AssertionError(f"{key}: rows / labels differ from the first model: not the same test windows")
        if key == AUX_MODEL_KEY or not aux:
            lens = store.steady_ep_lens.cpu().numpy()
            aux["ep_id"] = np.repeat(np.arange(len(lens)), lens)
            aux["speed"] = store.S[store.steady_idx][:, t.V3_PHYS_STATE_DQ_COLS[0]:t.V3_PHYS_STATE_DQ_COLS[1]].norm(dim=-1).cpu().numpy()
            if ds["x_mean"].shape[0] == 21:
                vi = [ds["feature_names"].index(n) for n in VEL_FEATURES]
                win = ds["window_config"]
                raw = t.unnormalize_x(store.X[store.steady_idx].cpu().numpy(), ds["x_mean"], ds["x_std"], x_clip=float(win["x_clip"]),
                                      x_clip_mode=str(win["x_clip_mode"]), soft_clip_knee_ratio=float(win["soft_clip_knee_ratio"]))
                aux["v_psi"] = raw[:, vi]
        R[key] = {"_P": P}
        print(f"[{key}] {label}: {len(idx_cpu):,} rows, {len(lens)} episodes | {notes[key]} | epoch {ck.get('epoch')} | {time.perf_counter() - t0:.0f}s")
        del model, store
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "v_psi" not in aux:
        raise RuntimeError("no 21-channel model among MODELS: yaw-free velocity unavailable")
    for key in R:
        R[key] = summarize(R[key]["_P"], aux["speed"], aux["ep_id"], aux["v_psi"])
    keys = [k for k, _, _, _ in MODELS]
    print_report(keys, labels, R)

    n_k = np.asarray(R[keys[0]]["_per_episode"]["n"])
    boot: Dict[str, Any] = {}
    print("\npaired episode bootstrap (new - reference), pooled quantities")
    for new, ref in PAIRS:
        if new not in R or ref not in R:
            continue
        a = bootstrap_diff(np.asarray(R[new]["_per_episode"]["ang_ss"]), np.asarray(R[ref]["_per_episode"]["ang_ss"]), n_k, args.bootstrap, 180 / np.pi)
        b = bootstrap_diff(np.asarray(R[new]["_per_episode"]["tau_ss"]), np.asarray(R[ref]["_per_episode"]["tau_ss"]), n_k, args.bootstrap, 1.0)
        boot[f"{new}_vs_{ref}"] = {"angle_deg": a, "tau_nm": b}
        print(f"  {new:6s} vs {ref:6s}: angle RMSE ratio {a['ratio_mean']:.3f} [{a['ratio_ci95'][0]:.3f}, {a['ratio_ci95'][1]:.3f}] "
              f"(diff {a['diff_mean']:+.3f} deg) P(new better)={a['p_new_better']:.3f} | tau RMSE ratio {b['ratio_mean']:.3f} "
              f"[{b['ratio_ci95'][0]:.3f}, {b['ratio_ci95'][1]:.3f}]")

    out = {"models": {k: {kk: vv for kk, vv in R[k].items() if kk != "_per_episode"} for k in keys}, "bootstrap": boot, "notes": notes,
           "labels": labels, "bootstrap_resamples": args.bootstrap}
    (args.out_dir / "compare_v2_v3.json").write_text(json.dumps(out, indent=2, allow_nan=True), encoding="utf-8")
    if not args.no_figures:
        make_figures(keys, labels, R, args.out_dir)
    print(f"\n[DONE] {args.out_dir}  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
