"""
train_tcn_v4.py
TCN hai đầu ra, cả hai gắn với dynamics_torch.py:

  (A) 4 trạng thái payload yaw-free [alpha, beta, d_alpha, d_beta]  -> thay cảm biến góc lắc (MỤC TIÊU CHÍNH)
  (B) moment bù tau_comp (x, y) tại các horizon HORIZONS (0..10 bước = 0..80 ms) -> bù trễ động cơ cho SMC attitude

Khác v3:
  - 4 trạng thái là loss chính (v3: torque lấn át, trạng thái chỉ là phụ 0.35).
  - dynamics_torch dùng 2 chỗ, bật từ epoch 1:
      1) physics_swing_acceleration_loss: gia tốc góc lắc suy ra từ trạng thái dự đoán phải khớp gia tốc thật.
      2) physics_tau_consistency_loss: giải mã tau = W^-1 (Q_full(trạng thái dự đoán) - Q_nom) bằng đúng
         công thức sinh nhãn, so với nhãn tau. Tham số vật lý (mp, L, lx, ly, lz, I...) vào dynamics qua in3
         nên mạng không cần ước lượng chúng.
  - Offset (lx, ly): mặc định KHÔNG có nhánh ước lượng riêng (--w_offset 0). Bật --w_offset > 0 để thêm lại nhánh phụ.
  - Chọn checkpoint theo góc + vận tốc góc + tau (steady và cold).

Tái sử dụng từ train_tcn_v3.py: load_dataset_splits, GPUResidentEpisodeStore, TCN encoder, EMA, scheduler,
phép đổi yaw-free <-> inertial, physics_swing_acceleration_loss. Đặt cạnh train_tcn_v3.py và dynamics_torch.py.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_tcn_v3 as v3


# ==============================================================================
# MODEL
# ==============================================================================
class PayloadTorqueTCN(nn.Module):
    """Dual-rate causal TCN -> (state4, tau[H,2], offset2|None), tất cả ở dạng chuẩn hóa."""

    def __init__(
        self, in_dim, fast_dilations, slow_dilations, fast_ch, slow_ch, fusion_dim, kernel_size,
        dropout, horizons: Sequence[int], mp_idx: int, l_idx: int, use_offset_aux: bool = False,
    ):
        super().__init__()
        self.horizons = tuple(int(h) for h in horizons)
        if self.horizons[0] != 0 or list(self.horizons) != sorted(self.horizons):
            raise ValueError(f"Horizons phải tăng dần và bắt đầu từ 0, nhận {self.horizons}")
        self.mp_idx, self.l_idx = int(mp_idx), int(l_idx)
        self.fusion_dim = int(fusion_dim)
        self.use_offset_aux = bool(use_offset_aux)
        self.fast_encoder = v3.CausalTCNEncoder(in_dim, fast_ch, fast_dilations, kernel_size, dropout)
        self.slow_encoder = v3.CausalTCNEncoder(in_dim, slow_ch, slow_dilations, kernel_size, dropout)
        self.fast_proj = nn.Linear(fast_ch, fusion_dim)
        self.slow_proj = nn.Linear(slow_ch, fusion_dim)
        self.fusion_gate = nn.Linear(fast_ch + slow_ch, fusion_dim)
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        # FiLM khởi tạo đồng nhất: chỉ điều kiện hóa theo [mp_hat, L khai báo] (đã biết, không ước lượng)
        self.physics_film = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2 * fusion_dim))
        nn.init.zeros_(self.physics_film[-1].weight)
        nn.init.zeros_(self.physics_film[-1].bias)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.state_head = nn.Sequential(nn.Linear(fusion_dim, 64), nn.SiLU(), nn.Linear(64, 4))
        self.offset_head = (
            nn.Sequential(nn.Linear(slow_ch, 32), nn.SiLU(), nn.Linear(32, 2)) if self.use_offset_aux else None
        )
        extra = 4 + (2 if self.use_offset_aux else 0)
        self.tau_trunk = nn.Sequential(nn.Linear(fusion_dim + extra, 64), nn.SiLU())
        self.tau_base = nn.Linear(64, 2)
        self.n_res = len(self.horizons) - 1
        self.tau_res = nn.Linear(64, self.n_res * 2) if self.n_res > 0 else None

    def forward(self, x_fast: torch.Tensor, x_slow: torch.Tensor):
        hf = self.fast_encoder(x_fast)
        hs = self.slow_encoder(x_slow)
        ctx = torch.stack([x_fast[:, self.mp_idx, -1], x_fast[:, self.l_idx, -1]], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([hf, hs], dim=-1)))
        fused = self.fusion_norm(gate * self.fast_proj(hf) + (1.0 - gate) * self.slow_proj(hs))
        d_gamma, beta = torch.split(self.physics_film(ctx), self.fusion_dim, dim=-1)
        feat = self.drop(self.act((1.0 + d_gamma) * fused + beta))

        state = self.state_head(feat)
        off = self.offset_head(hs) if self.offset_head is not None else None
        parts = [feat, state] + ([off] if off is not None else [])
        t = self.tau_trunk(torch.cat(parts, dim=-1))
        base = self.tau_base(t).unsqueeze(1)
        if self.tau_res is not None:
            res = self.tau_res(t).view(-1, self.n_res, 2)
            tau = torch.cat([base, base + res], dim=1)
        else:
            tau = base
        return state, tau, off


# ==============================================================================
# PHYSICS: tau giải mã từ trạng thái dự đoán qua dynamics_torch (đúng công thức sinh nhãn)
# ==============================================================================
def physics_tau_consistency_loss(
    swing_pred_norm: torch.Tensor,
    physics_state: torch.Tensor,
    in3_phys: torch.Tensor,
    tau_label_h0: torch.Tensor,      # (B, 2) Nm, vật lý
    y_mean: torch.Tensor,
    y_std: torch.Tensor,
    physics_valid: torch.Tensor,
    dyn_fn,
    nominal_in3: torch.Tensor,       # (10,) [mq, mp_nom, lx_nom, ly_nom, lz, 1, g, Ixx, Iyy, Izz]
    tau_mode: str,
    limits: Dict[str, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type=swing_pred_norm.device.type, enabled=False):
        sw = swing_pred_norm.float() * y_std[2:6].float() + y_mean[2:6].float()
        finite_sw = torch.isfinite(sw).all(dim=1)
        sw = torch.nan_to_num(sw, nan=0.0, posinf=0.0, neginf=0.0)
        al, rl = v3.PHYSICS_DEFAULTS["max_angle_rad"], v3.PHYSICS_DEFAULTS["max_rate_rads"]
        sw = torch.stack(
            [sw[:, 0].clamp(-al, al), sw[:, 1].clamp(-al, al), sw[:, 2].clamp(-rl, rl), sw[:, 3].clamp(-rl, rl)],
            dim=-1,
        )
        st = physics_state.float()
        finite_st = torch.isfinite(st).all(dim=1)
        st = torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
        q_gt, dq_gt = st[:, 0:8], st[:, 8:16]
        ddq = torch.cat([st[:, 16:22], st[:, 22:24]], dim=-1)

        a_i, b_i, da_i, db_i = v3.yaw_free_to_inertial_swing_torch(sw, q_gt[:, 5], dq_gt[:, 5])
        a_i = a_i.clamp(-al, al)
        q_state = torch.cat([q_gt[:, 0:6], a_i.unsqueeze(-1), b_i.unsqueeze(-1)], dim=-1)
        dq_state = torch.cat([dq_gt[:, 0:6], da_i.unsqueeze(-1), db_i.unsqueeze(-1)], dim=-1)

        min_l, max_l = float(limits.get("min_rope_length", 0.2)), float(limits.get("max_rope_length", 3.0))
        in3_f = in3_phys.float()
        ok_params = (
            torch.isfinite(in3_f).all(dim=1) & (in3_f[:, 0] > 0.0) & (in3_f[:, 1] > v3.PHYSICS_DEFAULTS["min_mp_kg"])
            & (in3_f[:, 5] >= min_l * 0.5) & (in3_f[:, 5] <= max_l * 1.5) & (in3_f[:, 6] > 0.0)
            & (torch.cos(a_i).abs() > 1e-3)
        )
        in3 = torch.nan_to_num(in3_f, nan=0.0, posinf=0.0, neginf=0.0).clone()
        in3[:, 0] = in3[:, 0].clamp(0.1, 100.0)
        in3[:, 1] = in3[:, 1].clamp(v3.PHYSICS_DEFAULTS["min_mp_kg"], 10.0)
        in3[:, 2:5] = in3[:, 2:5].clamp(-1.0, 1.0)
        in3[:, 5] = in3[:, 5].clamp(min_l, max_l)
        in3[:, 6] = in3[:, 6].clamp(1.0, 20.0)
        in3[:, 7:10] = in3[:, 7:10].clamp(1e-5, 10.0)

        M, C, G, B = dyn_fn(q_state, dq_state, in3)
        q_full = torch.bmm(M, ddq.unsqueeze(-1)).squeeze(-1) + torch.bmm(C, dq_state.unsqueeze(-1)).squeeze(-1) + G
        if tau_mode == "residual":
            nom = in3.clone()
            nom[:, 1] = nominal_in3[1].float()
            nom[:, 2] = nominal_in3[2].float()
            nom[:, 3] = nominal_in3[3].float()
            Mn, Cn, Gn, _ = dyn_fn(q_state, dq_state, nom)
            q_nom = torch.bmm(Mn, ddq.unsqueeze(-1)).squeeze(-1) + torch.bmm(Cn, dq_state.unsqueeze(-1)).squeeze(-1) + Gn
            load = q_full[:, 3:6] - q_nom[:, 3:6]
        else:  # "full"
            load = q_full[:, 3:6]
        W = B[:, 3:6, 1:4]
        sol, info = torch.linalg.solve_ex(W, load.unsqueeze(-1))
        tau_dec = sol.squeeze(-1)[:, :2]

        valid = physics_valid & ok_params & finite_sw & finite_st & (info == 0) & torch.isfinite(tau_dec).all(dim=1)
        err = (torch.nan_to_num(tau_dec, nan=0.0, posinf=0.0, neginf=0.0) - tau_label_h0.float()) / y_std[:2].float()
        per = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none").mean(dim=1)
        loss = (per * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
        return loss, valid.sum()


# ==============================================================================
# EVAL
# ==============================================================================
@torch.no_grad()
def evaluate(model, store, y_mean, y_std, hw: np.ndarray, active_tau: Sequence[int], dep_idx: int,
             stride: int, mode: str, batch_size: int) -> Dict[str, Any]:
    model.eval()
    pool = store.steady_idx if mode == "steady" else store.cold_idx
    if len(pool) == 0:
        return {}
    idx = pool[::stride]
    tm, ts = y_mean[:2].view(1, 1, 2), y_std[:2].view(1, 1, 2)
    sm, ss = y_mean[2:6].view(1, 4), y_std[2:6].view(1, 4)
    St, Sp, Tt, Tp = [], [], [], []
    for s in range(0, len(idx), batch_size):
        g = idx[s : s + batch_size]
        xf, xs, y_tau, y_sw, _ = store.fetch_batch(g)
        st, tau, _ = model(xf, xs)
        Sp.append((st * ss + sm).float().cpu().numpy())
        St.append(y_sw.float().cpu().numpy())
        Tp.append((tau * ts + tm).float().cpu().numpy())
        Tt.append(y_tau.float().cpu().numpy())
    St, Sp, Tt, Tp = map(np.concatenate, (St, Sp, Tt, Tp))
    e = Sp - St
    out: Dict[str, Any] = {"n_samples": int(len(St))}
    for i, n in enumerate(["alpha", "beta", "d_alpha", "d_beta"]):
        out[f"rmse_{n}"] = float(np.sqrt(np.mean(e[:, i] ** 2)))
        out[f"r2_{n}"] = float(v3.compute_r2(St[:, i], Sp[:, i]))
        out[f"zero_baseline_rmse_{n}"] = float(np.sqrt(np.mean(St[:, i] ** 2)))
    out["angle_rmse_rad"] = float(np.sqrt(np.mean(e[:, :2] ** 2)))
    out["angle_rmse_deg"] = float(np.degrees(out["angle_rmse_rad"]))
    out["rate_rmse_rads"] = float(np.sqrt(np.mean(e[:, 2:] ** 2)))

    ax = [i for i, a in enumerate(active_tau) if a]
    per_h = np.array([np.sqrt(np.mean((Tp[:, h, ax] - Tt[:, h, ax]) ** 2)) for h in range(Tt.shape[1])])
    zero_h = np.array([np.sqrt(np.mean(Tt[:, h, ax] ** 2)) for h in range(Tt.shape[1])])
    out["tau_rmse_per_horizon_nm"] = per_h.tolist()
    out["tau_zero_baseline_per_horizon_nm"] = zero_h.tolist()
    out["tau_weighted_rmse_nm"] = float((per_h * hw).sum() / hw.sum())
    out["tau_rmse_deploy_nm"] = float(per_h[dep_idx])
    out["tau_reduction_vs_zero_deploy_pct"] = float(100.0 * (1.0 - per_h[dep_idx] / max(zero_h[dep_idx], 1e-9)))
    for a, name in enumerate(["x", "y"]):
        if active_tau[a]:
            out[f"tau_r2_{name}_deploy"] = float(v3.compute_r2(Tt[:, dep_idx, a], Tp[:, dep_idx, a]))
    return out


def score_of(m: Dict[str, Any], a_sig: float, r_sig: float, t_sig: float, w_tau: float) -> float:
    return m["angle_rmse_rad"] / a_sig + m["rate_rmse_rads"] / r_sig + w_tau * m["tau_weighted_rmse_nm"] / t_sig


# ==============================================================================
# MAIN
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=v3.DATASET_PATH)
    p.add_argument("--stats", type=Path, default=v3.STATS_PATH)
    p.add_argument("--out_dir", type=Path, default=v3.PROJECT_DIR / "checkpoints_v4")
    p.add_argument("--device", default=v3.DEFAULT_DEVICE)
    p.add_argument("--seed", type=int, default=v3.RANDOM_SEED)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--samples_per_epoch", type=int, default=v3.SAMPLES_PER_EPOCH)
    p.add_argument("--batch_size", type=int, default=v3.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--weight_decay", type=float, default=v3.WEIGHT_DECAY)
    p.add_argument("--cold_start_prob", type=float, default=v3.COLD_START_PROB)
    p.add_argument("--sampling_alpha", type=float, default=v3.EPISODE_SAMPLING_ALPHA)
    p.add_argument("--fast_ch", type=int, default=v3.FAST_CHANNELS)
    p.add_argument("--slow_ch", type=int, default=v3.SLOW_CHANNELS)
    p.add_argument("--fusion_dim", type=int, default=v3.FUSION_DIM)
    p.add_argument("--kernel_size", type=int, default=v3.KERNEL_SIZE)
    p.add_argument("--dropout", type=float, default=v3.DROPOUT)
    p.add_argument("--ema_decay", type=float, default=v3.EMA_DECAY)
    p.add_argument("--huber_delta", type=float, default=1.0)
    # trọng số loss
    p.add_argument("--w_state", type=float, default=1.0, help="loss 4 trạng thái payload (chính)")
    p.add_argument("--w_tau", type=float, default=0.5, help="loss tau_comp đa horizon")
    p.add_argument("--w_slope", type=float, default=0.15)
    p.add_argument("--w_offset", type=float, default=0.0, help=">0 để thêm nhánh phụ ước lượng (lx, ly)")
    p.add_argument("--physics_weight", type=float, default=0.3, help="gia tốc góc lắc qua dynamics_torch")
    p.add_argument("--w_tau_phys", type=float, default=0.1, help="tau giải mã từ trạng thái dự đoán qua dynamics_torch")
    p.add_argument("--physics_ramp_epochs", type=int, default=3)
    p.add_argument("--accel_scale", type=float, default=5.0)
    p.add_argument("--w_tau_score", type=float, default=0.5, help="trọng số tau trong tiêu chí chọn checkpoint")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--skip_physics_sanity_check", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    v3.set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ds = v3.load_dataset_splits(args.dataset, args.stats)
    v3.print_dataset_audit(ds)
    win, pp = ds["window_config"], ds["physical_params"]
    fast_len, slow_len, slow_stride = int(ds["fast_len"]), int(ds["slow_len"]), int(ds["slow_stride"])
    mp_idx, l_idx = int(ds["mp_idx"]), int(ds["l_idx"])
    offset_scale = float(ds["offset_scale"])
    in_dim = ds["train"][0][0].shape[1]
    active_tau = list(ds["active_targets"])[:2]
    tau_mode = win.get("tau_mode", "residual")
    use_phys = (args.physics_weight > 0) or (args.w_tau_phys > 0)

    dyn_fn, sanity = None, {"skipped": True}
    if use_phys:
        if not (ds["physics_metadata_available"] and ds["physics_state_available"]):
            raise ValueError("Thiếu in3/physics_state: chạy lại preprocess hoặc đặt --physics_weight 0 --w_tau_phys 0.")
        dyn_fn, _ = v3.load_payload_dynamics()
        if not args.skip_physics_sanity_check:
            sanity = v3.offline_physics_sanity_check(ds, device)
    v3.PHYSICS_DEFAULTS["accel_loss_scale"] = float(args.accel_scale)
    nominal_in3 = torch.tensor(
        [pp["mq"], pp["mp_nom"], pp["lx_nom"], pp["ly_nom"], pp["lz"], 1.0, pp["g"], pp["Ixx"], pp["Iyy"], pp["Izz"]],
        device=device, dtype=torch.float32,
    )

    horizons = tuple(sorted(set(v3.HORIZONS)))
    dep_idx = horizons.index(v3.DEPLOYMENT_HORIZON)
    fast_dils, _ = v3.select_matched_dilations(fast_len, args.kernel_size)
    slow_dils, _ = v3.select_matched_dilations(slow_len, args.kernel_size)
    x_norm_cfg = {
        "x_mean": ds["x_mean"], "x_std": ds["x_std"], "x_clip": win["x_clip"],
        "x_clip_mode": win["x_clip_mode"], "soft_clip_knee_ratio": win["soft_clip_knee_ratio"],
        "mp_idx": mp_idx, "l_idx": l_idx,
    }

    def make_store(split: str):
        return v3.GPUResidentEpisodeStore(
            *ds[split], fast_len, slow_len, slow_stride, horizons, device,
            episodes_taut=ds[f"{split}_taut"], episodes_in3=ds[f"{split}_in3"],
            episodes_physics_state=ds["train_physics_state"] if split == "train" else None,
            episodes_traj_type=ds[f"{split}_traj_type"], physical_params=pp, x_norm_cfg=x_norm_cfg,
        )

    train_store, val_store, test_store = make_store("train"), make_store("val"), make_store("test")

    y_mean = torch.tensor(ds["y_mean"], device=device, dtype=torch.float32)
    y_std = torch.tensor(np.maximum(ds["y_std"], 1e-6), device=device, dtype=torch.float32)
    tau_mean, tau_std = y_mean[:2].view(1, 1, 2), y_std[:2].view(1, 1, 2)
    sw_mean, sw_std = y_mean[2:6].view(1, 4), y_std[2:6].view(1, 4)
    act_t = torch.tensor(active_tau, device=device, dtype=torch.float32).view(1, 1, 2)
    n_act = max(1.0, float(sum(active_tau)))
    a_sig = float(np.mean(ds["y_std"][2:4]))
    r_sig = float(np.mean(ds["y_std"][4:6]))
    t_sig = float(np.mean(ds["y_std"][:2][np.asarray(active_tau, dtype=bool)]))

    hw_np = v3.compute_horizon_weights(horizons, v3.DEPLOYMENT_HORIZON, v3.HORIZON_PRIORITY_SIGMA)
    hw = torch.tensor(hw_np, device=device).view(1, len(horizons), 1)
    h_diff = torch.tensor(np.maximum(np.diff(np.asarray(horizons, dtype=np.float32)), 1.0), device=device).view(1, -1, 1)

    use_off = args.w_offset > 0
    model = PayloadTorqueTCN(
        in_dim, fast_dils, slow_dils, args.fast_ch, args.slow_ch, args.fusion_dim, args.kernel_size,
        args.dropout, horizons, mp_idx, l_idx, use_offset_aux=use_off,
    ).to(device)
    ema = v3.ModelEMA(model, decay=args.ema_decay)
    print(f"[MODEL] params={sum(p.numel() for p in model.parameters()):,} | horizons={horizons} | offset_aux={use_off}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = v3.build_warmup_cosine_scheduler(opt, args.lr, v3.MIN_LEARNING_RATE, v3.LR_WARMUP_EPOCHS, args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config = {
        "model_version": "v4", "in_dim": in_dim, "fast_len": fast_len, "slow_len": slow_len, "slow_stride": slow_stride,
        "fast_dilations": fast_dils, "slow_dilations": slow_dils, "fast_ch": args.fast_ch, "slow_ch": args.slow_ch,
        "fusion_dim": args.fusion_dim, "kernel_size": args.kernel_size, "dropout": args.dropout,
        "horizons": list(horizons), "mp_idx": mp_idx, "l_idx": l_idx, "use_offset_aux": use_off,
        "target_names": ["tau_comp_x", "tau_comp_y", "alpha_psi", "beta_psi", "d_alpha_psi", "d_beta_psi"],
        "tau_mode": tau_mode, "args": {k: str(v) for k, v in vars(args).items()},
        "physics_sanity": sanity, "physical_params": pp, "window_config": win,
    }
    norm = {"x_mean": ds["x_mean"], "x_std": ds["x_std"], "y_mean": ds["y_mean"], "y_std": ds["y_std"],
            "offset_scale": offset_scale, "x_clip": win["x_clip"], "x_clip_mode": win["x_clip_mode"],
            "soft_clip_knee_ratio": win["soft_clip_knee_ratio"]}

    best_score, best_epoch, bad = float("inf"), 0, 0
    best_path, last_path = args.out_dir / "best_tcn_v4.pt", args.out_dir / "last_tcn_v4.pt"
    hub = lambda a, b: F.huber_loss(a, b, reduction="none", delta=args.huber_delta)  # noqa: E731

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        lr_now = opt.param_groups[0]["lr"]
        ep_idx = train_store.sample_epoch_indices(args.samples_per_epoch, args.cold_start_prob, alpha=args.sampling_alpha)
        ramp = min(1.0, epoch / max(1, args.physics_ramp_epochs))
        w_acc = args.physics_weight * ramp if dyn_fn else 0.0
        w_tph = args.w_tau_phys * ramp if dyn_fn else 0.0
        acc = {"state": 0.0, "tau": 0.0, "slope": 0.0, "off": 0.0, "acc": 0.0, "tphys": 0.0}
        nb = skipped = 0
        for s in range(0, len(ep_idx), args.batch_size):
            g = ep_idx[s : s + args.batch_size]
            xf, xs, y_tau, y_sw, y_off = train_store.fetch_batch(g)
            y_tau_n = (y_tau - tau_mean) / tau_std
            y_sw_n = (y_sw - sw_mean) / sw_std
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                st, tau, off = model(xf, xs)
                l_state = hub(st.float(), y_sw_n).mean()
                l_tau = (hub(tau.float(), y_tau_n) * act_t * hw).sum() / (tau.shape[0] * tau.shape[1] * n_act)
                if args.w_slope > 0 and len(horizons) > 1:
                    ps = (tau.float()[:, 1:] - tau.float()[:, :-1]) / h_diff
                    ts_ = (y_tau_n[:, 1:] - y_tau_n[:, :-1]) / h_diff
                    l_slope = (hub(ps, ts_) * act_t).sum() / (ps.shape[0] * ps.shape[1] * n_act)
                else:
                    l_slope = l_state.new_zeros(())
                l_off = hub(off.float(), y_off / offset_scale).mean() if off is not None else l_state.new_zeros(())
            sup = args.w_state * l_state + args.w_tau * l_tau + args.w_slope * l_slope + args.w_offset * l_off

            l_acc = l_tph = sup.new_zeros(())
            if w_acc > 0 or w_tph > 0:
                pst, pmask, in3 = train_store.fetch_physics_batch(g)
                if w_acc > 0:
                    l_acc, _ = v3.physics_swing_acceleration_loss(
                        swing_pred_norm=st.float(), physics_state=pst, in3_phys=in3, y_mean=y_mean, y_std=y_std,
                        physics_valid=pmask, quad_payload_dynamics=dyn_fn, physical_limits=pp,
                    )
                if w_tph > 0:
                    l_tph, _ = physics_tau_consistency_loss(
                        st.float(), pst, in3, y_tau[:, 0, :], y_mean, y_std, pmask, dyn_fn, nominal_in3, tau_mode, pp,
                    )
            loss = sup + w_acc * l_acc + w_tph * l_tph
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), v3.GRADIENT_CLIP_NORM)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                scaler.update()
                skipped += 1
                continue
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            for k, v in (("state", l_state), ("tau", l_tau), ("slope", l_slope), ("off", l_off), ("acc", l_acc), ("tphys", l_tph)):
                acc[k] += float(v.item())
            nb += 1
        sched.step()

        vs = evaluate(ema.ema, val_store, y_mean, y_std, hw_np, active_tau, dep_idx, v3.VAL_EVAL_STRIDE, "steady", v3.EVAL_BATCH_SIZE)
        vc = evaluate(ema.ema, val_store, y_mean, y_std, hw_np, active_tau, dep_idx, v3.VAL_EVAL_STRIDE, "cold", v3.EVAL_BATCH_SIZE)
        score = score_of(vs, a_sig, r_sig, t_sig, args.w_tau_score)
        if vc:
            score += 0.25 * score_of(vc, a_sig, r_sig, t_sig, args.w_tau_score)
        best = score < best_score
        if best:
            best_score, best_epoch, bad = score, epoch, 0
        else:
            bad += 1
        payload = {
            "epoch": epoch, "best_epoch": best_epoch, "best_val_score": best_score,
            "model_state_dict": model.state_dict(), "ema_state_dict": ema.state_dict(),
            "config": config, "norm": norm, "val_metrics": {"steady": vs, "cold": vc, "score": score},
        }
        v3.save_checkpoint_atomic(payload, last_path)
        if best:
            v3.save_checkpoint_atomic(payload, best_path)
        d = max(nb, 1)
        print(
            f"Epoch {epoch:03d}/{args.epochs} ({time.perf_counter() - t0:4.1f}s) lr={lr_now:.2e} | "
            f"state={acc['state']/d:.4f} tau={acc['tau']/d:.4f} slp={acc['slope']/d:.4f} off={acc['off']/d:.4f} "
            f"acc={acc['acc']/d:.4f} tphys={acc['tphys']/d:.4f} | "
            f"val ang={vs['angle_rmse_deg']:.2f}deg rate={vs['rmse_d_alpha']:.3f}/{vs['rmse_d_beta']:.3f}r/s "
            f"R2={vs['r2_alpha']:.2f}/{vs['r2_beta']:.2f} tau@{v3.DEPLOYMENT_HORIZON}={vs['tau_rmse_deploy_nm']:.4f}Nm "
            f"(-{vs['tau_reduction_vs_zero_deploy_pct']:.0f}%) | cold ang={vc.get('angle_rmse_deg', float('nan')):.2f}deg | "
            f"score={score:.4f}{' *' if best else ''}" + (f" | skipped={skipped}" if skipped else "")
        )
        if bad >= args.patience:
            print(f"[EARLY STOP] không cải thiện {args.patience} epoch (best epoch {best_epoch}).")
            break

    ck = torch.load(best_path, map_location=device, weights_only=False)
    ema.load_state_dict(ck["ema_state_dict"])
    summary = {
        "model_version": "v4", "best_epoch": best_epoch, "best_val_score": best_score, "physics_sanity": sanity,
        "test_steady": evaluate(ema.ema, test_store, y_mean, y_std, hw_np, active_tau, dep_idx, v3.TEST_EVAL_STRIDE, "steady", v3.EVAL_BATCH_SIZE),
        "test_cold": evaluate(ema.ema, test_store, y_mean, y_std, hw_np, active_tau, dep_idx, v3.TEST_EVAL_STRIDE, "cold", v3.EVAL_BATCH_SIZE),
    }
    txt = json.dumps(v3._sanitize_for_json(summary), indent=2, ensure_ascii=False, allow_nan=False)
    (args.out_dir / "eval_summary_v4.json").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()