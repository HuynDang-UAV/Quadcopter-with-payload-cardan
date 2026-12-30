#!/usr/bin/env python3
"""
tcn_node_v3.py  -  Dual-Rate Causal TCN (v3) inference node for the Simulink <-> PX4 loop.

Differences to tcn_node.py (which stays untouched and is still the V1/V2 node):
  1. Drag-aware inputs (H1). The rod-tension estimate T_psi = mq (a - g) + u1 R e3 contains the rotor-drag force -c_d v.
     The node subscribes /simulink/vel (NED velocity, already published by px4_matlab_bridge.py; NO Simulink change),
     rotates it to the yaw-free frame and uses  T_psi_corr = T_psi + c_d(u1) v_psi,
         c_d(u1) = n_rotors * rotor_drag_coeff * sqrt(u1 / (n_rotors * b_coef)),
     exactly as preprocess_dataset_v3.py does. The two channels v_psi_x, v_psi_y are appended to the feature vector.
     The feature layout is read from tcn_deploy_config.json["feature_names"] (19 channels = v2 layout, 21 = v3 layout).
  2. Uncertainty / OOD gate (H4). If the ONNX has the "unc_logvar_norm" output, sigma_tau is decoded; independently the
     OOD score s = max_i |x_norm_i| / q_i over the unmasked channels (q_i = per-channel P99.9 of |x_norm_i| on the training
     rows) is compared with the soft / hard thresholds of the validation split. The gate gain
         g = clip((s_hi - sigma_tau) / (s_hi - s_lo), 0, 1) * clip((z_hard - z) / (z_hard - z_soft), 0, 1)
     scales tau_comp and a_damp (g = 1 on the training distribution, 0 when the input is out of distribution).
     The same formula is evaluated offline in train_tcn_v3.gate_gain. `--no_gate` bypasses it.
  3. The input mask (H3) is baked into the ONNX graph; the node only needs it to exclude masked channels from the OOD z-score.

Topics, message layouts, hold time, safety envelope and time handling are unchanged:
    /simulink/tcn_in   (Float64MultiArray, 18 floats)   /simulink/tcn_out (Float64MultiArray, 10 floats)
    /simulink/armed    (Bool)                           /simulink/vel     (Float64MultiArray, [vx, vy, vz] NED, new input)
If /simulink/vel is older than --vel_stale_s the node publishes zeros (valid = 0): the corrected T_psi would be wrong.

The model core (TcnStreamCoreV3) does not import rclpy, so claude_tool/tcn_replay_csv_v3.py reuses it unchanged.
Needs numpy + onnxruntime (+ rclpy for the node). Default deploy folder: <this file>/tcn_deploy_v3.
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

N_IN = 18
N_OUT = 10
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v3"
DEFAULT_VEL_TOPIC = "/simulink/vel"
DEFAULT_VEL_STALE_S = 0.25          # wall-clock age after which the velocity sample is considered lost
DEFAULT_REPORT_PERIOD_S = 5.0
ONNX_STEM = "dual_rate_tcn_v3_streaming"


# ======================================================================================================
# Model core (numpy + onnxruntime only)
# ======================================================================================================
class TcnStreamCoreV3:
    """Raw message + NED velocity -> named features -> soft-tanh normalisation -> O(1) streaming ONNX -> decoded outputs."""

    def __init__(self, deploy_dir: Path = DEFAULT_DEPLOY_DIR, intra_threads: int = 1):
        deploy_dir = Path(deploy_dir)
        self.cfg = json.loads((deploy_dir / "tcn_deploy_config.json").read_text(encoding="utf-8"))
        c = self.cfg
        self.fs = float(c["fs_hz"])
        self.dt_nom = 1.0 / self.fs
        ph = c["physical"]
        self.mq, self.g = float(ph["mq"]), float(ph["g"])
        self.mg = self.mq * self.g
        self.tau_ref, self.L_ref = float(ph["tau_ref_xy"]), float(ph["L_ref"])
        self.e_clip, self.tz_min = float(c["e_tilde_clip"]), float(c["t_z_min_norm"])
        self.names = list(c["feature_names"])
        self.x_mean = np.asarray(c["x_mean"], dtype=np.float64)
        self.x_std = np.asarray(c["x_std"], dtype=np.float64)
        if not (len(self.names) == len(self.x_mean) == len(self.x_std)):
            raise ValueError("feature_names / x_mean / x_std length mismatch in tcn_deploy_config.json")
        self.x_clip, self.x_mode = float(c["x_clip"]), str(c["x_clip_mode"])
        self.knee_ratio = float(c["soft_clip_knee_ratio"])
        y_mean, y_std = np.asarray(c["y_mean"]), np.asarray(c["y_std"])
        a_mean, a_std = np.asarray(c["a_damp_mean"]), np.asarray(c["a_damp_std"])
        self.comp_mean = np.concatenate([y_mean[:2], a_mean])  # [tau_x, tau_y, a_x, a_y]
        self.comp_std = np.concatenate([y_std[:2], a_std])
        self.sw_mean, self.sw_std = y_mean[2:6], y_std[2:6]
        self.h_idx = int(c["deploy_horizon_index"])

        d = c["drag"]
        self.drag_on = str(d["mode"]) != "off"
        self.n_rot, self.b_coef, self.rdc = float(d["n_rotors"]), float(d["b_coef"]), float(d["rotor_drag_coeff"])
        self.needs_velocity = self.drag_on or any(n.startswith("v_psi_") for n in self.names)

        self.unmasked = np.asarray(c["unmasked_indices"], dtype=np.int64)
        self.gate = c["gate"]  # {"sigma_available", "sigma_lo", "sigma_hi", "ood_soft", "ood_hard", "ood_channel_scale"}
        self.ood_q = np.asarray(self.gate["ood_channel_scale"], dtype=np.float64)[self.unmasked]

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(deploy_dir / f"{ONNX_STEM}.onnx"), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self._init = np.load(deploy_dir / f"{ONNX_STEM}_init.npz")
        out_names = [o.name for o in self.sess.get_outputs()]
        self._i_comp = out_names.index("comp_pred_norm")
        self._i_pay = out_names.index("payload_pred_norm")
        self._i_unc = out_names.index("unc_logvar_norm") if "unc_logvar_norm" in out_names else None
        self._i_phase = out_names.index("slow_phase_next")
        self._state_out = [(i, n[:-5]) for i, n in enumerate(out_names) if n.endswith("_next") and n != "slow_phase_next"]
        if bool(self.gate["sigma_available"]) != (self._i_unc is not None):
            raise ValueError("deploy config and ONNX disagree about the uncertainty output")
        self.reset()

    def reset(self) -> None:
        self.phase = np.asarray(int(self._init["slow_phase"]), dtype=np.int64)
        self.state: Dict[str, np.ndarray] = {k: self._init[k].astype(np.float32) for k in self._init.files if k != "slow_phase"}

    # ---- features (scalar re-implementation of preprocess_dataset_v3.process_single_segment) ----
    def drag_coefficient(self, u1: float) -> float:
        if not self.drag_on:
            return 0.0
        omega = math.sqrt(max(u1, 0.0) / (self.n_rot * self.b_coef))
        return self.n_rot * self.rdc * omega

    def raw_features(self, m: np.ndarray, vel_ned: np.ndarray) -> np.ndarray:
        _, roll, pitch, yaw, p, q, r, ax, ay, az, sp_r, sp_p, tau_x, tau_y, _tz, u1, mp_hat, L = (float(v) for v in m[:N_IN])
        cph, sph = math.cos(roll), math.sin(roll)
        cth, sth = math.cos(pitch), math.sin(pitch)
        cps, sps = math.cos(yaw), math.sin(yaw)
        r02 = cps * sth * cph + sps * sph
        r12 = sps * sth * cph - cps * sph
        r22 = cth * cph
        tx = self.mq * ax + u1 * r02
        ty = self.mq * ay + u1 * r12
        tz = self.mq * (az - self.g) + u1 * r22
        acc_x, acc_y = cps * ax + sps * ay, -sps * ax + cps * ay
        t_x, t_y = cps * tx + sps * ty, -sps * tx + cps * ty
        vx, vy = float(vel_ned[0]), float(vel_ned[1])
        v_x, v_y = cps * vx + sps * vy, -sps * vx + cps * vy          # NED -> yaw-free
        c_d = self.drag_coefficient(u1)
        t_x += c_d * v_x                                              # rotor-drag correction (H1)
        t_y += c_d * v_y
        tn_x, tn_y, tn_z = t_x / self.mg, t_y / self.mg, tz / self.mg
        tz_safe = max(tn_z, self.tz_min)
        e_x = min(max(tn_x / tz_safe, -self.e_clip), self.e_clip)
        e_y = min(max(tn_y / tz_safe, -self.e_clip), self.e_clip)
        feat = {
            "acc_psi_x_norm": acc_x / self.g, "acc_psi_y_norm": acc_y / self.g,
            "T_psi_x_norm": tn_x, "T_psi_y_norm": tn_y, "T_psi_z_norm": tn_z,
            "e_tilde_psi_x": e_x, "e_tilde_psi_y": e_y, "att_roll": roll, "att_pitch": pitch,
            "rate_p": p, "rate_q": q, "rate_r": r, "sp_roll": sp_r, "sp_pitch": sp_p, "u1_norm": u1 / self.mg,
            "tau_x_norm": tau_x / self.tau_ref, "tau_y_norm": tau_y / self.tau_ref,
            "mp_hat_ratio": mp_hat / self.mq, "L_declared_ratio": L / self.L_ref,
            "v_psi_x": v_x, "v_psi_y": v_y,
        }
        return np.array([feat[n] for n in self.names], dtype=np.float64)

    def normalize(self, x_raw: np.ndarray) -> np.ndarray:
        x = (x_raw - self.x_mean) / self.x_std
        if self.x_clip > 0.0:
            if self.x_mode == "soft_tanh":
                knee = self.x_clip * self.knee_ratio
                margin = self.x_clip - knee
                excess = np.abs(x) - knee
                alt = excess > 0.0
                x[alt] = np.sign(x[alt]) * (knee + margin * np.tanh(excess[alt] / margin))
            elif self.x_mode == "tanh":
                x = self.x_clip * np.tanh(x / self.x_clip)
            else:
                x = np.clip(x, -self.x_clip, self.x_clip)
        return x

    def gate_gain(self, sigma_tau: float, z: float) -> float:
        gt = self.gate
        gain = 1.0
        if gt["sigma_available"]:
            gain *= min(max((gt["sigma_hi"] - sigma_tau) / max(gt["sigma_hi"] - gt["sigma_lo"], 1e-12), 0.0), 1.0)
        gain *= min(max((gt["ood_hard"] - z) / max(gt["ood_hard"] - gt["ood_soft"], 1e-12), 0.0), 1.0)
        return gain

    def step(self, m: np.ndarray, vel_ned: np.ndarray) -> Dict[str, np.ndarray]:
        """One 125 Hz tick. Returns RAW (pre-safety, pre-gate) decoded outputs plus sigma / z / gate gain."""
        x_raw = self.raw_features(m, vel_ned)
        x_n = self.normalize(x_raw).astype(np.float32)[None, :]
        feeds = {"x_t": x_n, "slow_phase": self.phase, **self.state}
        outs = self.sess.run(None, feeds)
        self.phase = np.asarray(outs[self._i_phase], dtype=np.int64)
        for i, name in self._state_out:
            self.state[name] = outs[i]
        comp = outs[self._i_comp][0].astype(np.float64) * self.comp_std + self.comp_mean  # (n_h, 4)
        sw = outs[self._i_pay][0].astype(np.float64) * self.sw_std + self.sw_mean         # (4,)
        sel = comp[self.h_idx]
        yaw = float(m[3])
        c, s = math.cos(yaw), math.sin(yaw)
        a_psi = sel[2:4]
        a_ned = np.array([c * a_psi[0] - s * a_psi[1], s * a_psi[0] + c * a_psi[1]])
        sigma = np.full(4, np.nan)
        sigma_tau = 0.0
        if self._i_unc is not None:
            lv = outs[self._i_unc][0].astype(np.float64)
            sigma = np.exp(0.5 * lv) * np.concatenate([self.sw_std[:2], self.comp_std[:2]])
            sigma_tau = math.sqrt(0.5 * (sigma[2] ** 2 + sigma[3] ** 2))
        z = float(np.max(np.abs(x_n[0][self.unmasked]) / self.ood_q))  # OOD score: per-channel ratio to the train P99.9 range
        return {"x_raw": x_raw, "x_norm": x_n[0], "comp_all": comp, "tau": sel[:2].copy(), "a_psi": a_psi.copy(),
                "a_ned": a_ned, "swing": sw, "sigma": sigma, "sigma_tau": sigma_tau, "z": z,
                "gate": self.gate_gain(sigma_tau, z)}


class SafetyEnvelope:
    """Same envelope as tcn_node.SafetyEnvelope / DeploymentSafetyWrapperV4: fade-in, clip, slew, swing-limit fallback."""

    def __init__(self, safety: dict):
        self.fade_s = float(safety["fade_in_seconds"])
        self.tau_max, self.tau_slew = float(safety["tau_max_nm"]), float(safety["tau_slew_nm_per_s"])
        self.a_max, self.a_slew = float(safety["a_damp_max_ms2"]), float(safety["a_damp_slew_ms3"])
        self.max_swing = float(safety["max_swing_rad"])
        self.reset()

    def reset(self) -> None:
        self.elapsed = 0.0
        self.tau = np.zeros(2)
        self.a = np.zeros(2)

    def apply(self, tau: np.ndarray, a_ned: np.ndarray, swing: np.ndarray, dt: float):
        self.elapsed += dt
        unsafe = (not np.isfinite(tau).all() or not np.isfinite(a_ned).all() or not np.isfinite(swing).all()
                  or float(np.max(np.abs(swing[:2]))) > self.max_swing)
        fade = min(1.0, self.elapsed / max(self.fade_s, dt))
        t_tau = np.zeros(2) if unsafe else np.clip(tau * fade, -self.tau_max, self.tau_max)
        t_a = np.zeros(2) if unsafe else np.clip(a_ned * fade, -self.a_max, self.a_max)
        self.tau = self.tau + np.clip(t_tau - self.tau, -self.tau_slew * dt, self.tau_slew * dt)
        self.a = self.a + np.clip(t_a - self.a, -self.a_slew * dt, self.a_slew * dt)
        return self.tau.copy(), self.a.copy()


# ======================================================================================================
# ROS 2 node
# ======================================================================================================
def run_node(args: argparse.Namespace) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float64MultiArray

    class TcnNodeV3(Node):
        def __init__(self):
            super().__init__("tcn_node")  # same node name as tcn_node.py so tcn_run_callback / fly_interleaved patterns still match
            self.core = TcnStreamCoreV3(Path(args.deploy_dir), args.threads)
            self.env = SafetyEnvelope(self.core.cfg["safety"])
            self.dt_nom = self.core.dt_nom
            self.armed = bool(args.ignore_armed)
            self.last_t: Optional[float] = None
            self.run_ticks = 0
            self.hold_ticks = int(round(args.hold_s * self.core.fs))
            self.vel = np.zeros(3)
            self.vel_wall = -1e9
            self.stats = dict(n=0, dup=0, gaps=0, resets=0, bad=0, short=0, stale=0, infer_ms=0.0, infer_max=0.0,
                              gate_sum=0.0, gate_min=1.0, win_start=time.monotonic())
            self.last_pub: Optional[np.ndarray] = None

            in_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                                history=HistoryPolicy.KEEP_LAST, depth=1)
            out_rel = ReliabilityPolicy.RELIABLE if args.qos_out == "reliable" else ReliabilityPolicy.BEST_EFFORT
            out_qos = QoSProfile(reliability=out_rel, durability=DurabilityPolicy.VOLATILE,
                                 history=HistoryPolicy.KEEP_LAST, depth=1)
            armed_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                                   history=HistoryPolicy.KEEP_LAST, depth=1)
            self.pub = self.create_publisher(Float64MultiArray, args.out_topic, out_qos)
            self.create_subscription(Float64MultiArray, args.in_topic, self.on_input, in_qos)
            self.create_subscription(Float64MultiArray, args.vel_topic, self.on_vel, in_qos)
            if not args.ignore_armed:
                self.create_subscription(Bool, args.armed_topic, self.on_armed, armed_qos)
            self.create_timer(args.report_s, self.on_report)
            self.get_logger().info(
                f"tcn_node_v3 up | epoch={self.core.cfg['checkpoint_epoch']} | features={len(self.core.names)} "
                f"(drag={'on' if self.core.drag_on else 'off'}) | masked={self.core.cfg['mask_features'] or 'none'} | "
                f"sigma={'on' if self.core.gate['sigma_available'] else 'off'} | gate={'OFF' if args.no_gate else 'ON'} | "
                f"hold={args.hold_s}s | safety={'OFF' if args.no_safety else 'ON'} | vel={args.vel_topic} stale>{args.vel_stale_s}s")

        def _reset_stream(self, why: str) -> None:
            self.core.reset()
            self.env.reset()
            self.run_ticks = 0
            self.stats["resets"] += 1
            self.get_logger().warn(f"stream reset: {why}")

        def _publish(self, t_in: float, tau, swing, a_ned, valid: float) -> None:
            msg = Float64MultiArray()
            msg.data = [float(t_in), float(tau[0]), float(tau[1]), float(swing[0]), float(swing[1]), float(swing[2]),
                        float(swing[3]), float(a_ned[0]), float(a_ned[1]), float(valid)]
            self.pub.publish(msg)

        def _publish_zero(self, t_in: float) -> None:
            self._publish(t_in, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0), 0.0)

        def on_vel(self, msg) -> None:
            if len(msg.data) >= 3 and all(math.isfinite(v) for v in msg.data[:3]):
                self.vel = np.asarray(msg.data[:3], dtype=np.float64)
                self.vel_wall = time.monotonic()

        def on_armed(self, msg) -> None:
            now = bool(msg.data)
            if now != self.armed:
                self.get_logger().info(f"armed: {self.armed} -> {now}")
                if now:
                    self._reset_stream("arm edge")
                    self.last_t = None
                self.armed = now

        def on_input(self, msg) -> None:
            d = msg.data
            if len(d) < N_IN:
                self.stats["short"] += 1
                return
            m = np.asarray(d[:N_IN], dtype=np.float64)
            t = float(m[0])
            if not np.isfinite(m).all():
                self.stats["bad"] += 1
                self._reset_stream("non-finite input")
                self.last_t = None
                self._publish_zero(t if math.isfinite(t) else 0.0)
                return
            dt = self.dt_nom
            if self.last_t is not None:
                dt = t - self.last_t
                if abs(dt) < 1e-6:
                    self.stats["dup"] += 1
                    return
                if dt < 0.0:
                    self._reset_stream(f"time went backwards ({self.last_t:.3f} -> {t:.3f})")
                elif dt > 1.5 * self.dt_nom:
                    self.stats["gaps"] += 1
                    self._reset_stream(f"gap dt={dt * 1e3:.1f} ms")
                    dt = self.dt_nom
            self.last_t = t
            if not self.armed:
                self._publish_zero(t)
                return
            if self.core.needs_velocity and (time.monotonic() - self.vel_wall) > args.vel_stale_s:
                # corrected T_psi / velocity channels would be wrong: keep the stream state, publish zeros
                self.stats["stale"] += 1
                self._publish_zero(t)
                return

            t0 = time.perf_counter()
            out = self.core.step(m, self.vel)
            ms = (time.perf_counter() - t0) * 1e3
            self.stats["n"] += 1
            self.stats["infer_ms"] += ms
            self.stats["infer_max"] = max(self.stats["infer_max"], ms)
            self.run_ticks += 1

            if self.run_ticks <= self.hold_ticks:
                self._publish_zero(t)
                return
            gain = 1.0 if args.no_gate else out["gate"]
            self.stats["gate_sum"] += gain
            self.stats["gate_min"] = min(self.stats["gate_min"], gain)
            tau_g, a_g = out["tau"] * gain, out["a_ned"] * gain
            if args.no_safety:
                tau, a_ned = tau_g, a_g
            else:
                tau, a_ned = self.env.apply(tau_g, a_g, out["swing"], dt)
            self.last_pub = np.concatenate([tau, out["swing"], a_ned, [gain, out["z"], out["sigma_tau"]]])
            self._publish(t, tau, out["swing"], a_ned, 1.0)

        def on_report(self) -> None:
            s = self.stats
            now = time.monotonic()
            el = max(now - s["win_start"], 1e-9)
            n = max(s["n"], 1)
            lp = "-" if self.last_pub is None else np.array2string(self.last_pub, precision=4, suppress_small=True)
            self.get_logger().info(
                f"ticks={s['n']} ({s['n'] / el:.0f}/s wall) infer mean={s['infer_ms'] / n:.2f} max={s['infer_max']:.2f} ms | "
                f"gate mean={s['gate_sum'] / n:.3f} min={s['gate_min']:.3f} | "
                f"dup={s['dup']} gaps={s['gaps']} resets={s['resets']} bad={s['bad']} short={s['short']} stale_vel={s['stale']} | "
                f"armed={self.armed} | last [tau, swing, a_ned, gate, z, sigma_tau]={lp}")
            s.update(n=0, dup=0, gaps=0, bad=0, short=0, stale=0, infer_ms=0.0, infer_max=0.0, gate_sum=0.0, gate_min=1.0, win_start=now)

    rclpy.init()
    node = TcnNodeV3()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deploy_dir", type=Path, default=DEFAULT_DEPLOY_DIR)
    ap.add_argument("--in_topic", default="/simulink/tcn_in")
    ap.add_argument("--out_topic", default="/simulink/tcn_out")
    ap.add_argument("--armed_topic", default="/simulink/armed")
    ap.add_argument("--vel_topic", default=DEFAULT_VEL_TOPIC)
    ap.add_argument("--vel_stale_s", type=float, default=DEFAULT_VEL_STALE_S)
    ap.add_argument("--report_s", type=float, default=DEFAULT_REPORT_PERIOD_S)
    ap.add_argument("--hold_s", type=float, default=1.0,
                    help="after arming / any stream reset, publish zeros (valid=0) for this long")
    ap.add_argument("--ignore_armed", action="store_true", help="bench test: run without the /simulink/armed gate")
    ap.add_argument("--qos_out", choices=("reliable", "best_effort"), default="reliable")
    ap.add_argument("--no_safety", action="store_true", help="publish raw tau/a_damp (shadow evaluation only)")
    ap.add_argument("--no_gate", action="store_true", help="bypass the sigma / OOD gate (ablation)")
    ap.add_argument("--threads", type=int, default=1)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_node(parse_args())
