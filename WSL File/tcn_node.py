#!/usr/bin/env python3
"""
tcn_node.py  -  Dual-Rate Causal TCN (v4) inference node for the Simulink <-> PX4 loop.

Runs in WSL2 Ubuntu-22.04 (ROS 2 Humble) next to px4_matlab_bridge.py. Needs only numpy + onnxruntime + rclpy.

    /simulink/tcn_in   (Float64MultiArray, 125 Hz, from Simulink "PUBLISH TCN")
        data[0:18] = [t, roll, pitch, yaw, p, q, r, ax, ay, az, sp_roll, sp_pitch,
                      tau_x, tau_y, tau_z, u1N, mp_hat, L]
        t: Simulink time [s]; roll/pitch/yaw [rad] NED ZYX; p,q,r = the signal logged as rate_p/q/r in the dataset
        (Euler rates from the bridge); ax..az NED [m/s^2]; tau_* = SMC tau_raw BEFORE any TCN compensation [N.m];
        u1N [N]; mp_hat [kg]; L declared rod length [m] (param(6)).
    /simulink/armed    (Bool, from the bridge)

    /simulink/tcn_out  (Float64MultiArray, 125 Hz, one message per accepted input tick)
        data[0:10] = [t_in, tau_comp_x, tau_comp_y, alpha, beta, d_alpha, d_beta, a_damp_N, a_damp_E, valid]
        tau_comp_*   body roll/pitch compensation torque [N.m], deployment horizon, after the safety envelope.
                     ADD to tau_raw(1:2) BEFORE the division by tau_xy_norm in the SMC attitude block.
        alpha..d_beta  payload swing states in the YAW-FREE frame [rad, rad/s] (dataset convention, NOT inertial).
        a_damp_N/E   swing-damping horizontal acceleration reference in NED [m/s^2] (yaw-free output rotated by +psi),
                     after the safety envelope. Feed-forward only; closed-loop efficacy is NOT validated.
        valid        1.0 when the stream is running, armed and past the hold time; otherwise every field above is 0.

Time handling: the node uses the message time t (never the wall clock). A gap (dt > 1.5 / fs), a time reset (dt < 0)
or non-finite data resets the streaming state and re-applies the hold time. Duplicate t is dropped silently.

The model core (TcnStreamCore) does not import rclpy, so tcn_replay_csv.py reuses it unchanged.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

N_IN = 18
N_OUT = 10
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy"


# ======================================================================================================
# Model core (numpy + onnxruntime only)
# ======================================================================================================
class TcnStreamCore:
    """Raw message -> 19 features -> soft-tanh normalisation -> O(1) streaming ONNX -> decoded outputs."""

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
        self.x_mean = np.asarray(c["x_mean"], dtype=np.float64)
        self.x_std = np.asarray(c["x_std"], dtype=np.float64)
        self.x_clip, self.x_mode = float(c["x_clip"]), str(c["x_clip_mode"])
        self.knee_ratio = float(c["soft_clip_knee_ratio"])
        y_mean, y_std = np.asarray(c["y_mean"]), np.asarray(c["y_std"])
        a_mean, a_std = np.asarray(c["a_damp_mean"]), np.asarray(c["a_damp_std"])
        self.comp_mean = np.concatenate([y_mean[:2], a_mean])  # [tau_x, tau_y, a_x, a_y]
        self.comp_std = np.concatenate([y_std[:2], a_std])
        self.sw_mean, self.sw_std = y_mean[2:6], y_std[2:6]
        self.h_idx = int(c["deploy_horizon_index"])

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3  # silence the "GPU device discovery" warning
        self.sess = ort.InferenceSession(str(deploy_dir / "dual_rate_tcn_v4_streaming.onnx"), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self._init = np.load(deploy_dir / "dual_rate_tcn_v4_streaming_init.npz")
        out_names = [o.name for o in self.sess.get_outputs()]
        self._i_comp = out_names.index("comp_pred_norm")
        self._i_pay = out_names.index("payload_pred_norm")
        self._i_phase = out_names.index("slow_phase_next")
        self._state_out = [(i, n[:-5]) for i, n in enumerate(out_names) if n.endswith("_next") and n != "slow_phase_next"]
        self.reset()

    def reset(self) -> None:
        self.phase = np.asarray(int(self._init["slow_phase"]), dtype=np.int64)
        self.state: Dict[str, np.ndarray] = {k: self._init[k].astype(np.float32) for k in self._init.files if k != "slow_phase"}

    # ---- features (scalar re-implementation of preprocess_dataset_v2.process_single_segment, section 2) ----
    def raw_features(self, m: np.ndarray) -> np.ndarray:
        _, roll, pitch, yaw, p, q, r, ax, ay, az, sp_r, sp_p, tau_x, tau_y, _tz, u1, mp_hat, L = (float(v) for v in m[:N_IN])
        cph, sph = math.cos(roll), math.sin(roll)
        cth, sth = math.cos(pitch), math.sin(pitch)
        cps, sps = math.cos(yaw), math.sin(yaw)
        # third column of R_B^I (direction of +z_B in NED)
        r02 = cps * sth * cph + sps * sph
        r12 = sps * sth * cph - cps * sph
        r22 = cth * cph
        tx = self.mq * ax + u1 * r02
        ty = self.mq * ay + u1 * r12
        tz = self.mq * (az - self.g) + u1 * r22
        # NED -> yaw-free (rotation by -psi about z)
        acc_x, acc_y = cps * ax + sps * ay, -sps * ax + cps * ay
        t_x, t_y = cps * tx + sps * ty, -sps * tx + cps * ty
        tn_x, tn_y, tn_z = t_x / self.mg, t_y / self.mg, tz / self.mg
        tz_safe = max(tn_z, self.tz_min)
        e_x = min(max(tn_x / tz_safe, -self.e_clip), self.e_clip)
        e_y = min(max(tn_y / tz_safe, -self.e_clip), self.e_clip)
        return np.array([acc_x / self.g, acc_y / self.g, tn_x, tn_y, tn_z, e_x, e_y, roll, pitch, p, q, r,
                         sp_r, sp_p, u1 / self.mg, tau_x / self.tau_ref, tau_y / self.tau_ref,
                         mp_hat / self.mq, L / self.L_ref], dtype=np.float64)

    def normalize(self, x_raw: np.ndarray) -> np.ndarray:
        """Z-score + clip, same as preprocess_dataset_v2.normalize_and_clip_x (single row)."""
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

    def step(self, m: np.ndarray) -> Dict[str, np.ndarray]:
        """One 125 Hz tick. Returns RAW (pre-safety) decoded outputs; a_damp is given both yaw-free and NED."""
        x_raw = self.raw_features(m)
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
        return {"x_raw": x_raw, "x_norm": x_n[0], "comp_all": comp, "tau": sel[:2].copy(), "a_psi": a_psi.copy(),
                "a_ned": a_ned, "swing": sw}


class SafetyEnvelope:
    """Same envelope as DeploymentSafetyWrapperV4 (train_tcn_v4.py): fade-in, clip, slew, swing-limit fallback.
    a_damp is limited in NED (the frame its consumer uses); train_tcn_v4.py limits it in the yaw-free frame."""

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

    class TcnNode(Node):
        def __init__(self):
            super().__init__("tcn_node")
            self.core = TcnStreamCore(Path(args.deploy_dir), args.threads)
            self.env = SafetyEnvelope(self.core.cfg["safety"])
            self.dt_nom = self.core.dt_nom
            self.armed = bool(args.ignore_armed)
            self.last_t: Optional[float] = None
            self.run_ticks = 0
            self.hold_ticks = int(round(args.hold_s * self.core.fs))
            self.stats = dict(n=0, dup=0, gaps=0, resets=0, bad=0, short=0, infer_ms=0.0, infer_max=0.0, win_start=time.monotonic())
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
            if not args.ignore_armed:
                self.create_subscription(Bool, args.armed_topic, self.on_armed, armed_qos)
            self.create_timer(5.0, self.on_report)
            self.get_logger().info(
                f"tcn_node up | epoch={self.core.cfg['checkpoint_epoch']} | horizon={self.core.cfg['deploy_horizon_steps']} steps | "
                f"in={args.in_topic} out={args.out_topic} | hold={args.hold_s}s | safety={'OFF' if args.no_safety else 'ON'} | "
                f"armed gate={'OFF' if args.ignore_armed else args.armed_topic}")

        # ---- helpers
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

        # ---- callbacks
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

            t0 = time.perf_counter()
            out = self.core.step(m)
            ms = (time.perf_counter() - t0) * 1e3
            self.stats["n"] += 1
            self.stats["infer_ms"] += ms
            self.stats["infer_max"] = max(self.stats["infer_max"], ms)
            self.run_ticks += 1

            if self.run_ticks <= self.hold_ticks:
                self._publish_zero(t)
                return
            if args.no_safety:
                tau, a_ned = out["tau"], out["a_ned"]
            else:
                tau, a_ned = self.env.apply(out["tau"], out["a_ned"], out["swing"], dt)
            self.last_pub = np.concatenate([tau, out["swing"], a_ned])
            self._publish(t, tau, out["swing"], a_ned, 1.0)

        def on_report(self) -> None:
            s = self.stats
            now = time.monotonic()
            el = max(now - s["win_start"], 1e-9)
            n = max(s["n"], 1)
            lp = "-" if self.last_pub is None else np.array2string(self.last_pub, precision=4, suppress_small=True)
            self.get_logger().info(
                f"ticks={s['n']} ({s['n'] / el:.0f}/s wall) infer mean={s['infer_ms'] / n:.2f} max={s['infer_max']:.2f} ms | "
                f"dup={s['dup']} gaps={s['gaps']} resets={s['resets']} bad={s['bad']} short={s['short']} | "
                f"armed={self.armed} | last [tau, swing, a_ned]={lp}")
            s.update(n=0, dup=0, gaps=0, bad=0, short=0, infer_ms=0.0, infer_max=0.0, win_start=now)

    rclpy.init()
    node = TcnNode()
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
    ap.add_argument("--hold_s", type=float, default=1.0,
                    help="after arming / any stream reset, publish zeros (valid=0) for this long")
    ap.add_argument("--ignore_armed", action="store_true", help="bench test: run without the /simulink/armed gate")
    ap.add_argument("--qos_out", choices=("reliable", "best_effort"), default="reliable",
                    help="reliable is compatible with both Reliable and Best-effort Simulink Subscribe blocks")
    ap.add_argument("--no_safety", action="store_true", help="publish raw tau/a_damp (shadow evaluation only)")
    ap.add_argument("--threads", type=int, default=1)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_node(parse_args())
