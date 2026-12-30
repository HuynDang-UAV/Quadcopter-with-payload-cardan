#!/usr/bin/env python3
"""
tcn_node_v5ssched.py  -  V5 "static" node (model code 17): the V5 bundle with the deployed torque restricted to the STATIC hook moment
r_hat x T_z, a low-pass after the take-off, and (optional, model code 18 = tcn_node_v5srsched.py) the total-torque input reconstruction.

Evidence behind each change (campaigns E17 / E18, 2026-12-20; replays in claude_tool/compare_out/e18_static_head_replay.csv):
  1. STATIC HEAD.  The model output is tau = r_hat x T_psi + residual, tau_x = -ly Tz + lz Ty, tau_y = lx Tz - lz Tx (lz = 0.05 m, hook below the CoG).
     The lz term follows the HORIZONTAL rope tension, i.e. the payload swing, at the payload mode.  In concentric hover (E18 log 1643) the node output
     oscillated at +-0.06..0.08 N.m with the true swing held at 8-9 deg, while the TCN-off flights damped the swing to 1 deg; replay: the whole
     0.2-1 Hz content of the output in the concentric flights (0.010-0.012 N.m) equals the lz term (0.011-0.013 N.m) and the static head
     r_hat x Tz has 0.001-0.002 N.m.  The deployed torque is therefore (-ly_hat Tz, +lx_hat Tz) from the exported offset head (offset_pred_norm),
     without the lz term and without the learned dynamic residual.  The model itself (bundle tcn_deploy_v5) is NOT changed: no retraining.
  2. LOW-PASS AFTER THE BOOST (H-LP, code 16).  E18 at +0.14 m / L 2 m: 0.2-1 Hz swing 3.90 deg (code 14) -> 1.46 deg (code 16), the TCN-off level.
  3. TOTAL-TORQUE INPUT (only when RECONSTRUCT_TAU = True, code 18).  The model reads the torque channel tau_x/tau_y = SMC torque BEFORE the compensation
     (tau_raw = T - comp in flight) but was trained on data without compensation (tau = T); closed loop the output settles at about 0.6 of what it
     reads in training (E17).  The node knows what it published, so it rebuilds tau_total = tau_raw + sign * SIM_GAIN * y_published and feeds that.
     Replay with the logged tau_total: share of the late total torque x 0.73-0.95, y 1.10-1.48 (rope and offset dependent) vs 0.59-0.66 / 0.78-0.88
     with tau_raw.  Offline single-axis loop model (scratchpad e18_loop.py, final SMC gains, model ratio 0.82 / 1.24, loop gain up to 1.24, node delay
     40-150 ms, noise): stable in every case, because the attitude loop forces tau_total back to the hook moment within a fraction of a second.
     Because the y ratio reaches 1.48, the delivered gain of code 18 is DELIVERED_GAIN_R (0.65 -> y share <= ~1.0) in every phase.
  4. PLAUSIBILITY ENVELOPE (only when ENVELOPE = True, model code 19 = tcn_node_v5srgsched.py).  E19 (2026-12-20): in 6 of 10 concentric flights of
     codes 17 / 18 the offset estimate jumped to about 7 cm for 1-3 s when the vehicle reached the hover altitude (output up to 0.9 N.m, attitude error
     3-4 deg in the 10 s after the payload is free, vs 0.15 deg with the TCN off) while the measured total torque stayed near 0; replay through this core
     reproduces it (gate A1).  The output on each axis is therefore kept inside [min(0, K f) - DELTA, max(0, K f) + DELTA], f = low-pass (ENV_TAU_S) of
     the total torque the vehicle applies (tau_raw + sign * SIM_GAIN * y_published, in the output convention): the compensation may lead the measured
     need by at most K and DELTA.  Offline on the E19 logs (K 1.6, DELTA 0.08 N.m, 1 s): concentric peak output 0.37-0.49 -> 0.18-0.21 N.m, +0.14 m
     take-off (0.5-3 s) and late output unchanged (no late sample clipped).

Simulink: unchanged, tcn_gain_max = SIM_GAIN = 0.9, ramp 1 s, tcn_sign_xy = SIGN_XY (InitParam_v2.m codes 17 / 18).  Needs tcn_node_v5sched.py,
tcn_node_v4sched.py, tcn_node_v4.py, tcn_node_v3.py and tcn_deploy_v5/ in the same folder (WSL ~/Tcn_px4_ws/).
"""
import math
from typing import Optional

import numpy as np

import tcn_node_v4 as v4
import tcn_node_v4sched as sched
import tcn_node_v5sched as v5

# ============================== PARAMETERS ==============================
LP_TAU_S = 2.0                 # [s, node time] low-pass time constant after the boost phase (code 16 value)
BOOST_LP_TAU_S = 0.0           # [s, node time] low-pass time constant DURING the boost phase; 0 = none (codes 17-19), > 0 for code 20 (climb vibration)
BOOST_BW_HZ = 0.0              # [Hz, node time] 2nd-order Butterworth low-pass DURING the boost phase; 0 = none (codes 17-20), > 0 for code 21 (replaces BOOST_LP_TAU_S)
STATIC_HEAD = True             # True: deploy -ly_hat*Tz, +lx_hat*Tz only; False: the full model output (code 14 behaviour, for checks)
RECONSTRUCT_TAU = False        # True (code 18): feed tau_raw + SIGN_XY * SIM_GAIN * y_published as the torque input
DELIVERED_GAIN_R = 0.65        # [-] delivered gain of code 18 in every phase (boost and steady); code 17 keeps the 0.9 -> 0.5 schedule
GAIN_START_XY = None           # code 21: delivered gain (roll, pitch) in the boost phase; None = DELIVERED_GAIN_R in every phase (codes 18-20)
GAIN_END_XY = None             # code 21: delivered gain (roll, pitch) in steady flight, reached over sched.RAMP_DOWN_S after the boost phase
SIM_GAIN = 0.9                 # tcn_gain_max of InitParam_v2.m for codes 17 / 18 (Simulink multiplies the node output by it)
SIGN_XY = (-1.0, 1.0)          # tcn_sign_xy of InitParam_v2.m: tau_c = sign * gain * y
TAU_IN_IDX = (12, 13)          # tau_x, tau_y positions in the 18-float /simulink/tcn_in message (tcn_node_v3.raw_features)
LIFT_H_M = 0.1                 # [m] altitude above the arm-time ground sample at which the reconstruction starts ramping in
RECON_RAMP_S = 1.0             # [s, node time] ramp of the reconstruction after lift-off (Simulink gate ramp, node hold / fade-in are over by then)
ENVELOPE = False               # True (code 19): plausibility envelope on the output, see item 4
ENV_K = 1.6                    # [-] output may exceed the low-passed measured need by this factor (the y label is 1.1-1.5 x the applied torque)
ENV_DELTA_NM = 0.08            # [N.m] plus this margin (also the largest output allowed when the measured need is 0)
ENV_TAU_S = 1.0                # [s, node time] low-pass of the measured total torque used by the envelope
TAU_PUB_MAX_NM = 1.25          # clip used for the published-output estimate (safety envelope tau_max_nm of the bundle)
OFFSET_OUTPUT = "offset_pred_norm"
BANNER_TAG = "tcn_node_v5ssched"
# ========================================================================


class Butter2:
    """2nd-order Butterworth low-pass (bilinear transform, pre-warped), direct form I so that the past outputs can be clamped."""

    def __init__(self, fc_hz: float, dt: float) -> None:
        k = math.tan(math.pi * fc_hz * dt)
        n = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        self.b0 = k * k * n
        self.a1 = 2.0 * (k * k - 1.0) * n
        self.a2 = (1.0 - math.sqrt(2.0) * k + k * k) * n

    def init(self, y: np.ndarray) -> None:
        """Steady state at y: a constant input y gives a constant output y."""
        self.x1, self.x2, self.y1, self.y2 = y.copy(), y.copy(), y.copy(), y.copy()

    def step(self, x: np.ndarray) -> np.ndarray:
        y = self.b0 * (x + 2.0 * self.x1 + self.x2) - self.a1 * self.y1 - self.a2 * self.y2
        self.x2, self.x1, self.y2, self.y1 = self.x1, x.copy(), self.y1, y
        return y.copy()

    def clamp(self, lo: np.ndarray, hi: np.ndarray) -> None:
        self.y1, self.y2 = np.clip(self.y1, lo, hi), np.clip(self.y2, lo, hi)


class StaticScheduledCore(sched.ScheduledCore):
    """ScheduledCore of the V5 bundle; replaces the deployed torque by the static hook moment, low-passes it after the boost phase and optionally
    rebuilds the total-torque input."""

    def reset(self) -> None:                                  # also called by TcnStreamCoreV3.__init__ (the ONNX session exists by then)
        super().reset()
        if not hasattr(self, "_off_idx"):
            names = [o.name for o in self.sess.get_outputs()]
            self._off_idx = names.index(OFFSET_OUTPUT)
            self._off_scale = float(self.cfg["v4"]["offset_scale_m"])
            self._iTz = self.names.index("T_psi_z_norm")
            self._run0 = self.sess.run
            self._last_outs = None

            def run(*a, **k):
                o = self._run0(*a, **k)
                self._last_outs = o
                return o

            self.sess.run = run
        self.lp_state: Optional[np.ndarray] = None
        self.lp_active = False
        self.y_pub = np.zeros(2)
        self.recon_s = 0.0
        self.env_f = np.zeros(2)
        self.bw = Butter2(BOOST_BW_HZ, self.dt_nom) if BOOST_BW_HZ > 0.0 else None
        self.gain_frac = 0.0                                  # 0 = GAIN_START_XY, 1 = GAIN_END_XY

    def delivered_gain(self):
        """Delivered gain of this tick: constant (codes 18-20) or start -> end following the boost phase (code 21)."""
        if GAIN_START_XY is None or GAIN_END_XY is None:
            return DELIVERED_GAIN_R
        if self.sched.boost and not self.sched.stale:
            self.gain_frac = max(self.gain_frac - self.dt_nom / sched.RAMP_UP_S, 0.0)
        else:                                                 # steady flight, or altitude lost (same rule as ZScheduler)
            self.gain_frac = min(self.gain_frac + self.dt_nom / sched.RAMP_DOWN_S, 1.0)
        g0, g1 = np.asarray(GAIN_START_XY, dtype=np.float64), np.asarray(GAIN_END_XY, dtype=np.float64)
        return g0 + self.gain_frac * (g1 - g0)

    def step(self, m: np.ndarray, vel_ned: np.ndarray, now: Optional[float] = None):
        m_in = np.array(m, dtype=np.float64, copy=True)
        sign = np.asarray(SIGN_XY, dtype=np.float64)
        tot_meas = np.array([float(m[TAU_IN_IDX[0]]), float(m[TAU_IN_IDX[1]])]) + sign * SIM_GAIN * self.y_pub   # applied total torque
        a_env = self.dt_nom / (ENV_TAU_S + self.dt_nom)
        self.env_f = self.env_f + a_env * (sign * tot_meas - self.env_f)                                         # output convention
        recon = 0.0
        if RECONSTRUCT_TAU:
            if self.sched.h > LIFT_H_M and not self.sched.stale:
                self.recon_s = min(self.recon_s + self.dt_nom, RECON_RAMP_S)
            recon = self.recon_s / RECON_RAMP_S
            for a in range(2):
                m_in[TAU_IN_IDX[a]] += recon * SIGN_XY[a] * SIM_GAIN * self.y_pub[a]
        out = super().step(m_in, vel_ned, now)                # base step + schedule scale on the full output
        scale = self.sched.scale
        if STATIC_HEAD:
            r_hat = np.asarray(self._last_outs[self._off_idx][0], dtype=np.float64) * self._off_scale     # [lx, ly] in metres
            tz = max(float(out["x_raw"][self._iTz]) * self.mg, 0.0)                                       # vertical rope tension [N], >= 0
            airborne = self.sched.h > LIFT_H_M or self.sched.stale     # on the ground the ground reaction corrupts Tz (u1 = 0 gives -mq g)
            out["tau_full"] = out["tau"]
            out["tau"] = np.array([-r_hat[1] * tz, r_hat[0] * tz]) * (scale if airborne else 0.0)
            out["r_hat"] = r_hat
        if RECONSTRUCT_TAU:
            gain = self.delivered_gain()
            out["tau"] = out["tau"] / scale * (gain / SIM_GAIN)
            out["gain"] = gain
        y = np.asarray(out["tau"], dtype=np.float64)
        if self.sched.boost or self.lp_state is None:
            if self.bw is not None:
                if self.lp_state is None or self.lp_active:      # first sample, or boost restarted in flight: continue from the current output
                    self.bw.init(y if self.lp_state is None else self.lp_state)
                y = self.bw.step(y)
                self.lp_state = y.copy()
            elif BOOST_LP_TAU_S > 0.0 and self.lp_state is not None:
                self.lp_state = self.lp_state + self.dt_nom / (BOOST_LP_TAU_S + self.dt_nom) * (y - self.lp_state)
                y = self.lp_state.copy()
            else:
                self.lp_state = y.copy()
            if self.lp_active:
                self.lp_active = False
                print(f"[{BANNER_TAG}] low-pass released (boost phase)", flush=True)
        else:
            if not self.lp_active:
                self.lp_active = True
                print(f"[{BANNER_TAG}] low-pass engaged: tau={LP_TAU_S} s, state={self.lp_state[:2]}", flush=True)
            a = self.dt_nom / (LP_TAU_S + self.dt_nom)
            self.lp_state = self.lp_state + a * (y - self.lp_state)
            y = self.lp_state.copy()
        if ENVELOPE:
            lo = np.minimum(0.0, ENV_K * self.env_f) - ENV_DELTA_NM
            hi = np.maximum(0.0, ENV_K * self.env_f) + ENV_DELTA_NM
            y = np.clip(y, lo, hi)
            if self.lp_state is not None and (not self.sched.boost or BOOST_LP_TAU_S > 0.0 or self.bw is not None):
                self.lp_state = np.clip(self.lp_state, lo, hi)        # no wind-up of the low-pass state outside the envelope
                if self.bw is not None and self.sched.boost:
                    self.bw.clamp(lo, hi)
        out["tau"] = y.astype(np.float64)
        self.y_pub = np.clip(y, -TAU_PUB_MAX_NM, TAU_PUB_MAX_NM)
        out["recon"] = recon
        return out


def banner() -> str:
    if RECONSTRUCT_TAU and GAIN_START_XY is not None:
        gain = f"delivered gain [roll pitch] start {list(GAIN_START_XY)} -> end {list(GAIN_END_XY)} over {sched.RAMP_DOWN_S} s after the boost"
    elif RECONSTRUCT_TAU:
        gain = f"constant delivered gain {DELIVERED_GAIN_R}"
    else:
        gain = f"schedule {sched.BOOST_GAIN} -> {sched.STEADY_GAIN}"
    boost_lp = f"Butterworth-2 {BOOST_BW_HZ} Hz" if BOOST_BW_HZ > 0.0 else f"{BOOST_LP_TAU_S} s"
    return (f"[{BANNER_TAG}] static head={STATIC_HEAD} (-ly_hat*Tz, +lx_hat*Tz, no lz term, no residual) | low-pass after boost {LP_TAU_S} s, during boost {boost_lp} | "
            f"total-torque input={RECONSTRUCT_TAU} (sign {SIGN_XY}, sim gain {SIM_GAIN}) | {gain} | "
            f"envelope={ENVELOPE} (K {ENV_K}, delta {ENV_DELTA_NM} N.m, {ENV_TAU_S} s) | bundle tcn_deploy_v5")


def main() -> None:
    if RECONSTRUCT_TAU:
        sched.STEADY_GAIN = sched.BOOST_GAIN              # scale stays 1; the delivered gain is set by DELIVERED_GAIN_R in step()
    v5.BANNER_TAG = BANNER_TAG
    sched.ScheduledCore = StaticScheduledCore             # sched.main() looks the class up at call time
    print(banner(), flush=True)
    v5.main()


if __name__ == "__main__":
    main()
