#!/usr/bin/env python3
"""
tcn_node_v4sched.py  -  the V4 node (tcn_node_v4.py, unchanged) with an EVENT-SCHEDULED output scale driven by altitude and vertical acceleration
(model code 10, hypothesis H-sched of campaign E12).

Why (campaign E11, tcn_v4, +0.08 m, hand-flown): a high Simulink gain lowers the take-off peak (g 0.9: 20.8 deg, g 0.7: 23.0, g 0.5: 34.6 of the survivors)
but raises the late static error (0.9: 2.8 deg, 0.7: 1.55, 0.5: 1.03) and the 0.2-1 Hz swing (4.4 / 2.9 / 1.9 deg). So the high gain is useful only
around the take-off. The Simulink gain tcn_gain_max (InitParam_v2.m) is a constant, so the schedule lives here: the raw output y of the model is
multiplied by a scale s in [STEADY_GAIN / BOOST_GAIN, 1]; with tcn_gain_max = BOOST_GAIN the delivered gain is BOOST_GAIN in the boost phase and
STEADY_GAIN afterwards.

A fixed timer fails (log evidence, E11): the payload leaves the ground 2.7-14 s after the arm edge and the cruise altitude differs from flight to flight.
So the phase is decided from the measured motion. Inputs (no Simulink change): relative height h = -(z - z_ground) from /simulink/pos (z_ground = the
first sample after the arm edge, the PX4 local origin has a random offset), the vertical acceleration az (m[9] of /simulink/tcn_in, NED, gravity-free,
about 0 in hover) and the vertical speed vz (/simulink/vel).

    BOOST (scale 1)   while the payload is not free (h <= L + FREE_MARGIN_M, L = m[17], the rule of preprocess_dataset_v3: alt > L + 0.15), and
                      after it is free until the vertical motion has been quiet for SETTLE_S: |az_f| < AZ_QUIET_MPS2 and |vz| < VZ_QUIET_MPS
                      (az_f = first-order low-pass of az, AZ_FILTER_S);
    STEADY            after that; the scale moves to STEADY_GAIN / BOOST_GAIN with the rate 1 / RAMP_DOWN_S (full swing);
    RE-BOOST          if |az_f| > AZ_TRIGGER_MPS2 (a take-off-like vertical manoeuvre), the scale returns to 1 at the rate 1 / RAMP_UP_S.
    FAIL-SAFE         when /simulink/pos is older than POS_STALE_S the target is the STEADY scale (the validated reference gain 0.5).

Thresholds come from the E11 logs: take-off |az_f| up to 1.7 m/s2 and |vz| up to 1.8 m/s, the hourglass cruise (z oscillating 8-16 m) |az_f| <= 0.4 and
|vz| <= 1.2 m/s, so AZ_TRIGGER 1.0 separates them; the quiet test uses both az and vz because az is about 0 during a constant-speed climb.
After a stream reset in flight (time gap) the altitude reference and the "payload free" latch are kept and the boost restarts (quiet timer cleared);
after an arm edge on the ground the reference is taken again.

Everything else (topics, 18-in / 10-out layout, safety envelope, hold and fade-in of tcn_node_v4.py) is unchanged: the scale is applied to the raw output before
the safety envelope. Needs tcn_node_v4.py, tcn_node_v3.py and tcn_deploy_v4/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle is NOT modified.
The node subscribes /simulink/pos itself (published by px4_matlab_bridge.py); a status line is printed every REPORT_S seconds and at every phase change
(first lines of /tmp/tcn_env/tcn_node.log).
"""
import math
import time
from typing import Optional

import numpy as np

import tcn_node_v3 as base
import tcn_node_v4 as v4

# ============================== PARAMETERS ==============================
BOOST_GAIN = 0.9          # delivered gain in the boost phase; must equal tcn_gain_max of InitParam_v2.m for this model code
STEADY_GAIN = 0.5         # delivered gain in steady flight (V4 reference arm of E11)
POS_TOPIC = "/simulink/pos"   # [x, y, z] NED from px4_matlab_bridge.py (vehicle_local_position)
POS_STALE_S = 0.5         # [s, wall clock] age after which the altitude is considered lost (fail-safe: STEADY scale)
FREE_MARGIN_M = 0.15      # [m] payload free when h > L + FREE_MARGIN_M (same margin as preprocess_dataset_v3.py)
FREE_HYST_M = 0.30        # [m] latch released when h < L + FREE_MARGIN_M - FREE_HYST_M (landing)
AZ_FILTER_S = 0.5         # [s, node time] time constant of the vertical-acceleration low-pass
AZ_QUIET_MPS2 = 0.5       # [m/s2] |az_f| below this counts as quiet (hourglass cruise <= 0.4)
VZ_QUIET_MPS = 0.5        # [m/s] |vz| below this counts as quiet
SETTLE_S = 2.0            # [s, node time] continuous quiet needed to leave the boost phase
AZ_TRIGGER_MPS2 = 1.0     # [m/s2] |az_f| above this (payload free) restarts the boost phase
RAMP_DOWN_S = 6.0         # [s] time of the full scale swing 1 -> STEADY_GAIN / BOOST_GAIN
RAMP_UP_S = 0.5           # [s] time of the full scale swing STEADY_GAIN / BOOST_GAIN -> 1
REPORT_S = 2.0            # [s, wall clock] status line period
BANNER_TAG = "tcn_node_v4sched"
# ========================================================================


class PosTracker:
    """Latest /simulink/pos sample (written by the ROS callback, read by the 125 Hz step)."""

    def __init__(self) -> None:
        self.z: Optional[float] = None
        self.wall = -1e9
        self.sub_made = False

    def on_msg(self, msg) -> None:
        d = msg.data
        if len(d) >= 3 and math.isfinite(d[2]):
            self.z = float(d[2])
            self.wall = time.monotonic()

    def fresh_z(self, now: float) -> Optional[float]:
        if self.z is not None and (now - self.wall) <= POS_STALE_S:
            return self.z
        return None


TRACK = PosTracker()


class ZScheduler:
    """Scale of the raw model output from altitude (relative to the ground at arm) and vertical acceleration / speed."""

    def __init__(self) -> None:
        self.z0: Optional[float] = None
        self.free = False
        self.events = []        # (tag, h) messages produced since the last pop_events()
        self.reset()

    def reset(self) -> None:
        keep_ref = self.free and self.z0 is not None     # reset while airborne (time gap): keep the reference
        if not keep_ref:
            self.z0 = None
            self.free = False
        self.boost = True
        self.scale = 1.0
        self.quiet_s = 0.0
        self.az_f = 0.0
        self.h = 0.0
        self.stale = False

    def pop_events(self):
        ev, self.events = self.events, []
        return ev

    def step(self, dt: float, az: float, vz: float, rope_l: float, z: Optional[float]) -> float:
        steady_rel = STEADY_GAIN / BOOST_GAIN
        a = dt / (AZ_FILTER_S + dt)
        self.az_f += a * (az - self.az_f)
        if z is None:                                   # altitude lost: fail-safe to the validated steady gain
            if not self.stale:
                self.events.append(("pos_lost", self.h))
            self.stale = True
            target = steady_rel
        else:
            if self.stale:
                self.events.append(("pos_back", self.h))
            self.stale = False
            if self.z0 is None:
                self.z0 = z
            self.h = -(z - self.z0)
            free_thr = rope_l + FREE_MARGIN_M
            if not self.free and self.h > free_thr:
                self.free = True
                self.events.append(("payload_free", self.h))
            elif self.free and self.h < free_thr - FREE_HYST_M:
                self.free = False
                self.boost = True
                self.events.append(("landed", self.h))
            if not self.free:
                self.boost = True
                self.quiet_s = 0.0
            elif abs(self.az_f) > AZ_TRIGGER_MPS2:
                if not self.boost:
                    self.events.append(("re_boost", self.h))
                self.boost = True
                self.quiet_s = 0.0
            elif self.boost:
                if abs(self.az_f) < AZ_QUIET_MPS2 and abs(vz) < VZ_QUIET_MPS:
                    self.quiet_s += dt
                else:
                    self.quiet_s = 0.0
                if self.quiet_s >= SETTLE_S:
                    self.boost = False
                    self.events.append(("boost_end", self.h))
            target = 1.0 if self.boost else steady_rel
        up, down = (1.0 - steady_rel) / RAMP_UP_S * dt, (1.0 - steady_rel) / RAMP_DOWN_S * dt
        self.scale = min(target, self.scale + up) if target > self.scale else max(target, self.scale - down)
        return self.scale


class ScheduledCore(base.TcnStreamCoreV3):
    """TcnStreamCoreV3 whose raw tau output is multiplied by the ZScheduler scale."""

    def reset(self) -> None:                           # also called by TcnStreamCoreV3.__init__
        super().reset()
        if not hasattr(self, "sched"):
            self.sched = ZScheduler()
            self.last_report = -1e9
        else:
            self.sched.reset()

    def step(self, m: np.ndarray, vel_ned: np.ndarray, now: Optional[float] = None):
        out = super().step(m, vel_ned)
        now = time.monotonic() if now is None else now
        s = self.sched
        scale = s.step(self.dt_nom, float(m[9]), float(vel_ned[2]), float(m[17]), TRACK.fresh_z(now))
        out["tau"] = out["tau"] * scale
        for tag, h in s.pop_events():
            print(f"[{BANNER_TAG}] {tag}: h={h:.2f} m az_f={s.az_f:.2f} scale={scale:.3f} (delivered gain {scale * BOOST_GAIN:.2f})", flush=True)
        if now - self.last_report >= REPORT_S:
            self.last_report = now
            print(f"[{BANNER_TAG}] status: phase={'BOOST' if s.boost else 'STEADY'} free={int(s.free)} h={s.h:.2f} m az_f={s.az_f:.2f} "
                  f"vz={float(vel_ned[2]):.2f} quiet={s.quiet_s:.1f}s scale={scale:.3f} pos={'LOST' if s.stale else 'ok'}", flush=True)
        return out


def install_pos_subscription() -> None:
    """Make every node that subscribes the velocity topic also subscribe POS_TOPIC (tcn_node_v3.run_node builds its node internally)."""
    import rclpy.node
    from std_msgs.msg import Float64MultiArray
    orig = rclpy.node.Node.create_subscription

    def create_subscription(self, msg_type, topic, callback, qos_profile, *args, **kwargs):
        sub = orig(self, msg_type, topic, callback, qos_profile, *args, **kwargs)
        if topic == base.DEFAULT_VEL_TOPIC and not TRACK.sub_made:
            TRACK.sub_made = True
            TRACK.sub = orig(self, Float64MultiArray, POS_TOPIC, TRACK.on_msg, qos_profile)
        return sub

    rclpy.node.Node.create_subscription = create_subscription


def main() -> None:
    base.TcnStreamCoreV3 = ScheduledCore                  # run_node looks the class up at call time
    install_pos_subscription()
    print(f"[{BANNER_TAG}] altitude / vertical-acceleration schedule: boost (delivered gain {BOOST_GAIN}) until the payload is free (h > L + {FREE_MARGIN_M} m) "
          f"and az_f < {AZ_QUIET_MPS2} m/s2, |vz| < {VZ_QUIET_MPS} m/s for {SETTLE_S} s; then {STEADY_GAIN} (scale {STEADY_GAIN / BOOST_GAIN:.3f}); "
          f"re-boost at |az_f| > {AZ_TRIGGER_MPS2}; pos={POS_TOPIC} => correct ONLY IF tcn_gain_max = {BOOST_GAIN} in InitParam_v2.m", flush=True)
    v4.main()


if __name__ == "__main__":
    main()
