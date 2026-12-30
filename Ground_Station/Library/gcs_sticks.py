"""
gcs_sticks.py  -  turns the right stick into a speed command that starts and brakes at once but does not pump the payload.

StickShaper carries a small model of the payload (a pendulum of the declared rope length). At every step it picks the acceleration that brings the speed to the
stick with little swing of that model (LQR gains, then limits on acceleration and jerk). The model is driven by the command only, so it cannot become unstable
through the sensor; the measured swing is used once, as the start value of a new push.
The result is converted to the speed input of the block "GCS Controller" so that the filter of that block adds no delay.
"""
import math

import numpy as np
from scipy.linalg import solve_continuous_are

import gcs_core as core

# ============================== PARAMETERS ==============================
SWING_PERIOD = 0.95                  # measured swing period / 2 pi sqrt(rope / g) (logs 20261229: 0.89 .. 1.00)
R_ACC = 0.25                         # weight of the acceleration against the speed error (weight 1)
ACC_TAU_S = 0.05                     # [s] smoothing of the wanted acceleration
STEP_S, STEP_MAX_S = 0.005, 0.25     # integration step, longest time that is integrated at once
REST_V, REST_A, REST_SWING = 0.04, 0.12, 0.02   # [m/s, m/s^2, rad] below these with a centred stick: exact stop
SWING0_MAX = 0.5                     # [rad] largest measured swing used as a start value
# ========================================================================


class StickShaper:
    """Speed, acceleration and model swing in NED (north, east). swing > 0: the payload is ahead of the drone in that direction."""

    def __init__(self):
        self.v, self.a, self.th, self.om = (np.zeros(2) for _ in range(4))
        self.t, self.key, self.K, self.w2 = None, None, None, None

    def start(self, v, now, swing=None, rate=None):
        """New push: v = present speed; swing, rate = measured direction of the rope [rad, rad/s] or None."""
        self.v, self.t = np.array(v, dtype=float), now
        self.a = np.zeros(2)
        ok = swing is not None and np.all(np.isfinite(swing)) and np.all(np.isfinite(rate))
        self.th = np.clip(swing, -SWING0_MAX, SWING0_MAX) if ok else np.zeros(2)
        self.om = np.clip(rate, -1.0, 1.0) if ok else np.zeros(2)

    def at_rest(self):
        return not (self.v.any() or self.a.any() or self.th.any() or self.om.any())

    def gains(self, rope, weight):
        """Feedback gains for speed error, swing and swing rate; weight 0 = no attention to the payload."""
        if self.key != (rope, weight):
            w2 = core.G / max(rope, 0.2) / SWING_PERIOD**2
            A = np.array([[0.0, 0, 0], [0, 0, 1], [0, -w2, 0]])
            B = np.array([[1.0], [0], [-w2 / core.G]])
            q = max(weight, 1e-3) * core.G**2
            P = solve_continuous_are(A, B, np.diag([1.0, q, 0.5 * q / w2]), np.array([[R_ACC]]))
            self.key, self.K, self.w2 = (rope, weight), (B.T @ P / R_ACC)[0], w2
        return self.K, self.w2

    def step(self, target, acc, jerk, rope, weight, now):
        """Speed command [m/s, NED] for the block; acc, jerk = limits of the horizontal acceleration."""
        target = np.asarray(target, dtype=float)
        (kv, kt, ko), w2 = self.gains(rope, weight)
        left = min(max(now - self.t, 0.0), STEP_MAX_S)
        self.t = now
        j = np.zeros(2)
        while left > 1e-9:
            h = min(left, STEP_S)
            left -= h
            want = -(kv * (self.v - target) + kt * self.th + ko * self.om)
            want *= min(1.0, acc / max(float(np.linalg.norm(want)), 1e-9))
            j = (want - self.a) / ACC_TAU_S
            j *= min(1.0, jerk / max(float(np.linalg.norm(j)), 1e-9))
            self.a = self.a + j * h
            self.v = self.v + self.a * h
            self.om = self.om - w2 * (np.sin(self.th) + self.a / core.G * np.cos(self.th)) * h
            self.th = self.th + self.om * h
        if not target.any() and np.linalg.norm(self.v) < REST_V and np.linalg.norm(self.a) < REST_A \
                and math.sqrt(float(self.th @ self.th + self.om @ self.om / w2)) < REST_SWING:
            self.v, self.a, self.th, self.om = (np.zeros(2) for _ in range(4))
            return np.zeros(2)
        return self.v + (self.a + core.STICK_TAU * j) / core.STICK_KV      # inverse of the speed filter of the block
