"""
gcs_core.py  -  command layout and trajectory maths of the ground station.

TrajectoryEngine is the Python twin of the MATLAB Function block "GCS Controller" (same phases, same formulas, same limits).  The app uses it to draw the
preview and to run the demo mode; in a real flight the set-points are produced by the Simulink block, never by this file.
If a limit is changed in the MATLAB text, change it here too (block PARAMETERS below).

Frames: NED metres (x north, y east, z down).  "height" is positive up, measured from the ground level stored at arming.  Time: PX4 seconds.
"""
import math

import numpy as np

# ============================== PARAMETERS (same values as the MATLAB block) ==============================
CHART_VERSION = 3                                           # element 40 of gcs_state; the app refuses to fly with a version that is not in CHART_USABLE
CHART_USABLE, CHART_NOSE = (2, 3), 3                        # version 2 = everything except "nose along the path"
H_DEFAULT, T_TAKEOFF, H_REF = 8.0, 8.0, 8.0
ROPE_CLEAR, TAKEOFF_CLEAR, H_MAX, FENCE_R = 1.0, 1.5, 40.0, 300.0
LINK_TIMEOUT_S = 1.0
A_FRACTION = 0.60                                           # share of a_max_xy / a_max_z of the SMC that a command may use
KIN_DEFAULT = (4.0, 1.8, 1.8, 1.2, 8.0)                     # used for a kinematic element that is 0: v_xy, a_xy, v_z, a_z, stick jerk
KIN_MIN = (0.2, 0.2, 0.2, 0.2, 1.0)
BRAKE_FRACTION, A_BRAKE_MIN, A_BRAKE_Z, T_BRAKE_MIN = 0.83, 0.5, 1.5, 1.0
LAPS_MAX, AMP_MIN = 20, 1.0
WP_MAX, WP_GAP, WP_MIN_HOR, WP_TURN_COS = 20, 0.3, 1.0, -0.5       # waypoints: closer ones are skipped; vertical moves and turns above 120 deg start from rest
SMOOTH_MIN_S, SMOOTH_MAX_S = 1.0, 4.5                       # averaging window of the speed profile = period of the payload, inside these limits
A_TAN_MIN = 0.15                                            # share of the acceleration limit that is always available along the path
N_TAB, N_SCALE = 2400, 800
STICK_KV, STICK_TAU, EDGE_K = 2.5, 0.10, 0.35
YAW_ACC, YAW_TAU, YAW_RATE_MAX = 1.2, 0.15, 3.0             # [rad/s^2, s, rad/s]
NOSE_RATE, NOSE_K, NOSE_TOL = 0.785, 1.5, 0.05              # nose along the path: default turning speed, speed per rad of error, error at which a path starts
K_MEAS_MIN, K_MEAS_MAX, K_MEAS_TAU_S = 0.5, 4.0, 0.3        # element 12 of gcs_cmd: PX4 seconds per Simulink second measured by the gateway (0 = unknown)
G = 9.81
DEFAULT_LIM = dict(v_max=100.0, a_max=3.0, k_ts=1.6, vz_max=100.0, az_max=3.0, rope=2.0)  # values of InitParamGcs.m
# ==========================================================================================================

MODE_TAKEOFF, MODE_HOLD, MODE_ROUTE, MODE_TRAJ, MODE_STICKS, MODE_LAND = 1, 2, 3, 4, 5, 6
ST_DISARMED, ST_TAKEOFF, ST_HOLD, ST_BRAKE, ST_ROUTE, ST_TRAJ, ST_STICKS, ST_LAND = range(8)
STATE_NAMES = ("Chưa ARM", "Cất cánh", "Giữ vị trí", "Đang hãm", "Bay lộ trình", "Bay quỹ đạo", "Bay bằng cần", "Hạ cánh")
TRAJ_NAMES = {1: "Lemniscate (số 8 phẳng)", 2: "Đồng hồ cát (số 8 lên xuống)", 3: "Vòng tròn / elip", 4: "Xoắn ốc lên cao"}
TRAJ_USES_HEIGHT = (2, 4)
WP, WP_TAKEOFF, WP_LAND = 0, 1, 2                             # kinds of a waypoint of the app; the block receives only points to fly to
KIND_NAMES = ("Điểm bay", "Cất cánh", "Hạ cánh")
LINE_TOL = 0.2                                              # [m] straight route: a point closer than this to the line through its neighbours is passed without stopping
REJECT_TEXT = {1: "lộ trình hoặc quỹ đạo nằm ngoài vùng bay cho phép", 2: "lệnh hoặc tham số không hợp lệ"}
N_CMD = 80          # elements of /simulink/gcs_cmd that are used
N_STATE = 40        # elements of /simulink/gcs_state that are used
I_NOSE, I_NOSE_RATE, I_TURNING = 17, 18, 34                 # command: nose along the path, its turning speed [rad/s]; state: 1 while the nose turns before a path
I_KIN, I_NWP, I_WP = 12, 19, 20                             # positions (from 0) of the kinematic elements, of the number of waypoints and of the first waypoint


def edge_speed(a, d):
    """Largest speed towards a limit that is d metres away."""
    d = max(d, 0.0)
    return min(math.sqrt(a * d), EDGE_K * d)


def clip(x, lo, hi):
    return min(max(x, lo), hi)


def kinematics(c, lim):
    """[v_xy, a_xy, v_z, a_z, stick jerk] of a command; only the accelerations have an upper limit (what the SMC is allowed to use)."""
    k = [max(c[I_KIN + i] if c[I_KIN + i] > 0 else KIN_DEFAULT[i], KIN_MIN[i]) for i in range(5)]
    k[1] = min(k[1], max(A_FRACTION * lim["a_max"], KIN_MIN[1]))
    k[3] = min(k[3], max(A_FRACTION * lim["az_max"], KIN_MIN[3]))
    k[0], k[2] = min(k[0], lim["v_max"]), min(k[2], lim["vz_max"])
    return k


def smooth_window(rope):
    return clip(2 * math.pi * math.sqrt(max(rope, 0.0) / G), SMOOTH_MIN_S, SMOOTH_MAX_S)


# ---------------------------------------------------------------------------------------------------------
# geometry: position offset from the start point and its derivatives with respect to the path parameter q, all NED, arrays (n, 3)
# ---------------------------------------------------------------------------------------------------------
class Shape:
    """Preset trajectory: [forward, right, up] turned by psi."""

    def __init__(self, code, A, B, H, laps, psi):
        self.code, self.A, self.B, self.H, self.laps, self.psi = code, A, B, H, laps, psi
        self.q = np.arange(N_TAB + 1) * (2 * math.pi * laps / N_TAB)

    def eval(self, q):
        q = np.atleast_1d(np.asarray(q, float))
        s, c, z, A, B, H = np.sin(q), np.cos(q), np.zeros_like(q), self.A, self.B, self.H
        if self.code <= 2:
            e, d1, d2 = [A * s, B * np.sin(2 * q), z], [A * c, 2 * B * np.cos(2 * q), z], [-A * s, -4 * B * np.sin(2 * q), z]
            if self.code == 2:
                e[2], d1[2], d2[2] = 0.5 * H * (1 - np.cos(2 * q)), H * np.sin(2 * q), 2 * H * np.cos(2 * q)
        else:
            e, d1, d2 = [A * s, B * (1 - c), z], [A * c, B * s, z], [-A * s, B * c, z]
            if self.code == 4:
                e[2], d1[2] = H * q / (2 * math.pi * self.laps), z + H / (2 * math.pi * self.laps)
        cp, sp = math.cos(self.psi), math.sin(self.psi)
        return tuple(np.stack([cp * x[0] - sp * x[1], sp * x[0] + cp * x[1], -x[2]], axis=1) for x in (e, d1, d2))


class Leg:
    """Smooth curve through the points P (n + 1, 3): x, y natural cubic spline, z rises or falls only between two points (never beyond them).
    A single segment is a straight line."""

    def __init__(self, P):
        self.P = P = np.asarray(P, float)
        n = self.n = len(P) - 1
        self.h = np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1))              # centripetal parameter: no loops at short segments
        self.k = np.concatenate([[0.0], np.cumsum(self.h)])
        self.M = np.zeros((n + 1, 2))
        if n > 1:
            h, sl = self.h, np.diff(P[:, :2], axis=0) / self.h[:, None]
            cp, dp = np.zeros(n + 1), np.zeros((n + 1, 2))
            for i in range(1, n):
                m = 2 * (h[i - 1] + h[i]) - h[i - 1] * cp[i - 1]
                cp[i], dp[i] = h[i] / m, (6 * (sl[i] - sl[i - 1]) - h[i - 1] * dp[i - 1]) / m
            for i in range(n - 1, 0, -1):
                self.M[i] = dp[i] - cp[i] * self.M[i + 1]
        ns = N_TAB // n
        self.q = np.concatenate([self.k[i] + np.arange(ns) * (self.h[i] / ns) for i in range(n)] + [[self.k[n]]])

    def eval(self, q):
        q = np.atleast_1d(np.asarray(q, float))
        i = np.clip(np.searchsorted(self.k, q, side="right") - 1, 0, self.n - 1)
        h, P, M = self.h[i][:, None], self.P, self.M
        B = (q - self.k[i])[:, None] / h
        A = 1 - B
        e, d1, d2 = np.zeros((len(q), 3)), np.zeros((len(q), 3)), np.zeros((len(q), 3))
        p0, p1 = P[i, :2], P[i + 1, :2]
        e[:, :2] = A * p0 + B * p1 + ((A**3 - A) * M[i] + (B**3 - B) * M[i + 1]) * h**2 / 6
        d1[:, :2] = (p1 - p0) / h + ((1 - 3 * A**2) * M[i] + (3 * B**2 - 1) * M[i + 1]) * h / 6
        d2[:, :2] = A * M[i] + B * M[i + 1]
        u, hz, dz = B[:, 0], h[:, 0], P[i + 1, 2] - P[i, 2]
        if self.n == 1:
            e[:, 2], d1[:, 2] = P[i, 2] + dz * u, dz / hz
        else:
            e[:, 2] = P[i, 2] + dz * (10 * u**3 - 15 * u**4 + 6 * u**5)
            d1[:, 2] = dz * (30 * u**2 - 60 * u**3 + 30 * u**4) / hz
            d2[:, 2] = dz * (60 * u - 180 * u**2 + 120 * u**3) / hz**2
        return e, d1, d2


def frame(d1, d2):
    """Speed of the parameter, unit tangent and curvature vector."""
    g = np.linalg.norm(d1, axis=1)
    T = d1 / g[:, None]
    return g, T, (d2 - T * np.sum(T * d2, axis=1)[:, None]) / g[:, None]**2


class Motion:
    """Time law on a path: as fast as the limits allow (slower in the bends), then averaged over the window Tj.  A window equal to the period of the payload
    makes the acceleration continuous and leaves little swing behind after a speed change."""

    def __init__(self, geo, kin, Tj):
        self.geo, self.Tj = geo, Tj
        vl, al, vzl, azl = kin[:4]
        q = self.q = geo.q
        e, d1, d2 = geo.eval(q)
        g, T, K = frame(d1, d2)
        self.g = g
        s = self.s = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(q))])
        self.S = float(s[-1])
        tiny = 1e-9
        Txy, Tz, Kxy, Kz = np.hypot(T[:, 0], T[:, 1]), np.abs(T[:, 2]), np.hypot(K[:, 0], K[:, 1]), np.abs(K[:, 2])
        lim = np.minimum(np.minimum(vl / np.maximum(Txy, tiny), vzl / np.maximum(Tz, tiny)),
                         np.minimum(np.sqrt(al / np.maximum(Kxy, tiny)), np.sqrt(azl / np.maximum(Kz, tiny))))
        v = lim.copy()                                                            # hold the speed of a bend over the whole averaging window
        half = 0.5 * Tj * lim
        lo, hi = np.searchsorted(s, s - half, side="left"), np.searchsorted(s, s + half, side="right")
        for i in range(len(s)):
            np.minimum(v[lo[i]:hi[i]], lim[i], out=v[lo[i]:hi[i]])
        v[0] = v[-1] = 0.0
        ds, w = np.diff(s).tolist(), v.tolist()
        Txy, Tz, Kxy, Kz = Txy.tolist(), Tz.tolist(), Kxy.tolist(), Kz.tolist()

        def tangential(i, ww):
            axy = max(math.sqrt(max(al * al - (Kxy[i] * ww)**2, 0.0)), A_TAN_MIN * al) / max(Txy[i], tiny)
            az = max(azl - Kz[i] * ww, A_TAN_MIN * azl) / max(Tz[i], tiny)
            return min(axy, az)

        n = len(w) - 1
        for i in range(n):
            w[i + 1] = min(w[i + 1], math.sqrt(w[i]**2 + 2 * tangential(i, w[i]**2) * ds[i]))
        for i in range(n, 0, -1):
            w[i - 1] = min(w[i - 1], math.sqrt(w[i]**2 + 2 * tangential(i, w[i]**2) * ds[i - 1]))
        w, ds = np.array(w), np.array(ds)
        dt = 2 * ds / (w[1:] + w[:-1])
        self.w, self.at = w, np.diff(w) / dt
        self.t = np.concatenate([[0.0], np.cumsum(dt)])
        self.I = np.concatenate([[0.0], np.cumsum(s[:-1] * dt + 0.5 * w[:-1] * dt**2 + self.at * dt**3 / 6)])
        self.c, self.T = 1.0, float(self.t[-1]) + Tj
        tt = np.arange(1, N_SCALE) * (self.T / N_SCALE)
        _, V, A = self.eval(tt)
        self.c = max(1.0, float(np.max(np.hypot(V[:, 0], V[:, 1]))) / vl, float(np.max(np.abs(V[:, 2]))) / vzl,
                     math.sqrt(float(np.max(np.hypot(A[:, 0], A[:, 1]))) / al), math.sqrt(float(np.max(np.abs(A[:, 2]))) / azl))
        self.v_peak = float(np.max(np.linalg.norm(V, axis=1))) / self.c
        self.v_hor = float(np.max(np.hypot(V[:, 0], V[:, 1]))) / self.c          # shown in the app: comparable with the horizontal speed limit
        self.T *= self.c

    def _raw(self, t):
        t = np.clip(t, None, self.t[-1] + 1e9)
        x = np.clip(t, 0.0, self.t[-1])
        i = np.clip(np.searchsorted(self.t, x, side="right") - 1, 0, len(self.t) - 2)
        d, a, w = x - self.t[i], self.at[i], self.w[i]
        s, W = self.s[i] + w * d + 0.5 * a * d**2, w + a * d
        J = self.I[i] + self.s[i] * d + 0.5 * w * d**2 + a * d**3 / 6 + self.S * np.maximum(t - self.t[-1], 0.0)
        out = (t < 0) | (t > self.t[-1])
        return J, s, np.where(out, 0.0, W)

    def eval(self, tp):
        """(offset, velocity, acceleration) at tp [PX4 s], arrays (n, 3)."""
        return self.eval_dir(tp)[:3]

    def eval_dir(self, tp):
        """The same and the direction of the path."""
        t = np.atleast_1d(np.asarray(tp, float)) / self.c
        J1, s1, w1 = self._raw(t)
        J0, s0, w0 = self._raw(t - self.Tj)
        s, w, a = (J1 - J0) / self.Tj, (s1 - s0) / self.Tj, (w1 - w0) / self.Tj
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        L = self.s[i + 1] - self.s[i]
        u = np.clip((s - self.s[i]) / L, 0.0, 1.0)
        m0, m1 = L / self.g[i], L / self.g[i + 1]
        dq = self.q[i + 1] - self.q[i]
        q = self.q[i] + m0 * (u - 2 * u**2 + u**3) + dq * (3 * u**2 - 2 * u**3) + m1 * (u**3 - u**2)
        e, d1, d2 = self.geo.eval(q)
        _, T, K = frame(d1, d2)
        w, a = (w / self.c)[:, None], (a / self.c**2)[:, None]
        return e, T * w, K * w**2 + T * a, T


def yaw_step(yaw_w, wc, dt):
    """Yaw rate after dt when the rate wc is asked for."""
    w = yaw_w + clip((wc - yaw_w) / YAW_TAU, -YAW_ACC, YAW_ACC) * dt
    return 0.0 if wc == 0 and abs(w) < 1e-3 else w


def nose_rate(d, v, a, yaw, yaw_w, w_max):
    """(yaw rate that keeps the nose along the path direction d, True when the nose points along it)."""
    if math.hypot(d[0], d[1]) < 0.2:                        # climb on the spot: the nose keeps its direction
        return 0.0, True
    err = math.atan2(d[1], d[0]) - yaw
    err = math.atan2(math.sin(err), math.cos(err))
    v2 = v[0]**2 + v[1]**2
    w = (v[0] * a[1] - v[1] * a[0]) / v2 if v2 > 0.01 else 0.0
    w += np.sign(err) * min(NOSE_K * abs(err), math.sqrt(YAW_ACC * abs(err)))
    return clip(w, -w_max, w_max), abs(err) < NOSE_TOL and abs(yaw_w) < 2 * NOSE_TOL


def nose_limit(rate):
    return min(rate if rate > 0 else NOSE_RATE, YAW_RATE_MAX)


def turn_time(d, yaw, rate, dt=0.02):
    """(time to turn the nose to the direction d before a path starts [PX4 s], heading reached)."""
    w, t = 0.0, 0.0
    while t < 120:
        wc, ok = nose_rate(d, (0, 0), (0, 0), yaw, w, nose_limit(rate))
        if ok:
            break
        w = yaw_step(w, wc, dt)
        yaw, t = yaw + w * dt, t + dt
    return t, yaw


# ---------------------------------------------------------------------------------------------------------
# commands -> paths
# ---------------------------------------------------------------------------------------------------------
def plan_shape(code, A, B, H, laps, psi, p, z0, xy0, kin, rope):
    """(reject, Motion) of a preset trajectory that starts at p."""
    code, laps = int(round(code)), int(clip(round(laps), 1, LAPS_MAX))
    if not 1 <= code <= 4 or A < AMP_MIN or B < AMP_MIN:
        return 2, None
    H = clip(H, 0.0, max(H_MAX - (z0 - p[2]), 0.0)) if code in TRAJ_USES_HEIGHT else 0.0
    geo = Shape(code, A, B, H, laps, psi)
    e = geo.eval(geo.q)[0]
    if float(np.max(np.hypot(p[0] - xy0[0] + e[:, 0], p[1] - xy0[1] + e[:, 1]))) > FENCE_R:
        return 1, None
    return 0, Motion(geo, kin, smooth_window(rope))


def route_points(wps, p, z0, xy0, h_min):
    """(reject, points NED (n + 1, 3) that start at p); points that lie almost on the previous one are skipped."""
    P = [np.asarray(p, float)]
    for x, y, h in wps:
        t = np.array([x, y, z0 - clip(h, h_min, H_MAX)])
        if math.hypot(t[0] - xy0[0], t[1] - xy0[1]) > FENCE_R:
            return 1, None
        if np.linalg.norm(t - P[-1]) > WP_GAP:
            P.append(t)
    return (0, np.array(P)) if len(P) > 1 else (2, None)


def leg_end(P, i0):
    """Index of the point where the leg that starts at P[i0] ends (the drone stops there)."""
    i = i0 + 1
    while i < len(P) - 1:
        a, b = P[i, :2] - P[i - 1, :2], P[i + 1, :2] - P[i, :2]
        la, lb = math.hypot(*a), math.hypot(*b)
        if la < WP_MIN_HOR or lb < WP_MIN_HOR or a[0] * b[0] + a[1] * b[1] < WP_TURN_COS * la * lb:
            break
        i += 1
    return i


def corners(P):
    """Points where a route of straight lines changes its direction, with both ends. Points on the line between two of them are left out: the drone passes them."""
    keep, i = [0], 1
    while i < len(P) - 1:
        a, b = P[keep[-1]], P[i + 1]
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        q = P[keep[-1] + 1:i + 1] - a
        along = q @ u
        if np.any(np.linalg.norm(q - along[:, None] * u, axis=1) > LINE_TOL) or np.any(np.diff(np.concatenate([[0.0], along, [np.linalg.norm(b - a)]])) <= 0):
            keep.append(i)
        i += 1
    return P[keep + [len(P) - 1]]


def brake_time(v, a, a_lim):
    """Duration of a smooth stop from (v, a) that respects a_lim."""
    T = max(T_BRAKE_MIN, 1.5 * np.linalg.norm(v) / a_lim)
    lim_a = max(a_lim, 1.02 * np.linalg.norm(a))
    u = np.arange(21) / 20
    for _ in range(60):
        acc = np.outer(v, -6 * u + 6 * u**2) / T + np.outer(a, 1 - 4 * u + 3 * u**2)
        if np.max(np.linalg.norm(acc, axis=0)) <= lim_a * (1 + 1e-9):
            break
        T *= 1.05
    return T


class TrajectoryEngine:
    """Python twin of the MATLAB block. step(t, armed, body_pos, cmd) -> (pos_sp, vel_sp, acc_sp, yaw_sp, stop, state40) with the block's output units."""

    def __init__(self, lim=None):
        self.lim = dict(DEFAULT_LIM, **(lim or {}))
        self.st, self.t_prev, self.t_arm, self.stop = ST_DISARMED, None, -1.0, False
        self.p = self.v = self.a = np.zeros(3)
        self.tp = self.T = 0.0
        self.z0, self.xy0, self.porg = 0.0, np.zeros(2), np.zeros(3)
        self.last_id = self.last_seq = 0.0
        self.t_seq, self.link_seen, self.reject, self.pend = -1e9, False, 0, 0
        self.w, self.kf, self.yaw, self.yaw_w = 0.0, None, 0.0, 0.0
        self.P, self.i0, self.i1 = np.zeros((1, 3)), 0, 0

    def _brake(self):
        self.st, self.tp = ST_BRAKE, 0.0
        self.pb, self.vb, self.ab = self.p.copy(), self.v.copy(), self.a.copy()
        Txy, Tz = brake_time(self.v[:2], self.a[:2], max(BRAKE_FRACTION * self.kin[1], A_BRAKE_MIN)), brake_time(self.v[2:], self.a[2:], A_BRAKE_Z)
        if self.v[2] > 0.05:
            Tz = min(Tz, max(2 * (self.z0 - self.p[2] - self.h_min) / self.v[2], 0.5 * T_BRAKE_MIN))
        self.Tb, self.T = np.array([Txy, Txy, Tz]), max(Txy, Tz)

    def _start_leg(self):
        self.i1 = leg_end(self.P, self.i0)
        self.mo = Motion(Leg(self.P[self.i0:self.i1 + 1] - self.P[self.i0]), self.kin_path, smooth_window(self.lim["rope"]))
        self.st, self.tp, self.T, self.w, self.porg = ST_ROUTE, 0.0, self.mo.T, self.mo.v_peak, self.P[self.i0].copy()

    def step(self, t, armed, body_pos, cmd):
        lim = self.lim
        k = max(lim["k_ts"], 0.1)
        self.h_min = lim["rope"] + ROPE_CLEAR
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        self.t_prev = t
        if not 0 < dt <= 0.2:
            dt = 0.0
        km = float(cmd[11])
        if not K_MEAS_MIN <= km <= K_MEAS_MAX:
            km = k
        self.kf = km if self.kf is None else self.kf + (km - self.kf) * min(dt / K_MEAS_TAU_S, 1.0)
        dtp = dt * self.kf                      # PX4 seconds that really pass; k_ts only scales the outputs (the SMC divides by the same k_ts)
        c = np.asarray(cmd[:N_CMD], dtype=float)
        if not np.all(np.isfinite(c)):
            c = np.zeros(N_CMD)
        if c[0] != self.last_seq:
            self.last_seq, self.t_seq, self.link_seen = c[0], t, True
        link = self.link_seen and (t - self.t_seq) < LINK_TIMEOUT_S
        kin = self.kin = kinematics(c, lim)
        body_pos = np.asarray(body_pos, dtype=float)
        if not armed:
            self.st, self.t_arm, self.pend, self.last_id, self.reject, self.yaw, self.yaw_w = ST_DISARMED, -1.0, 0, 0.0, 0, 0.0, 0.0
            self.v = self.a = np.zeros(3)
            s = np.zeros(N_STATE)
            s[2], s[10], s[11], s[12], s[17], s[20] = link, body_pos[2], lim["rope"], self.h_min, t, k
            s[24:29], s[29], s[39] = kin, A_FRACTION * lim["a_max"], CHART_VERSION
            return np.zeros(3), np.zeros(3), np.zeros(3), 0.0, self.stop, s
        if self.t_arm < 0:
            self.t_arm, self.stop, self.st, self.reject, self.pend = t, False, ST_TAKEOFF, 0, 0
            self.z0, self.xy0, self.p = body_pos[2], body_pos[:2].copy(), body_pos.copy()
            self.v = self.a = np.zeros(3)
            h = c[6] if link and c[1] == MODE_TAKEOFF and c[6] > 0 else H_DEFAULT
            self.h_to = clip(max(h, lim["rope"] + TAKEOFF_CLEAR), 0.0, H_MAX)
            self.last_id, self.T, self.porg = c[2], T_TAKEOFF * max(1.0, self.h_to / H_REF), self.p.copy()
        moving = np.linalg.norm(self.v) > 0.02 or np.linalg.norm(self.a) > 0.02
        if link and self.st != ST_TAKEOFF and c[2] != self.last_id:
            self.last_id, self.reject, self.pc, self.pend = c[2], 0, c.copy(), 0
            m = int(c[1])
            if m in (MODE_HOLD, MODE_ROUTE, MODE_TRAJ, MODE_LAND):
                self.pend = 0 if m == MODE_HOLD else m
                self._brake() if moving else setattr(self, "st", ST_HOLD)
            elif m == MODE_STICKS:
                self.st, self.tp, self.T = ST_STICKS, 0.0, 0.0
            elif m != MODE_TAKEOFF:
                self.reject = 2
        if self.link_seen and not link and self.st in (ST_ROUTE, ST_TRAJ):
            self.pend = 0
            self._brake()
        if self.st == ST_HOLD and self.pend:
            m, self.pend, q = self.pend, 0, self.pc
            self.kin_path = kinematics(q, lim)
            if m == MODE_ROUTE:
                n = int(clip(round(q[I_NWP]), 0, WP_MAX))
                self.reject, P = route_points(q[I_WP:I_WP + 3 * n].reshape(-1, 3), self.p, self.z0, self.xy0, self.h_min)
                if not self.reject:
                    self.P, self.i0 = P, 0
                    self._start_leg()
            elif m == MODE_TRAJ:
                self.reject, mo = plan_shape(q[3], q[4], q[5], q[6], q[9], q[10], self.p, self.z0, self.xy0, self.kin_path, lim["rope"])
                if not self.reject:
                    self.mo, self.w, self.T, self.tp, self.st, self.porg = mo, mo.v_peak, mo.T, 0.0, ST_TRAJ, self.p.copy()
            else:
                self.st, self.tp, self.z_from, self.porg = ST_LAND, 0.0, self.p[2], self.p.copy()
                self.T = T_TAKEOFF * max(1.0, (self.z0 - self.z_from) / H_REF)
        own, zv, za, prog, wc, turning = False, 0.0, 0.0, 0.0, 0.0, 0
        if self.st == ST_TAKEOFF:
            u = prog = min((t - self.t_arm) / self.T, 1.0)
            self.p = np.array([self.p[0], self.p[1], self.z0 - self.h_to * (3 * u**2 - 2 * u**3)])
            if u < 1:
                own, zv, za = True, -self.h_to * (6 * u - 6 * u**2) / self.T, -self.h_to * (6 - 12 * u) / self.T**2
            else:
                self.st = ST_HOLD
            self.v = self.a = np.zeros(3)
        elif self.st == ST_HOLD:
            self.v = self.a = np.zeros(3)
        elif self.st == ST_BRAKE:
            self.tp += dtp
            prog = min(self.tp / self.T, 1.0)
            T, vb, ab = self.Tb, self.vb, self.ab
            u = np.minimum(self.tp / T, 1.0)
            self.p = self.pb + T * (vb * (u - u**3 + 0.5 * u**4) + ab * T * (0.5 * u**2 - 2 * u**3 / 3 + 0.25 * u**4))
            self.v = vb * (1 - 3 * u**2 + 2 * u**3) + ab * T * (u - 2 * u**2 + u**3)
            self.a = vb * (-6 * u + 6 * u**2) / T + ab * (1 - 4 * u + 3 * u**2)
            if self.tp >= self.T:
                self.v, self.a, self.st = np.zeros(3), np.zeros(3), ST_HOLD
        elif self.st in (ST_ROUTE, ST_TRAJ):
            ok = True
            if self.pc[I_NOSE] > 0.5:                                    # nose along the path: turn first, then fly
                _, vn, an, dn = self.mo.eval_dir(min(self.tp, self.T))
                wc, ok = nose_rate(dn[0], vn[0], an[0], self.yaw, self.yaw_w, nose_limit(self.pc[I_NOSE_RATE]))
            if self.tp > 0 or ok:
                self.tp += dtp
            else:
                turning = 1
            prog = min(self.tp / self.T, 1.0)
            e, v, a = self.mo.eval(min(self.tp, self.T))
            self.p, self.v, self.a = self.porg + e[0], v[0], a[0]
            if self.st == ST_ROUTE:
                n = len(self.P) - 1
                prog = (self.i0 + (self.i1 - self.i0) * prog) / n
            if self.tp >= self.T:
                self.v, self.a = np.zeros(3), np.zeros(3)
                if self.st == ST_ROUTE and self.i1 < len(self.P) - 1:
                    self.i0 = self.i1
                    self._start_leg()
                else:
                    self.st = ST_HOLD
        elif self.st == ST_STICKS:
            vm, a_st, vz, az, jerk = kin
            vc = np.zeros(3)
            if link and c[1] == MODE_STICKS:
                cy, sy = math.cos(self.yaw), math.sin(self.yaw)
                vc = np.array([cy * c[4] - sy * c[5], sy * c[4] + cy * c[5], -c[6]])
                n = math.hypot(vc[0], vc[1])
                if n > vm:
                    vc[:2] *= vm / n
                vc[2] = clip(vc[2], -vz, vz)
            h = self.z0 - self.p[2]
            vc[2] = min(vc[2], edge_speed(az, h - self.h_min))
            vc[2] = max(vc[2], -edge_speed(az, H_MAX - h))
            r = self.p[:2] - self.xy0
            nr = float(np.linalg.norm(r))
            if nr > 1:
                vo, vo_max = float(r @ vc[:2]) / nr, edge_speed(a_st, FENCE_R - nr)
                if vo > vo_max:
                    vc[:2] -= (vo - vo_max) * r / nr
            ar = STICK_KV * (vc - self.v)
            na = math.hypot(ar[0], ar[1])
            if na > a_st:
                ar[:2] *= a_st / na
            ar[2] = clip(ar[2], -az, az)
            self.a = self.a + np.clip((ar - self.a) / STICK_TAU, -jerk, jerk) * dtp
            self.p = self.p + self.v * dtp + 0.5 * self.a * dtp**2
            self.v = self.v + self.a * dtp
            if np.linalg.norm(vc) < 1e-6 and np.linalg.norm(self.v) < 0.01 and np.linalg.norm(self.a) < 0.03:
                self.v = self.a = np.zeros(3)
        elif self.st == ST_LAND:
            self.tp += dt
            u = prog = min(self.tp / self.T, 1.0)
            h0 = self.z0 - self.z_from
            self.p = np.array([self.p[0], self.p[1], self.z_from + h0 * (3 * u**2 - 2 * u**3)])
            own, zv, za = True, h0 * (6 * u - 6 * u**2) / self.T, h0 * (6 - 12 * u) / self.T**2
            self.v, self.a = np.array([0, 0, zv / k]), np.array([0, 0, za / k**2])
            if (np.isfinite(body_pos[2]) and self.z0 - body_pos[2] <= self.h_min) or u >= 1:
                self.stop = True
        if self.st == ST_STICKS and link and c[1] == MODE_STICKS:
            wc = clip(c[7], -YAW_RATE_MAX, YAW_RATE_MAX)
        self.yaw_w = yaw_step(self.yaw_w, wc, dtp)
        self.yaw += self.yaw_w * dtp            # not wrapped: the model differentiates it, the SMC wraps the error
        vel = np.array([self.v[0] * k, self.v[1] * k, zv if own else self.v[2]])
        acc = np.array([self.a[0] * k * k, self.a[1] * k * k, za if own else self.a[2]])
        s = np.zeros(N_STATE)
        s[:24] = [self.st, self.last_id, link, self.reject, *self.p, self.v[0], self.v[1], vel[2], self.z0, lim["rope"], self.h_min, prog, self.T,
                  self.w, self.pend, t, *self.xy0, k, *self.porg]
        s[24:29], s[29], s[30], s[31], s[32], s[33] = kin, A_FRACTION * lim["a_max"], self.yaw, self.yaw_w, self.i1, len(self.P) - 1
        s[I_TURNING], s[39] = turning, CHART_VERSION
        return self.p.copy(), vel, acc, self.yaw, self.stop, s


# ---------------------------------------------------------------------------------------------------------
# preview for the app (the same functions as the engine)
# ---------------------------------------------------------------------------------------------------------
def preview_route(wps, p, z0, xy0, kin, rope, straight=False, nose=None, n_draw=160):
    """dict(reject, points, length, time, v_peak, stops, P) of a route that starts at rest at p.
    straight: the drone flies one line after the other and rests at every corner; the app then sends every point of P as a route of its own.
    nose = (yaw, turning speed) when the nose follows the path: the turns before every leg are added to the time."""
    rej, P = route_points(wps, p, z0, xy0, rope + ROPE_CLEAR)
    if rej:
        return dict(reject=rej)
    if straight:
        P = corners(P)
    i, pts, S, T, v, stops = 0, [], 0.0, 0.0, 0.0, []
    while i < len(P) - 1:
        j = i + 1 if straight else leg_end(P, i)
        mo = Motion(Leg(P[i:j + 1] - P[i]), kin, smooth_window(rope))
        pts.append(P[i] + mo.geo.eval(np.linspace(0, mo.q[-1], n_draw))[0])
        if nose:
            t, _ = turn_time(mo.eval_dir(0.0)[3][0], *nose)
            T, end = T + t, mo.eval_dir(mo.T)[3][0]
            nose = (math.atan2(end[1], end[0]) if math.hypot(end[0], end[1]) > 0.2 else nose[0], nose[1])
        S, T, v, i = S + mo.S, T + mo.T, max(v, mo.v_hor), j
        if j < len(P) - 1:
            stops.append(j)
    pts = np.concatenate(pts)
    out = float(np.max(np.hypot(pts[:, 0] - xy0[0], pts[:, 1] - xy0[1]))) > FENCE_R
    return dict(reject=int(out), points=pts, length=S, time=T, v_peak=v, stops=stops, P=P)


def preview_shape(code, A, B, H, laps, psi, p, z0, xy0, kin, rope, nose=None, n_draw=240):
    rej, mo = plan_shape(code, A, B, H, laps, psi, p, z0, xy0, kin, rope)
    if rej:
        return dict(reject=rej)
    q = np.linspace(0, mo.q[-1] if code == 4 else 2 * math.pi, n_draw * (int(laps) if code == 4 else 1))
    pts = np.asarray(p) + mo.geo.eval(q)[0]
    h = z0 - pts[:, 2]
    turn = turn_time(mo.eval_dir(0.0)[3][0], *nose)[0] if nose else 0.0
    return dict(reject=0, points=pts, length=mo.S, time=mo.T + turn, v_peak=mo.v_hor, v_mean=mo.S / mo.T, h=(float(h.min()), float(h.max())))
