"""gcs_link.py  -  the two data sources of the app: UdpLink (real flight, through gcs_gateway.py in WSL) and DemoLink (simple simulation inside the app)."""
import json
import math
import socket
import time

import numpy as np

import gcs_core as core

# ============================== PARAMETERS ==============================
GATEWAY_HOST, GATEWAY_PORT = "127.0.0.1", 14650
RX_BYTES = 65535
DIGITS = 5                              # decimals of the numbers sent to the gateway
DEMO_DT_S = 0.02                        # step of the demo in Simulink seconds
DEMO_SPEED = 1.0                        # 2 = the demo runs twice as fast as real time
DEMO_LAG_S = 0.35                       # the demo drone follows the set-point with this lag [PX4 s]
DEMO_SWING_DAMP = 0.35                  # [1/s]
DEMO_TCN_SHARE = 0.55                   # share of the hook torque drawn as "TCN" in the demo
DEMO_NOISE_RAD = 0.004
TAU_XY_MAX = 2 * 1.52e-05 * 1000.0**2 * 0.174     # tau_xy_max of InitParam_v2.m [N.m], converts /simulink/torque_cmd to N.m
G = 9.81
# ========================================================================


class UdpLink:
    demo = False

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sock.bind(("127.0.0.1", 0))

    def _tx(self, obj):
        try:
            self.sock.sendto(json.dumps(obj).encode(), (GATEWAY_HOST, GATEWAY_PORT))
        except OSError:
            pass                                       # gateway not running yet

    def send(self, cmd):
        self._tx({"cmd": [round(float(x), DIGITS) for x in cmd]})

    def hello(self):
        self._tx({"hello": 1})

    def arm(self, n):
        for _ in range(3):                             # same request number: executed once by the gateway
            self._tx({"arm": n})

    def poll(self):
        """Newest telemetry packet or None."""
        last = None
        for _ in range(200):
            try:
                last = self.sock.recv(RX_BYTES)
            except BlockingIOError:
                break
            except OSError:                            # Windows reports 'port unreachable' of an earlier send here
                continue
        try:
            return None if last is None else json.loads(last)
        except ValueError:
            return None

    def close(self):
        self.sock.close()


class DemoLink:
    """Same interface, no PX4 and no Simulink: the Python twin of the trajectory block + a first-order drone + a pendulum. For learning the app only."""
    demo = True

    def __init__(self, settings):
        self.set = settings                            # values of gcs_config: L, mp, lx, ly, a_xy, a_z, stick_acc
        self.rng = np.random.default_rng(1)
        self.arm_info = {"n": 0, "text": ""}
        self.wall = time.monotonic()
        self.reset()

    def reset(self):
        s = self.set
        self.lim = dict(core.DEFAULT_LIM, rope=s["L"], a_max=max(3.0, max(s["a_xy"], s["stick_acc"]) / core.A_FRACTION), az_max=max(3.0, s["a_z"] / core.A_FRACTION))
        self.L, self.mp, self.hook, self.yaw, self.dyaw = s["L"], s["mp"], (s["lx"], s["ly"]), 0.0, 0.0
        self.eng = core.TrajectoryEngine(self.lim)
        self.t, self.armed, self.cmd = 0.0, False, np.zeros(core.N_CMD)
        self.pos, self.vel, self.acc = np.zeros(3), np.zeros(3), np.zeros(3)
        self.sw, self.dsw = np.zeros(2), np.zeros(2)          # payload displacement angle towards north / east [rad]
        self.share, self.state = 0.0, np.zeros(core.N_STATE)

    def send(self, cmd):
        self.cmd = np.asarray(cmd, dtype=float)

    def hello(self):
        pass

    def arm(self, n):
        if n != self.arm_info["n"]:
            if not self.armed:
                self.reset_keep_cmd()
            self.arm_info = {"n": n, "text": "ARMED"}

    def reset_keep_cmd(self):
        c = self.cmd
        self.reset()
        self.cmd, self.armed = c, True

    def _step(self):
        self.t += DEMO_DT_S
        if not self.armed and self.L != self.set["L"]:
            self.reset()
        p, v, a, yaw, stop, self.state = self.eng.step(self.t, self.armed, self.pos, self.cmd)
        k, L = self.lim["k_ts"], self.lim["rope"]
        dt = DEMO_DT_S * k
        if self.armed:
            v_sp = self.eng.v if self.eng.st not in (core.ST_TAKEOFF, core.ST_LAND) else np.array([0, 0, v[2] / k])
            w = 2.0 / DEMO_LAG_S
            acc = w * w * (p - self.pos) + 2 * w * (v_sp - self.vel)
            acc = np.clip(acc, -5, 5)
            self.acc += (acc - self.acc) * min(1, dt / 0.06)
            self.vel += self.acc * dt
            self.pos += self.vel * dt
            self.dyaw += (9.0 * (yaw - self.yaw) - 6.0 * self.dyaw) * dt
            self.yaw += self.dyaw * dt
            free = self.eng.z0 - self.pos[2] > L
            if free:
                dd = -(G * np.sin(self.sw) + self.acc[:2] * np.cos(self.sw)) / L - DEMO_SWING_DAMP * self.dsw
                self.dsw += dd * dt
                self.sw += self.dsw * dt
                self.share = min(1.0, self.share + dt / 2)
            if stop:
                self.armed = False
                self.reset()

    def poll(self):
        now = time.monotonic()
        step = DEMO_DT_S * self.lim["k_ts"] / DEMO_SPEED                  # real seconds of one step
        self.wall = max(self.wall, now - 0.5)
        n = int((now - self.wall) / step)
        if n < 1:
            return None
        self.wall += n * step
        for _ in range(n):
            self._step()
        L = self.lim["rope"]
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        to_heading = np.array([[cy, sy], [-sy, cy]])
        ah, e, dsw = to_heading @ self.acc[:2], to_heading @ np.sin(self.sw), to_heading @ self.dsw
        roll, pitch = math.atan2(ah[1], G), math.atan2(-ah[0], G)
        beta, alpha = math.asin(e[0]), -math.asin(e[1])                       # e = [cos a sin b, -sin a, cos a cos b]
        nz = self.rng.normal(0, DEMO_NOISE_RAD, 4)
        R = np.asarray([[math.cos(pitch), math.sin(pitch) * math.sin(roll), math.sin(pitch) * math.cos(roll)], [0, math.cos(roll), -math.sin(roll)],
                        [-math.sin(pitch), math.cos(pitch) * math.sin(roll), math.cos(pitch) * math.cos(roll)]])
        eb = R.T @ np.array([math.cos(alpha) * math.sin(beta), -math.sin(alpha), math.cos(alpha) * math.cos(beta)])
        joint = [math.atan2(-eb[1], eb[2]), math.asin(max(-1, min(1, eb[0]))), 0.0, 0.0]
        f = self.mp * G * self.share
        tot = np.array([-self.hook[1] * f, self.hook[0] * f]) + self.rng.normal(0, 0.004, 2)
        smc = tot * (1 - DEMO_TCN_SHARE)
        tcn_in = [0.0] * 18
        tcn_in[12], tcn_in[13], tcn_in[17] = smc[0], smc[1], L
        data = {"pos": list(self.pos), "vel": list(self.vel), "att": [roll, pitch, math.atan2(math.sin(self.yaw), math.cos(self.yaw))], "armed": [float(self.armed)], "joint": joint,
                "tcn_out": [self.t, 0, 0, alpha + nz[0], beta + nz[1], -dsw[1], dsw[0], 0, 0, float(self.armed)], "tcn_in": tcn_in,
                "torque": [tot[0] / TAU_XY_MAX, tot[1] / TAU_XY_MAX, 0.0], "state": list(self.state)}
        if self.share > 0:
            data["hook"] = [self.hook[0] + nz[2] * 0.3, self.hook[1] + nz[3] * 0.3, 0.65, 0.65]
        data = {k: [float(x) for x in v] for k, v in data.items()}
        return {"t": now, "data": data, "age": {k: 0.0 for k in data}, "arm": self.arm_info}

    def close(self):
        pass
