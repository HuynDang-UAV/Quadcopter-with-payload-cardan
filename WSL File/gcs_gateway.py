#!/usr/bin/env python3
"""
gcs_gateway.py  -  link between the ground-station app (Windows, UDP) and the ROS 2 topics of the flight model (WSL).

    app  --UDP-->  gcs_gateway  --/simulink/gcs_cmd-->    Simulink block "GCS Trajectory"
    app  <--UDP--  gcs_gateway  <--/simulink/*, /joint_states--  bridge, Simulink, TCN node

Started and stopped by tcn_run_callback('init', 'gcs') / tcn_run_callback('stop'). Location in WSL: ~/Tcn_px4_ws/gcs_gateway.py. Log: /tmp/tcn_env/gcs_gateway.log
It never computes set-points or torques; it only adds the measured time ratio (element 12, see TimeRatio) to the commands of the app. A command is forwarded only when a packet of the app arrives, so closing the app stops the heartbeat and the
Simulink block holds the position. ARM runs `px4-commander arm`, the same command as arming by hand.

UDP packets (JSON, one object per datagram)
    app -> gateway   {"cmd": [80 numbers]}   layout of /simulink/gcs_cmd, see Ground_Station/Library/gcs_core.py
                     {"arm": n}              n = request number; repeated packets with the same n are executed once
                     {"hello": 1}            keep-alive without a command
    gateway -> app   {"data": {name: [numbers]}, "age": {name: s}, "arm": {"n": n, "text": "..."}, "t": s,
                      "diag": {"torque_pubs": n, "state_pubs": n, "bad_torque": n, "bad_cmd": n, "px4_start": epoch s or 0}}
"""
import argparse
import json
import math
import socket
import subprocess
import threading
import time
from collections import deque

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray

# ============================== PARAMETERS ==============================
UDP_HOST = "127.0.0.1"
UDP_PORT = 14650                 # app -> gateway (telemetry goes back to the sender's port)
AUX_PORT = 14652                 # TCN node (code 21 with --aux_udp) -> gateway: hook-offset estimate
TELEMETRY_HZ = 30.0
APP_TIMEOUT_S = 5.0              # no packet from the app for this long -> stop sending telemetry to it
CMD_TOPIC = "/simulink/gcs_cmd"
N_CMD = 80                       # length of a command of the app (N_CMD of gcs_core.py); a longer or shorter one is dropped and reported
RX_BYTES = 16384
TIME_TOPIC = "/simulink/px4_time"  # [px4_t, wall_t] from px4_matlab_bridge.py
K_CMD_INDEX = 11                 # element 12 of gcs_cmd: measured PX4 seconds per Simulink second (0 = unknown, the block then uses k_ts)
SIM_TIME_INDEX = 17              # element 18 of gcs_state: Simulink time
K_WINDOW_S, K_WINDOW_MIN_S = 1.0, 0.5   # PX4 seconds used for one estimate
K_STALE_S = 0.5                  # no new time stamp for this long -> unknown
K_MIN, K_MAX = 0.5, 4.0          # estimates outside are not used
ARRAY_TOPICS = {                 # name in the packet: (topic, number of elements sent)
    "pos": ("/simulink/pos", 3), "vel": ("/simulink/vel", 3), "att": ("/simulink/att", 3),
    "tcn_out": ("/simulink/tcn_out", 10), "tcn_in": ("/simulink/tcn_in", 18), "torque": ("/simulink/torque_cmd", 3),
    "state": ("/simulink/gcs_state", 40),
}
ARMED_TOPIC = "/simulink/armed"
TORQUE_TOPIC, STATE_TOPIC = "/simulink/torque_cmd", "/simulink/gcs_state"
TORQUE_LIMIT = 1.001             # /simulink/torque_cmd is normalised to [-1, 1]; more = another block publishes on this topic
JOINT_TOPIC = "/joint_states"
PX4_BIN = "$HOME/PX4-Autopilot/build/px4_sitl_default/bin"
PX4_ROOTFS = "$HOME/PX4-Autopilot/build/px4_sitl_default/rootfs"
ARM_TIMEOUT_S = 15.0
PX4_CHECK_S = 3.0                # how often the start time of the PX4 process is read (the app compares it with the last change of model.sdf)
PX4_AGE_CMD = ["ps", "-C", "px4", "-o", "etimes="]
ARM_SCRIPT = f"""
if ! pgrep -f 'bin/px4([[:space:]]|$)' > /dev/null; then echo "PX4 is not running"; exit 1; fi
cd "{PX4_ROOTFS}" 2>/dev/null
timeout 5 "{PX4_BIN}/px4-commander" arm 2>&1 | tail -n 3
sleep 0.5
timeout 3 "{PX4_BIN}/px4-listener" vehicle_status -n 1 2>/dev/null | grep -Eq 'arming_state:[[:space:]]*2([^0-9]|$)' && echo ARMED || echo NOT_ARMED
"""
# ========================================================================


class TimeRatio:
    """PX4 seconds that pass during one Simulink second, over the last K_WINDOW_S. Simulink is slower than PX4 and its speed changes from flight to
    flight; the trajectory block needs the true value, otherwise the path runs faster or slower than its own speed feed-forward says."""

    def __init__(self):
        self.q, self.px4, self.recv = deque(), None, -1e9

    def on_px4(self, px4_t, now):
        self.px4, self.recv = px4_t, now

    def on_sim(self, t_sim, now):
        if self.px4 is None or now - self.recv > K_STALE_S:
            self.q.clear()
            return
        px4 = self.px4 + (now - self.recv)
        if self.q and (t_sim < self.q[-1][0] or px4 < self.q[-1][1]):      # new simulation or PX4 restarted
            self.q.clear()
        self.q.append((t_sim, px4, now))
        while len(self.q) > 2 and px4 - self.q[1][1] >= K_WINDOW_S:
            self.q.popleft()

    def value(self, now):
        if len(self.q) < 2 or now - self.q[-1][2] > K_STALE_S:
            return 0.0
        dt, dp = self.q[-1][0] - self.q[0][0], self.q[-1][1] - self.q[0][1]
        k = dp / dt if dt > 1e-6 and dp >= K_WINDOW_MIN_S else 0.0
        return k if K_MIN <= k <= K_MAX else 0.0


class Gateway(Node):
    def __init__(self, port: int, aux_port: int):
        super().__init__("gcs_gateway")
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=1)
        rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.data, self.stamp = {}, {}
        self.app, self.app_stamp = None, -1e9
        self.arm_n, self.arm_info = 0, {"n": 0, "text": ""}
        self.n_cmd, self.closing = 0, False
        self.ratio = TimeRatio()
        self.n_bad_torque = self.n_bad_cmd = 0
        self.px4_start = 0.0
        self.diag = {"torque_pubs": 0, "state_pubs": 0, "bad_torque": 0, "bad_cmd": 0, "px4_start": 0.0}
        self.pub = self.create_publisher(Float64MultiArray, CMD_TOPIC, rel)
        for name, (topic, n) in ARRAY_TOPICS.items():
            self.create_subscription(Float64MultiArray, topic, lambda m, name=name, n=n: self.put(name, m.data[:n]), be)
        self.create_subscription(Bool, ARMED_TOPIC, lambda m: self.put("armed", [float(m.data)]), be)
        self.create_subscription(JointState, JOINT_TOPIC, self.on_joint, be)
        self.create_subscription(Float64MultiArray, TIME_TOPIC, self.on_time, be)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((UDP_HOST, port))
        self.aux = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.aux.bind((UDP_HOST, aux_port))
        threading.Thread(target=self.rx_loop, daemon=True).start()
        threading.Thread(target=self.aux_loop, daemon=True).start()
        threading.Thread(target=self.px4_loop, daemon=True).start()
        self.create_timer(1.0 / TELEMETRY_HZ, self.send_telemetry)
        self.create_timer(5.0, self.report)
        self.create_timer(1.0, self.check_wiring)
        self.get_logger().info(f"gcs_gateway up | app UDP {UDP_HOST}:{port} | aux UDP {aux_port} | {CMD_TOPIC}")

    def put(self, name, values):
        v = [float(x) for x in values]
        if name == "torque" and any(not abs(x) <= TORQUE_LIMIT for x in v):
            self.n_bad_torque += 1                            # never shown as a torque
            return
        if v and all(math.isfinite(x) for x in v):
            self.data[name], self.stamp[name] = v, time.monotonic()
            if name == "state" and len(v) > SIM_TIME_INDEX:
                self.ratio.on_sim(v[SIM_TIME_INDEX], self.stamp[name])

    def on_time(self, m):
        if len(m.data) >= 1 and math.isfinite(m.data[0]):
            self.ratio.on_px4(float(m.data[0]), time.monotonic())

    def on_joint(self, m):
        if len(m.position) < 2:
            return
        a = m.position[0] + math.pi / 2                       # same conversion as the model (SUBCRIBER TOPIC / Subsystem12)
        v = m.velocity if len(m.velocity) >= 2 else (0.0, 0.0)
        self.put("joint", [math.atan2(math.sin(a), math.cos(a)), -m.position[1], v[0], -v[1]])

    def rx_loop(self):
        while rclpy.ok() and not self.closing:
            try:
                raw, addr = self.sock.recvfrom(RX_BYTES)
                pkt = json.loads(raw)
            except (OSError, ValueError):
                continue
            if not isinstance(pkt, dict):
                continue
            if self.app != addr:
                self.get_logger().info(f"app connected from port {addr[1]}")
            self.app, self.app_stamp = addr, time.monotonic()
            cmd = pkt.get("cmd")
            if isinstance(cmd, list) and len(cmd) != N_CMD:
                self.n_bad_cmd += 1
            if isinstance(cmd, list) and len(cmd) == N_CMD and all(isinstance(x, (int, float)) and math.isfinite(x) for x in cmd):
                msg = Float64MultiArray()
                cmd[K_CMD_INDEX] = self.ratio.value(time.monotonic())
                msg.data = [float(x) for x in cmd]
                try:
                    self.pub.publish(msg)
                except Exception:                              # the node is being closed while a packet was on its way
                    if self.closing or not rclpy.ok():
                        return
                    raise
                self.n_cmd += 1
            n = pkt.get("arm")
            if isinstance(n, int) and n != self.arm_n:
                self.arm_n = n
                threading.Thread(target=self.arm, args=(n,), daemon=True).start()

    def aux_loop(self):
        while rclpy.ok() and not self.closing:
            try:
                self.put("hook", json.loads(self.aux.recv(1024))[:4])
            except (OSError, ValueError, TypeError):
                continue

    def px4_loop(self):
        while rclpy.ok() and not self.closing:
            try:
                ages = subprocess.run(PX4_AGE_CMD, capture_output=True, text=True, timeout=2.0).stdout.split()
                self.px4_start = time.time() - max(int(x) for x in ages) if ages else 0.0
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.px4_start = 0.0
            time.sleep(PX4_CHECK_S)

    def arm(self, n):
        self.arm_info = {"n": n, "text": "RUNNING"}
        try:
            r = subprocess.run(["bash", "-c", ARM_SCRIPT], capture_output=True, text=True, timeout=ARM_TIMEOUT_S)
            text = (r.stdout + r.stderr).strip()[-400:]
        except subprocess.TimeoutExpired:
            text = "NOT_ARMED (timeout)"
        self.arm_info = {"n": n, "text": text}
        self.get_logger().info("arm request %d: %s" % (n, text.replace("\n", " | ")))

    def send_telemetry(self):
        now = time.monotonic()
        if self.app is None or now - self.app_stamp > APP_TIMEOUT_S:
            return
        data, stamp = dict(self.data), dict(self.stamp)
        pkt = {"t": now, "data": data, "age": {k: round(now - s, 3) for k, s in stamp.items()}, "arm": self.arm_info, "diag": self.diag}
        try:
            self.sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), self.app)
        except OSError:
            pass

    def check_wiring(self):
        """Number of publishers per topic: a copied Publish block that kept its old topic sends its data to PX4 as torque."""
        self.diag = {"torque_pubs": self.count_publishers(TORQUE_TOPIC), "state_pubs": self.count_publishers(STATE_TOPIC), "bad_torque": self.n_bad_torque,
                     "bad_cmd": self.n_bad_cmd, "px4_start": self.px4_start}

    def report(self):
        now = time.monotonic()
        alive = " ".join(sorted(k for k, s in list(self.stamp.items()) if now - s < 1.0)) or "none"
        self.get_logger().info(f"commands {self.n_cmd / 5.0:.0f}/s | live topics: {alive} | publishers torque_cmd {self.diag['torque_pubs']} gcs_state {self.diag['state_pubs']} | bad torque messages {self.n_bad_torque} | time ratio {self.ratio.value(now):.2f}" + (f" | commands of wrong length {self.n_bad_cmd}: app and gateway versions differ" if self.n_bad_cmd else ""))
        self.n_cmd = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=UDP_PORT)
    ap.add_argument("--aux_port", type=int, default=AUX_PORT)
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = Gateway(a.port, a.aux_port)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):    # normal end: StopFcn of the model stops the WSL processes
        pass
    finally:
        node.closing = True
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
