#!/usr/bin/env python3
"""
tcn_node_v5srgbsched.py  -  model code 21: code 19 (tcn_node_v5srgsched.py) PLUS
  1. a 2nd-order Butterworth low-pass on the output DURING the boost phase, instead of the 0.2 s first-order one of code 20.  Campaign E22: code 20 removed the
     7-9 Hz climb vibration but its 196 ms lag raised the take-off attitude peak at 0.14 m from 11.6 to 18.0 deg.  At 3 Hz the lag is 75 ms.
  2. a delivered gain per axis with a start value (boost phase) and an end value (steady flight), set in InitParam_v2.m and passed by tcn_run_callback.m:
     tcn_gain_start_xy, tcn_gain_end_xy, tcn_boost_lp_hz -> --gain_start_xy ROLL PITCH --gain_end_xy ROLL PITCH --boost_lp_hz HZ.
     The gain moves start -> end in RAMP_DOWN_S (6 s) once the boost phase ends and back in RAMP_UP_S (0.5 s) if the boost restarts (tcn_node_v4sched.py).

Simulink: unchanged, tcn_gain_max = 0.9 (NOT the tuning knob: the node rebuilds the applied torque with it), ramp 1 s, tcn_sign_xy = [-1 1].
Needs tcn_node_v5ssched.py and its dependencies in the same folder.

--aux_udp PORT (default 0 = off, output unchanged): also sends the hook-offset estimate [lx, ly, gain roll, gain pitch] as a UDP datagram to
127.0.0.1:PORT for the ground-station gateway (gcs_gateway.py). It is a display value only, nothing reads it back.
"""
import argparse
import json
import socket
import sys

import tcn_node_v5ssched as s

# ============================== PARAMETERS ==============================
DEFAULT_GAIN_START_XY = (0.65, 0.65)   # [-] (roll, pitch), the constant gain of codes 18-20
DEFAULT_GAIN_END_XY = (0.65, 0.65)
DEFAULT_BOOST_LP_HZ = 3.0              # [Hz] cut-off during the boost phase; 0 = no filter (code 19 behaviour)
GAIN_RANGE = (0.0, 1.2)                # accepted delivered gain
BOOST_LP_RANGE_HZ = (0.5, 20.0)        # accepted cut-off when > 0
BANNER_TAG = "tcn_node_v5srgbsched"
AUX_EVERY_N = 6                        # one datagram every N ticks (125 Hz / 6)
# ========================================================================


def send_offset_to(port: int) -> None:
    """Replaces the core class by one that reports r_hat over UDP after each step; the returned output is the untouched object of the base class."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    class ReportingCore(s.StaticScheduledCore):
        tick = 0

        def step(self, m, vel_ned, now=None):
            out = super().step(m, vel_ned, now)
            self.tick += 1
            if self.tick % AUX_EVERY_N == 0:
                try:
                    g = out.get("gain", 0.0)
                    g = [float(x) for x in g] if hasattr(g, "__len__") else [float(g)] * 2
                    sock.sendto(json.dumps([float(x) for x in out["r_hat"]] + g).encode(), ("127.0.0.1", port))
                except (OSError, KeyError, ValueError):
                    pass
            return out

    s.StaticScheduledCore = ReportingCore


def configure(argv) -> list:
    """Reads the options of this node, sets tcn_node_v5ssched, returns the remaining arguments for the base node."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--gain_start_xy", type=float, nargs=2, default=DEFAULT_GAIN_START_XY)
    ap.add_argument("--gain_end_xy", type=float, nargs=2, default=DEFAULT_GAIN_END_XY)
    ap.add_argument("--boost_lp_hz", type=float, default=DEFAULT_BOOST_LP_HZ)
    ap.add_argument("--aux_udp", type=int, default=0)
    a, rest = ap.parse_known_args(argv)
    if not all(GAIN_RANGE[0] <= g <= GAIN_RANGE[1] for g in (*a.gain_start_xy, *a.gain_end_xy)):
        raise SystemExit(f"[{BANNER_TAG}] gain outside {GAIN_RANGE}: start {a.gain_start_xy}, end {a.gain_end_xy}")
    if a.boost_lp_hz != 0.0 and not BOOST_LP_RANGE_HZ[0] <= a.boost_lp_hz <= BOOST_LP_RANGE_HZ[1]:
        raise SystemExit(f"[{BANNER_TAG}] boost_lp_hz {a.boost_lp_hz} is neither 0 nor inside {BOOST_LP_RANGE_HZ}")
    s.RECONSTRUCT_TAU = True
    s.ENVELOPE = True
    s.GAIN_START_XY, s.GAIN_END_XY = tuple(a.gain_start_xy), tuple(a.gain_end_xy)
    s.BOOST_BW_HZ = a.boost_lp_hz
    s.BANNER_TAG = BANNER_TAG
    if a.aux_udp > 0:
        send_offset_to(a.aux_udp)
    return rest


if __name__ == "__main__":
    sys.argv[1:] = configure(sys.argv[1:])
    s.main()
