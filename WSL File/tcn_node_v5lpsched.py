#!/usr/bin/env python3
"""
tcn_node_v5lpsched.py  -  the V5 scheduled node (tcn_node_v5sched.py, model code 14) with a LOW-PASS on the compensation after the take-off
(model code 16, hypothesis H-LP of campaign E18).

Why (evidence, none of it closed-loop-proven): in five independent flight campaigns the swing in the 0.2-1 Hz payload band grows with the DYNAMIC
part of the compensation, not with its static part:
  E1  / E3-S3  concentric flights, tau_c about 0 on average: true swing +15..+31 % with the AI on;
  E4          tcn_v3a (dynamic part of tau_c 2-3 x larger): band swing 3.9 deg vs 1.7-2.6;
  E11         tcn_v4 gain 0.9: band swing 4.4 deg vs 1.9 at gain 0.5;
  E15 / E16   concentric, lambda 52: band swing 1.43 vs 1.16 deg with the AI on (tau_c RMS 0.012 N.m: dynamic part only);
  E17         +0.14 m, L 2 m: V5 (10 % more static compensation, 2 x the 0.2-1 Hz content of tau_c) 3.9 deg vs V4 1.9 deg.
The hook moment itself is static: with the SMC attitude integral the steady error is already 0.4 deg, so what the TCN has to deliver in steady flight
is the DC part. Open-loop replay (E17) shows that the model output follows the swing in phase with a gain of -0.6 N.m/rad in the payload band for V4 and V5
alike, i.e. it reproduces the l_z * T_y term of the hook torque, which the SMC could handle by itself.

Change: while the scheduler is in the BOOST phase (take-off, payload not yet free and moving, tcn_node_v4sched.py) the output is passed unchanged
(the take-off pulse needs the speed). From the moment the boost ends the scaled output is passed through a first-order low-pass with time constant
LP_TAU_S [node time = Simulink seconds, one tick = 8 ms]; the filter state starts at the current output (no step) and tracks the output again as soon as
the scheduler re-enters the boost phase (take-off-like vertical manoeuvre). Delay of the static part: LP_TAU_S; payload mode at L = 2 m about 0.27 Hz
(Simulink time) is attenuated to 1 / sqrt(1 + (2 pi f tau)^2) = 0.28 for tau = 2 s.

Everything else (topics, layout, schedule, hold / fade-in, safety envelope, bundle tcn_deploy_v5) is tcn_node_v5sched.py / tcn_node_v4sched.py, so the
Simulink model needs no change (tcn_gain_max = 0.9, ramp 1 s, as for code 14). Needs tcn_node_v5sched.py, tcn_node_v4sched.py, tcn_node_v4.py,
tcn_node_v3.py and tcn_deploy_v5/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle is NOT modified.
"""
from typing import Optional

import numpy as np

import tcn_node_v4 as v4
import tcn_node_v4sched as sched
import tcn_node_v5sched as v5

# ============================== PARAMETERS ==============================
LP_TAU_S = 2.0                      # [s, node time] time constant of the low-pass applied after the boost phase
BANNER_TAG = "tcn_node_v5lpsched"
# ========================================================================


class LowPassScheduledCore(sched.ScheduledCore):
    """ScheduledCore whose scaled output is low-passed while the scheduler is out of the boost phase."""

    def reset(self) -> None:                          # also called by TcnStreamCoreV3.__init__
        super().reset()
        self.lp_state: Optional[np.ndarray] = None
        self.lp_active = False

    def step(self, m: np.ndarray, vel_ned: np.ndarray, now: Optional[float] = None):
        out = super().step(m, vel_ned, now)
        y = np.asarray(out["tau"], dtype=np.float64)
        boost = self.sched.boost
        if boost or self.lp_state is None:
            self.lp_state = y.copy()                  # track the unfiltered output (and start from it when the boost ends)
            if self.lp_active:
                self.lp_active = False
                print(f"[{BANNER_TAG}] low-pass released (boost phase)", flush=True)
            return out
        if not self.lp_active:
            self.lp_active = True
            print(f"[{BANNER_TAG}] low-pass engaged: tau={LP_TAU_S} s, state={self.lp_state[:2]}", flush=True)
        a = self.dt_nom / (LP_TAU_S + self.dt_nom)
        self.lp_state = self.lp_state + a * (y - self.lp_state)
        out["tau"] = self.lp_state.astype(out["tau"].dtype, copy=False)
        return out


def main() -> None:
    v5.BANNER_TAG = BANNER_TAG
    sched.ScheduledCore = LowPassScheduledCore       # sched.main() looks the class up at call time
    v5.main()
    # (v5.main() prints its own banner; the low-pass parameters are in the engage message above)


if __name__ == "__main__":
    print(f"[{BANNER_TAG}] low-pass after the boost phase: tau {LP_TAU_S} s (bundle tcn_deploy_v5)", flush=True)
    main()
