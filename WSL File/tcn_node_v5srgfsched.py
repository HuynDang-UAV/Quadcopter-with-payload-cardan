#!/usr/bin/env python3
"""
tcn_node_v5srgfsched.py  -  model code 20: code 19 (tcn_node_v5srgsched.py) PLUS a short low-pass on the output DURING the boost phase.

Why (logs 2026-12-20..27, lambda 70.2): with the TCN on, 18 of 47 flights (mp 0.8, L 1-2 m) shake at 7-9 Hz from the payload release until the boost phase ends.
In that phase codes 17-19 publish the unfiltered output, which follows the fast part of the measured torque and adds phase lag to the stiff SMC attitude loop.
Offline replay of 6 shaking flights: 0.2 s cuts the 5+ Hz output by about 87 % and leaves the 2-6 s compensation unchanged; 0.05 s does NOT help (lag without
enough attenuation).  Hypothesis H-BLP, to be tested in flight: no sustained shaking, take-off error not worse than code 19.

Simulink: unchanged, tcn_gain_max = 0.9, ramp 1 s, tcn_sign_xy = [-1 1] (InitParam_v2.m code 20).  Needs tcn_node_v5ssched.py and its dependencies.
"""
import tcn_node_v5ssched as s

# ============================== PARAMETERS ==============================
BOOST_LP_TAU_S = 0.2           # [s, node time] low-pass time constant during the boost phase
BANNER_TAG = "tcn_node_v5srgfsched"
# ========================================================================


if __name__ == "__main__":
    s.RECONSTRUCT_TAU = True
    s.ENVELOPE = True
    s.BOOST_LP_TAU_S = BOOST_LP_TAU_S
    s.BANNER_TAG = BANNER_TAG
    s.main()
