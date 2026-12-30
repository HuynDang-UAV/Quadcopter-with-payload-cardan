#!/usr/bin/env python3
"""
tcn_node_v5srgsched.py  -  model code 19: code 18 (tcn_node_v5srsched.py: static head r_hat x Tz, low-pass after the boost, total-torque input,
delivered gain 0.65) PLUS the plausibility envelope of tcn_node_v5ssched.py item 4 (output kept within K x the low-passed measured total torque
+ DELTA).  Evidence: E19 concentric offset-estimate jumps at hover arrival.

Simulink: unchanged, tcn_gain_max = 0.9, ramp 1 s, tcn_sign_xy = [-1 1] (InitParam_v2.m code 19).  Needs tcn_node_v5ssched.py and its dependencies.
"""
import tcn_node_v5ssched as s

# ============================== PARAMETERS ==============================
BANNER_TAG = "tcn_node_v5srgsched"
# ========================================================================


if __name__ == "__main__":
    s.RECONSTRUCT_TAU = True
    s.ENVELOPE = True
    s.BANNER_TAG = BANNER_TAG
    s.main()
