#!/usr/bin/env python3
"""
tcn_node_v5srsched.py  -  model code 18: tcn_node_v5ssched.py (static head + low-pass after the boost, code 17) WITH the total-torque input
reconstruction and a constant delivered gain (DELIVERED_GAIN_R of tcn_node_v5ssched.py, 0.65).  See tcn_node_v5ssched.py for the evidence.

Simulink: unchanged, tcn_gain_max = 0.9, ramp 1 s (InitParam_v2.m code 18).  Needs tcn_node_v5ssched.py and its dependencies in the same folder.
"""
import tcn_node_v5ssched as s

# ============================== PARAMETERS ==============================
BANNER_TAG = "tcn_node_v5srsched"
# ========================================================================


if __name__ == "__main__":
    s.RECONSTRUCT_TAU = True
    s.BANNER_TAG = BANNER_TAG
    s.main()
