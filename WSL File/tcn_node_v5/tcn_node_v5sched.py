#!/usr/bin/env python3
"""
tcn_node_v5sched.py  -  the V4 scheduled node (tcn_node_v4sched.py, unchanged) running the V5 bundle with the physics-consistency loss
(train_tcn_v5.py, W_PHYS 0.5, checkpoint Training/checkpoints_v5, model code 14).

V5 = V4 architecture and 21-channel layout (same streaming ONNX inputs / outputs, same stem dual_rate_tcn_v4_streaming), retrained on Collect V5
(flown attitude gains lambda 70.2, hook offsets up to +-0.10 m). Only the default deploy folder changes; the altitude / vertical-acceleration output
schedule (boost gain 0.9 until the payload is free and the motion is quiet, then 0.5), the hold / fade-in, the safety envelope and the topics are those
of tcn_node_v4sched.py / tcn_node_v4.py, so the Simulink model needs no change (tcn_gain_max = 0.9 as for code 10).

Needs tcn_node_v4sched.py, tcn_node_v4.py, tcn_node_v3.py and tcn_deploy_v5/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle is NOT modified.
"""
from pathlib import Path

import tcn_node_v4 as v4
import tcn_node_v4sched as sched

# ============================== PARAMETERS ==============================
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v5"
BANNER_TAG = "tcn_node_v5sched"
# ========================================================================


def main() -> None:
    v4.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR      # tcn_node_v4.main() copies this module global into tcn_node_v3 at call time
    v4.BANNER_TAG = BANNER_TAG
    sched.BANNER_TAG = BANNER_TAG
    sched.main()


if __name__ == "__main__":
    main()
