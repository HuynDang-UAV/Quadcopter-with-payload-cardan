#!/usr/bin/env python3
"""
tcn_node_v5npsched.py  -  as tcn_node_v5sched.py but with the V5 bundle trained WITHOUT the physics-consistency loss
(train_tcn_v5.py, W_PHYS 0, checkpoint Training/checkpoints_v5_nophys, model code 15). Ablation partner of code 14: same data, same architecture,
same schedule, same node; only the loss differs.

Needs tcn_node_v5sched.py, tcn_node_v4sched.py, tcn_node_v4.py, tcn_node_v3.py and tcn_deploy_v5_nophys/ in the same folder (WSL ~/Tcn_px4_ws/).
"""
from pathlib import Path

import tcn_node_v5sched as v5

# ============================== PARAMETERS ==============================
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v5_nophys"
BANNER_TAG = "tcn_node_v5npsched"
# ========================================================================


def main() -> None:
    v5.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR
    v5.BANNER_TAG = BANNER_TAG
    v5.main()


if __name__ == "__main__":
    main()
