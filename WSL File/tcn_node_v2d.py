#!/usr/bin/env python3
"""
tcn_node_v2d.py  -  the V1/V2 node (tcn_node.py, unchanged) running the v2d bundle.

v2d = the v2 training recipe (train_tcn_v2.py) on the Collect V2 split (norm_dataset_v3_nodrag, 19 inputs, no drag correction,
no velocity input, no uncertainty gate). Only the default deploy folder differs from tcn_node.py: <this file>/tcn_deploy_v2d.
Topics, message layouts (18 floats in, 10 floats out), hold time, safety envelope and node name are those of tcn_node.py, so the
same Quad_Pay_SMC_Adaptive_TCN_V2.slx works unchanged.

Needs tcn_node.py in the same folder. Bundle: claude_tool/export_tcn_deploy_config.py --ckpt_dir Training/checkpoints_v2d
--stats Training/norm_dataset_v3_nodrag/norm_stats.json --out_dir tcn_deploy_v2d, copied next to this file in WSL.
"""
import json
from pathlib import Path

import tcn_node as base

DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v2d"
BANNER_TAG = "tcn_node_v2d"


def main() -> None:
    base.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR          # parse_args reads the module global at call time
    args = base.parse_args()
    cfg = json.loads((Path(args.deploy_dir) / "tcn_deploy_config.json").read_text(encoding="utf-8"))
    print(f"[{BANNER_TAG}] deploy_dir={args.deploy_dir} | checkpoint={cfg.get('source_checkpoint')} | epoch={cfg.get('checkpoint_epoch')}",
          flush=True)
    base.run_node(args)


if __name__ == "__main__":
    main()
