#!/usr/bin/env python3
"""
tcn_node_v3a.py  -  the V3 node (tcn_node_v3.py, unchanged) running the v3a bundle.

v3a = the V3 recipe (train_tcn_v3.py, 21 inputs: drag-corrected T_psi + v_psi, no input mask, sigma head) retrained on
Dataset_Simulink_Auto_V3 (V1 + V2 merged, norm_dataset_v3a). Only the default deploy folder differs from tcn_node_v3.py:
<this file>/tcn_deploy_v3a. Topics, message layouts (18 floats in, 10 floats out), /simulink/vel subscription, gate (--no_gate),
safety envelope and node name are those of tcn_node_v3.py.

Needs tcn_node_v3.py in the same folder. Bundle: claude_tool/export_tcn_deploy_config_v3.py --ckpt_dir Training/checkpoints_v3a
--stats Training/norm_dataset_v3a/norm_stats.json --out_dir tcn_deploy_v3a, copied next to this file in WSL.
"""
import json
from pathlib import Path

import tcn_node_v3 as base

DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v3a"
BANNER_TAG = "tcn_node_v3a"


def main() -> None:
    base.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR          # parse_args reads the module global at call time
    args = base.parse_args()
    cfg = json.loads((Path(args.deploy_dir) / "tcn_deploy_config.json").read_text(encoding="utf-8"))
    print(f"[{BANNER_TAG}] deploy_dir={args.deploy_dir} | checkpoint={cfg.get('source_checkpoint')} | epoch={cfg.get('checkpoint_epoch')}",
          flush=True)
    base.run_node(args)


if __name__ == "__main__":
    main()
