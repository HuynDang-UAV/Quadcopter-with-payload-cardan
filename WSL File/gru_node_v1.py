#!/usr/bin/env python3
"""
gru_node_v1.py  -  the V3 node (tcn_node_v3.py, unchanged) running the GRU v1 bundle.

GRU v1 = windowed GRU baseline (train_gru_v1.py), same 21 inputs, outputs, heads and gate as TCN V3. Its ONNX is a ring-buffer graph
(state = last 621 inputs, both windows recomputed each tick) in the same streaming convention, so tcn_node_v3.py runs it without any
change: only the default deploy folder differs, <this file>/gru_deploy_v1. Topics, message layouts (18 floats in, 10 floats out),
/simulink/vel subscription, gate (--no_gate), safety envelope and node name are those of tcn_node_v3.py.

Needs tcn_node_v3.py in the same folder. Bundle: claude_tool/export_tcn_deploy_config_v3.py --ckpt_dir Training/checkpoints_gru_v1
--out_dir gru_deploy_v1, copied next to this file in WSL.
"""
import json
from pathlib import Path

import tcn_node_v3 as base

DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "gru_deploy_v1"
BANNER_TAG = "gru_node_v1"


def main() -> None:
    base.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR          # parse_args reads the module global at call time
    args = base.parse_args()
    cfg = json.loads((Path(args.deploy_dir) / "tcn_deploy_config.json").read_text(encoding="utf-8"))
    print(f"[{BANNER_TAG}] deploy_dir={args.deploy_dir} | checkpoint={cfg.get('source_checkpoint')} | epoch={cfg.get('checkpoint_epoch')}",
          flush=True)
    base.run_node(args)


if __name__ == "__main__":
    main()
