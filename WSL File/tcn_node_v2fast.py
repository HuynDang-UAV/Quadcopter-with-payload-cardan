#!/usr/bin/env python3
"""
tcn_node_v2fast.py  -  the V1/V2 node (tcn_node.py, unchanged) with a faster start-up, same bundle (tcn_deploy).

Hypothesis H6 (see CLAUDE.md, Campaign E3): at take-off the compensation reaches the payload too late because three delays are
stacked: node hold (1.0 s of zeros), node safety fade-in (2.0 s linear) and the Simulink gate ramp (tcn_ramp_up_s = 5 s).
This wrapper shortens the two node-side delays only:
  HOLD_S     : zeros published after the arm edge. Default tcn_node.py: 1.0 s. Here: one fast window of the model.
  FADE_IN_S  : linear fade-in of the safety envelope (tcn_deploy_config.json["safety"]["fade_in_seconds"], 2.0 s). Here: shorter.
Everything else (topics, 18-in/10-out layout, clip, slew, swing-limit fallback, model, node name) is tcn_node.py.
The Simulink-side ramp is shortened by InitParam_v2.m when tcn_model_select == 5 (tcn_ramp_up_fast_s).

Needs tcn_node.py and tcn_deploy/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle file is NOT modified.
"""
import json
from pathlib import Path

import tcn_node as base

# ============================== PARAMETERS ==============================
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy"   # same bundle as model 1
HOLD_S = 0.5            # [s] = fast window of the model (64 samples at 125 Hz); tcn_node.py default 1.0
FADE_IN_S = 0.5         # [s] safety-envelope fade-in; bundle value 2.0
BANNER_TAG = "tcn_node_v2fast"
# ========================================================================


class FastFadeSafetyEnvelope(base.SafetyEnvelope):
    """tcn_node.SafetyEnvelope with the fade-in time replaced by FADE_IN_S (clip / slew / fallback unchanged)."""

    def __init__(self, safety: dict):
        super().__init__(safety)
        self.fade_s = float(FADE_IN_S)


def main() -> None:
    base.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR          # parse_args reads the module global at call time
    base.SafetyEnvelope = FastFadeSafetyEnvelope          # run_node looks the class up at call time
    args = base.parse_args()
    args.hold_s = HOLD_S
    cfg = json.loads((Path(args.deploy_dir) / "tcn_deploy_config.json").read_text(encoding="utf-8"))
    print(f"[{BANNER_TAG}] deploy_dir={args.deploy_dir} | checkpoint={cfg.get('source_checkpoint')} | epoch={cfg.get('checkpoint_epoch')} | "
          f"hold_s={HOLD_S} (default 1.0) | fade_in_s={FADE_IN_S} (bundle {cfg['safety']['fade_in_seconds']})", flush=True)
    base.run_node(args)


if __name__ == "__main__":
    main()
