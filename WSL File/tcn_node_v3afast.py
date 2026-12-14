#!/usr/bin/env python3
"""
tcn_node_v3afast.py  -  the V3 node (tcn_node_v3.py, unchanged) running the v3a bundle with a faster start-up.

Same idea as tcn_node_v2fast.py (hypothesis H6, see CLAUDE.md): the compensation arrives late at take-off because three delays are
stacked: node hold (1.0 s of zeros), node safety fade-in (2.0 s linear) and the Simulink gate ramp (tcn_ramp_up_s = 5 s).
This wrapper shortens the two node-side delays only:
  HOLD_S     : zeros published after the arm edge. tcn_node_v3.py default 1.0 s. Here: one fast window of the model.
  FADE_IN_S  : linear fade-in of the safety envelope (tcn_deploy_config.json["safety"]["fade_in_seconds"], 2.0 s). Here: shorter.
The Simulink-side ramp is shortened by InitParam_v2.m when tcn_model_select is 5 or 7 (tcn_ramp_up_fast_s).
Everything else (topics, 18-in/10-out layout, /simulink/vel, gate flag --no_gate, clip, slew, swing-limit fallback, node name) is
tcn_node_v3.py; the model is the v3a bundle (<this file>/tcn_deploy_v3a).

Needs tcn_node_v3.py and tcn_deploy_v3a/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle file is NOT modified.
"""
import json
from pathlib import Path

import tcn_node_v3 as base

# ============================== PARAMETERS ==============================
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v3a"
HOLD_S = 0.5            # [s] = fast window of the model (64 samples at 125 Hz); tcn_node_v3.py default 1.0
FADE_IN_S = 0.5         # [s] safety-envelope fade-in; bundle value 2.0
BANNER_TAG = "tcn_node_v3afast"
# ========================================================================


class FastFadeSafetyEnvelope(base.SafetyEnvelope):
    """tcn_node_v3.SafetyEnvelope with the fade-in time replaced by FADE_IN_S (clip / slew / fallback unchanged)."""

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
