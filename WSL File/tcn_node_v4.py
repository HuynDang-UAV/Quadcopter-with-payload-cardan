#!/usr/bin/env python3
"""
tcn_node_v4.py  -  the V3 node (tcn_node_v3.py, unchanged) running the FINAL V4 bundle (train_tcn_v4.py, model code 9).

V4 = structured-observer TCN: sp masked at the encoder input, tau visible, tau_comp = r_hat x T_psi (+ bounded residual). Its streaming ONNX
has the same inputs / outputs as the V3 graph that tcn_node_v3.py reads (comp_pred_norm, payload_pred_norm; the extra offset output is
ignored), the feature layout is the 21-channel V3 layout, so topics, the 18-in / 10-out message layout, /simulink/vel, the safety envelope
and the node name are those of tcn_node_v3.py. Differences handled here:
  - default deploy folder <this file>/tcn_deploy_v4 and ONNX file stem dual_rate_tcn_v4_streaming (tcn_node_v3.ONNX_STEM is a module global);
  - node hold and safety fade-in shortened like tcn_node_v3afast.py (HOLD_S, FADE_IN_S below); the Simulink gate ramp is shortened by
    InitParam_v3.m for tcn_model_select 9;
  - the bundle has no uncertainty head and OOD thresholds so large that the gate gain is 1; --no_gate is passed by tcn_run_callback.m anyway.

Needs tcn_node_v3.py and tcn_deploy_v4/ in the same folder (WSL ~/Tcn_px4_ws/). The bundle file is NOT modified.
"""
import json
from pathlib import Path

import tcn_node_v3 as base

# ============================== PARAMETERS ==============================
DEFAULT_DEPLOY_DIR = Path(__file__).resolve().parent / "tcn_deploy_v4"
ONNX_STEM = "dual_rate_tcn_v4_streaming"
HOLD_S = 0.5            # [s] zeros published after the arm edge (tcn_node_v3.py default 1.0)
FADE_IN_S = 0.5         # [s] safety-envelope fade-in (bundle value DEPLOY_FADE_IN_S of train_tcn_v4.py)
BANNER_TAG = "tcn_node_v4"
# ========================================================================


class FastFadeSafetyEnvelope(base.SafetyEnvelope):
    """tcn_node_v3.SafetyEnvelope with the fade-in time replaced by FADE_IN_S (clip / slew / fallback unchanged)."""

    def __init__(self, safety: dict):
        super().__init__(safety)
        self.fade_s = float(FADE_IN_S)


def main() -> None:
    base.DEFAULT_DEPLOY_DIR = DEFAULT_DEPLOY_DIR          # parse_args reads the module global at call time
    base.ONNX_STEM = ONNX_STEM                            # TcnStreamCoreV3.__init__ reads it at call time
    base.SafetyEnvelope = FastFadeSafetyEnvelope          # run_node looks the class up at call time
    args = base.parse_args()
    args.hold_s = HOLD_S
    cfg = json.loads((Path(args.deploy_dir) / "tcn_deploy_config.json").read_text(encoding="utf-8"))
    print(f"[{BANNER_TAG}] deploy_dir={args.deploy_dir} | checkpoint={cfg.get('source_checkpoint')} | epoch={cfg.get('checkpoint_epoch')} | "
          f"masked={cfg.get('mask_features') or 'none'} | hold_s={HOLD_S} (default 1.0) | fade_in_s={FADE_IN_S} (bundle {cfg['safety']['fade_in_seconds']})",
          flush=True)
    base.run_node(args)


if __name__ == "__main__":
    main()
