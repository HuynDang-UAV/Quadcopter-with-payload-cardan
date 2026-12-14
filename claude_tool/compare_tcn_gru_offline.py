#!/usr/bin/env python3
"""
compare_tcn_gru_offline.py  -  TCN V3 vs GRU v1 (and the V2 reference) on the SAME test windows of the Collect V2 split.

Reuses every metric of compare_v2_v3_offline.py (pooled / winsorised / per-episode angle RMSE, tau RMSE, speed and swing-amplitude
bins, speed bias, paired episode bootstrap) and only swaps the model list; the GRU checkpoint is rebuilt by temporarily replacing
the encoder class of train_tcn_v3 with the windowed GRU of train_gru_v1 (layer count and hidden sizes are read from the checkpoint).

    V2   Training/checkpoints_v2c                       19 inputs, TCN, old data (reference of the previous report)
    V3   checkpoints_v3_ablation/A1_s42                 21 inputs, TCN, 100 epochs
    GRU  checkpoints_gru_v1                             21 inputs, windowed GRU matched in MACs, 100 epochs

Run from the project root with the training environment (GPU optional):
    C:\\Users\\ADMIN\\anaconda3\\envs\\torch_gpu\\python.exe claude_tool\\compare_tcn_gru_offline.py [--no_figures] [--bootstrap 2000]
Writes claude_tool/compare_out/tcn_vs_gru/compare_v2_v3.json (+ figures); the V2-vs-V3 outputs of the other tool are not touched.
"""
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_DIR / "Training"
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_v2_v3_offline as c  # noqa: E402
import train_gru_v1 as g  # noqa: E402
import train_tcn_v3 as t  # noqa: E402

# PARAMETERS ---------------------------------------------------------------------------------------------
MODELS = [
    ("V2", "V2 (v2c, old data)", TRAINING_DIR / "checkpoints_v2c" / "best_tcn_v4.pt", c.DS_NODRAG),
    ("V3", "V3 = TCN A1, 100 ep", TRAINING_DIR / "checkpoints_v3_ablation" / "A1_s42" / "best_tcn_v3.pt", c.DS_DRAG),
    ("GRU", "GRU v1 (windowed, MAC-matched), 100 ep", TRAINING_DIR / "checkpoints_gru_v1" / "best_tcn_v3.pt", c.DS_DRAG),
]
PAIRS = [("GRU", "V3"), ("GRU", "V2"), ("V3", "V2")]                 # (new, reference) for the paired bootstrap
COLORS = {"V2": "#D55E00", "V3": "#0072B2", "GRU": "#009E73"}        # Okabe-Ito
OUT_DIR = PROJECT_DIR / "claude_tool" / "compare_out" / "tcn_vs_gru"
GRU_ENCODER_TAG = "gru_windowed"
# --------------------------------------------------------------------------------------------------------

TCN_ENCODER_CLS = t.CausalTCNEncoder


def build_model_any(ck: Dict[str, Any], ds: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Any, int]:
    """compare_v2_v3_offline.build_model with the encoder class chosen by the checkpoint's config["encoder"] tag."""
    enc = ck["config"].get("encoder")
    if isinstance(enc, dict) and enc.get("type") == GRU_ENCODER_TAG:
        g.GRU_LAYERS = int(enc["layers"])
        t.CausalTCNEncoder = g.GRUEncoder
    else:
        t.CausalTCNEncoder = TCN_ENCODER_CLS
    try:
        return c.build_model_original(ck, ds, device)
    finally:
        t.CausalTCNEncoder = TCN_ENCODER_CLS


def main() -> None:
    c.build_model_original = c.build_model
    c.build_model = build_model_any
    c.MODELS, c.PAIRS, c.COLORS, c.OUT_DIR = MODELS, PAIRS, COLORS, OUT_DIR
    c.main()


if __name__ == "__main__":
    main()
