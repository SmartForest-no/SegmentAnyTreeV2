"""The released models: config, weights and inference settings behind `--model`."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict

from segmentanytreev2.model import REPO, load_model
from segmentanytreev2.pipeline import InferenceSettings


@dataclass(frozen=True)
class ModelSpec:
    config: Path
    weights: Path
    settings: InferenceSettings = field(default_factory=InferenceSettings)
    decoder_layers: int = 0           # 0 = all layers of the instance decoder


MODELS: Dict[str, ModelSpec] = {
    # the model and the settings of the paper
    "satv2": ModelSpec(REPO / "configs" / "segmentanytreev2_forinstance_v3.py",
                       REPO / "weights" / "segmentanytreev2_forinstance_v3.pth"),
    # pruned network, canopy windows and fast bf16 inference
    "satv2-mini": ModelSpec(REPO / "configs" / "satv2_mini.py", REPO / "weights" / "satv2_mini.pth",
                            InferenceSettings(layout="canopy", step=4.0, fast=True, amp="bf16"), decoder_layers=3),
}


def add_model_arguments(ap: argparse.ArgumentParser):
    ap.add_argument("--model", default="satv2", choices=list(MODELS),
                    help="satv2: the model of the paper (default); satv2-mini: 5x smaller network with fast inference")
    ap.add_argument("--weights", default="", help="other weights for --model (default: the released ones)")
    ap.add_argument("--config", default="", help="other config for --model (default: the released one)")
    ap.add_argument("--layout", default="", choices=["", "grid", "canopy"],
                    help="window placement: grid (regular) or canopy (only over canopy, fewer windows); "
                         "default: grid for satv2, canopy for satv2-mini")


def from_arguments(args: argparse.Namespace, **settings):
    """Load the model selected on the command line. Returns (model, inference settings, weights path)."""
    spec = MODELS[args.model]
    weights = Path(args.weights or spec.weights)
    if not weights.exists() or weights.stat().st_size < 1_000_000:
        raise SystemExit(f"weights {weights} missing (run: git lfs pull)")
    if args.layout:
        settings["layout"] = args.layout
    if args.tta:
        settings["tta_rot"] = (0.0, 90.0, 180.0, 270.0)
    model, _ = load_model(str(args.config or spec.config), str(weights), flash=not args.no_flash,
                          decoder_layers=spec.decoder_layers)
    return model, replace(spec.settings, **settings), weights
