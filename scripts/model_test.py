"""Quick model instantiation and parameter count test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config
from src.models.model import WorldModel


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    cfg = load_config("configs/config.yaml")

    model = WorldModel(cfg)

    t, tr = count_params(model)
    print(f"WorldModel: {t:,} total, {tr:,} trainable")
