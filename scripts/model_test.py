"""Model instantiation test with random input and parameter / MACs estimate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.utils import load_config
from src.models.model import WorldModel


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    cfg = load_config("configs/config.yaml")
    P = (cfg.image_size // cfg.patch_size) ** 2  # 64 patches
    S = cfg.data_generation.num_frames  # 13 frames
    D = cfg.model.embed_dim  # 128

    print(
        f"Config: image={cfg.image_size}, patch={cfg.patch_size}, patches={P}, frames={S}, dim={D}"
    )
    print(f"Encoder: depth={cfg.model.encoder.depth}, heads={cfg.model.encoder.heads}")
    print(f"Decoder: depth={cfg.model.decoder.depth}, heads={cfg.model.decoder.heads}")

    model = WorldModel(cfg)
    t, tr = count_params(model)
    print(f"\nParams: {t:,} total, {tr:,} trainable")

    # Random input
    B = 2
    images = torch.rand(B, S, cfg.image_size, cfg.image_size, 3)
    # Create patch-level random mask (P,)
    mask = torch.rand(P) > 0.4  # ~60% visible

    print(f"\nInput:  images={list(images.shape)}  mask={list(mask.shape)}")
    print("source=4, target=8")

    model.eval()
    with torch.no_grad():
        result = model(images, source=4, target=8, mask=mask)

    for k, v in result.items():
        print(f"  {k}: {list(v.shape)}")

    te, _ = count_params(model.encoder)
    td, _ = count_params(model.decoder)
    print(f"\nEncoder params: {te:,}")
    print(f"Decoder params: {td:,}")

    print("\nOK — model forward passes cleanly.")
