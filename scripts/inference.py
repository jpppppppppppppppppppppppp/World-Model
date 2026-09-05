"""Run inference on a single video and visualize predictions."""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from PIL import Image
import torchvision.utils as vutils

from src.utils import load_config
from src.models.model import WorldModel


def load_video(video_dir: str, offset: int = 0, stride: int = 1, max_frames: int = 6):
    """Load PNG frames into tensor (S, C, H, W) in [0,1]."""
    video_dir = Path(video_dir)
    meta = __import__("json").load(open(video_dir / "meta.json"))
    n_frames = len(meta["frames"])

    frames = []
    for i in range(offset, n_frames, stride):
        if len(frames) >= max_frames:
            break
        img = Image.open(video_dir / f"frame_{i:02d}.png").convert("RGB")
        t = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)  # (H, W, C)
        frames.append(t.permute(2, 0, 1))  # → (C, H, W)
    return torch.stack(frames), n_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="dataset_multi/test/0000002/variant_00")
    parser.add_argument(
        "--ckpt", default="logs_wo_dpt_large_0.02_std/exp001/ckpts/checkpoint.pt"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--source", type=int, default=5)
    parser.add_argument("--out", default="debug")
    args = parser.parse_args()

    cfg = load_config(config_dir="logs_wo_dpt_large_0.02_std", config_name="config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    model_kwargs = {k: v for k, v in cfg.model.items() if k != "_target_"}
    model = WorldModel(**model_kwargs).to(device)
    model.eval()

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("model", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint from {args.ckpt}")

    # Load video
    frames, n_total = load_video(args.video, args.offset, args.stride)
    S = frames.shape[0]
    print(
        f"Loaded {S} frames from {args.video} (offset={args.offset}, stride={args.stride}, total={n_total})"
    )

    # Add batch dim: (1, S, H, W, C)
    images = frames.unsqueeze(0).to(device)

    # Create random patch mask (P,)
    P = (cfg.image_size // cfg.patch_size) ** 2
    r_min, r_max = cfg.data["train"]["common_config"]["mask_ratio_range"]
    def sample_visible_mask():
        mask_ratio = np.random.uniform(r_min, r_max)
        n_visible = max(1, int(P * (1.0 - mask_ratio)))
        idx = torch.randperm(P)[:n_visible]
        visible_mask = torch.zeros(P, device=device).bool()
        visible_mask[idx] = True
        return visible_mask

    mask_a = sample_visible_mask()
    mask_b = sample_visible_mask()

    source = min(args.source, S - 2)
    with torch.no_grad():
        result = model(
            images_a=images,
            images_b=images,
            source=source,
            target=S - source,
            mask_a=mask_a.unsqueeze(0),
            mask_b=mask_b.unsqueeze(0),
        )

    # Save results
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    # Save input frames (C, H, W → save directly)
    for i in range(S):
        vutils.save_image(images[0, i], out_dir / f"input_{i:02d}.png")

    # Save mask visualization on first frame
    g = cfg.image_size // cfg.patch_size
    for name, patch_mask in [("mask_a", mask_a), ("mask_b", mask_b)]:
        px_patch = (
            patch_mask.view(g, g)
            .repeat_interleave(cfg.patch_size, 0)
            .repeat_interleave(cfg.patch_size, 1)
        )
        vutils.save_image(images[0, 0] * px_patch, out_dir / f"{name}.png")

    # Save predictions — model outputs (1, T, C, H, W)
    for key in result:
        pred = result[key]
        T = pred.shape[1]
        for t in range(T):
            vutils.save_image(
                pred[0, t].cpu().clamp(0, 1), out_dir / f"{key}_t{t:02d}.png"
            )

    # Save ground truth for comparison (frames after source)
    for t in range(S - source):
        vutils.save_image(images[0, source + t], out_dir / f"gt_t{t:02d}.png")

    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()
