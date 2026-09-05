"""Multi-variant inference: extract action from one visual variant and use it to
reconstruct another variant of the same trajectory (transfer test)."""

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
    return torch.stack(frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", default="dataset_multi/train/0000002")
    parser.add_argument(
        "--ckpt", default="logs_w_dpt_large_0.02_std/exp001/ckpts/checkpoint.pt"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--source", type=int, default=5)
    parser.add_argument("--out", default="debug_multi")
    args = parser.parse_args()

    cfg = load_config(config_dir="logs_w_dpt_large_0.02_std", config_name="config")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    model_kwargs = {k: v for k, v in cfg.model.items() if k != "_target_"}
    model = WorldModel(**model_kwargs).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(
        {k.replace("module.", ""): v for k, v in state.items()}, strict=False
    )
    print(f"Loaded {args.ckpt}")

    traj_dir = Path(args.traj)
    variants = sorted(
        [d for d in traj_dir.iterdir() if d.is_dir() and d.name.startswith("variant")]
    )
    if len(variants) < 2:
        print(f"Need at least 2 variants in {traj_dir}, found {len(variants)}")
        return
    print(f"Found {len(variants)} variants in {traj_dir}")

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    # Load all variant frames
    all_frames = {}  # variant_name -> (S, C, H, W)
    for vdir in variants:
        frames = load_video(vdir, args.offset, args.stride)
        all_frames[vdir.name] = frames
        print(f"  {vdir.name}: {frames.shape[0]} frames")

    S = min(v.shape[0] for v in all_frames.values())
    source = min(args.source, S - 2)
    P = (cfg.image_size // cfg.patch_size) ** 2

    # Pick two variants: v0 as source (action extractor), v1 as target (transfer)
    v0_name, v1_name = variants[0].name, variants[1].name
    print(f"\nSource (action from): {v0_name}")
    print(f"Target (transfer to):  {v1_name}")
    print(f"Context frames=0..{source-1}, target frames={source}..{S-1}")

    # --- Self-consistency on v0 (action_a → frame_a) ---
    images_v0 = all_frames[v0_name][:S].unsqueeze(0).to(device)  # (1, S, C, H, W)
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

    with torch.no_grad():
        result_v0 = model(
            images_a=images_v0,
            images_b=images_v0,
            source=source,
            target=S - source,
            mask_a=mask_a.unsqueeze(0),
            mask_b=mask_b.unsqueeze(0),
        )

    # --- Transfer: action from v0, condition from v1 ---
    images_v1 = all_frames[v1_name][:S].unsqueeze(0).to(device)

    with torch.no_grad():
        # Extract action from v0
        B = 1
        tokens_v0, loc = model.encoder.process_image(images_v0)
        tokens_v0 = tokens_v0.view(B, S, -1, model.embed_dim)
        enc_v0 = model.encoder.process_mask(tokens_v0, mask_a.unsqueeze(0))
        act_v0, _, _ = model.encoder.process_token(enc_v0, loc)
        act_v0 = act_v0[:, source:]  # target-frame action tokens from v0

        # Condition frames from v1, action from v0 → transfer prediction
        tokens_v1, _ = model.encoder.process_image(images_v1)
        tokens_v1 = tokens_v1.view(B, S, -1, model.embed_dim)
        cond_v1 = model.decoder.process_mask(
            tokens_v1[:, :source, ...], mask_b.unsqueeze(0)
        )
        transfer_pred = model.decoder.process_token_with_action(cond_v1, loc, act_v0)

    # Save results
    T = S - source
    for t in range(S):
        vutils.save_image(images_v0[0, t], out_dir / f"source_{v0_name}_t{t:02d}.png")
        vutils.save_image(images_v1[0, t], out_dir / f"source_{v1_name}_t{t:02d}.png")

    # Self-consistency predictions from v0
    for key in ["pred_a_act_a", "pred_b_act_b", "pred_a_act_b", "pred_b_act_a"]:
        if key not in result_v0:
            continue
        pred = result_v0[key]  # (1, T, C, H, W)
        for t in range(T):
            vutils.save_image(
                pred[0, t].clamp(0, 1), out_dir / f"self_{key}_t{t:02d}.png"
            )

    # Transfer predictions: v1_condition + v0_action → v1_target
    transfer_pred = transfer_pred.clamp(0, 1)  # (1, T, C, H, W)
    for t in range(T):
        vutils.save_image(transfer_pred[0, t], out_dir / f"transfer_t{t:02d}.png")

    # Ground truth (v1 target frames)
    for t in range(T):
        vutils.save_image(images_v1[0, source + t], out_dir / f"gt_t{t:02d}.png")

    print(f"\nSaved to {out_dir}/")
    print("  source_*          = input frames of each variant")
    print(
        "  self_*            = self-consistency predictions (mask_a→act_a→pred, etc.)"
    )
    print("  transfer_t*.png   = v1_condition + v0_action → predicted v1_target")
    print("  gt_t*.png         = ground truth v1 target frames")


if __name__ == "__main__":
    main()
