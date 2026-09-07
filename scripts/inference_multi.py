"""Evaluate bidirectional action transfer between independently selected videos."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw
import torchvision.utils as vutils

from src.utils import load_config
from src.models.model import WorldModel


def resolve_path(path: str) -> Path:
    """Resolve relative paths from the project root, independent of cwd."""
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


def load_video(video_dir, offset=0, stride=3, max_frames=6):
    with (video_dir / "meta.json").open() as f:
        meta = json.load(f)
    indices = list(range(offset, len(meta["frames"]), stride))[:max_frames]
    if not indices:
        raise ValueError(f"No frames selected in {video_dir}")
    frames = []
    for i in indices:
        with Image.open(video_dir / meta["frames"][i]["file_path"]) as image:
            frames.append(
                torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
            )
    return torch.stack(frames).float() / 255, indices, meta


def validate_pair(meta_a, meta_b):
    """Check frame alignment and object positions, allowing different appearances."""
    if len(meta_a["frames"]) != len(meta_b["frames"]):
        raise ValueError("Variants have different frame counts")
    objects_a, objects_b = meta_a["objects"], meta_b["objects"]
    if len(objects_a) != len(objects_b):
        raise ValueError("Variants have different object counts")
    for a, b in zip(objects_a, objects_b):
        for axis in ("xs", "ys"):
            if len(a[axis]) != len(b[axis]) or not np.allclose(
                a[axis], b[axis], rtol=0, atol=1e-5
            ):
                raise ValueError(f"Variants do not share the same trajectory ({axis})")


def tile(frame, size=160):
    array = (frame.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array).resize((size, size), Image.Resampling.NEAREST)


def save_visualizations(
    out_dir,
    a,
    b,
    predictions,
    indices,
    source,
    mask_a,
    mask_b,
    patch_size,
    names,
    same_trajectory,
):
    """Save labeled timelines, target-frame animations, and native-resolution PNGs."""

    def visible_frames(frames, mask):
        side = frames.shape[-1] // patch_size
        pixels = (
            mask.reshape(side, side)
            .repeat_interleave(patch_size, 0)
            .repeat_interleave(patch_size, 1)
        )
        return frames * pixels

    rows = [
        (f"A original ({names[0]})", a, 0),
        (f"B original ({names[1]})", b, 0),
        ("A visible input", visible_frames(a, mask_a), 0),
        ("B visible input", visible_frames(b, mask_b), 0),
        ("A self: A action + A context", predictions["pred_a_act_a"], source),
        ("A transfer: B action + A context", predictions["pred_a_act_b"], source),
        ("B self: B action + B context", predictions["pred_b_act_b"], source),
        ("B transfer: A action + B context", predictions["pred_b_act_a"], source),
        (
            "A transfer abs error (x4)",
            (predictions["pred_a_act_b"] - a[source:]).abs() * 4,
            source,
        ),
        (
            "B transfer abs error (x4)",
            (predictions["pred_b_act_a"] - b[source:]).abs() * 4,
            source,
        ),
    ]
    if not same_trajectory:
        rows = rows[:-2]  # Recipient futures are not transfer ground truth.
    cell, label, top = 164, 300, 64
    canvas = Image.new(
        "RGB", (label + cell * len(indices), top + cell * len(rows)), "#20242a"
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 8),
        "Bidirectional transfer | target appearance comes from context; motion comes from the other video",
        fill="white",
    )
    for t, index in enumerate(indices):
        draw.text(
            (label + cell * t, 32),
            f"frame {index:02d} | {'context' if t < source else 'target'}",
            fill="white",
        )
    for row, (title, frames, start) in enumerate(rows):
        y = top + row * cell
        draw.text((8, y + 65), title, fill="white")
        for t in range(len(indices)):
            x = label + t * cell
            if t >= start:
                canvas.paste(tile(frames[t - start]), (x, y))
            else:
                draw.text((x + 35, y + 70), "context above", fill="#a0a0a0")
    x = label + source * cell - 2
    draw.line((x, 28, x, canvas.height), fill="#ffcc44", width=3)
    canvas.save(out_dir / "comparison.png")

    animation = []
    for t in range(len(indices) - source):
        panel = Image.new("RGB", (3 * 220, 2 * 204 + 32), "#20242a")
        draw = ImageDraw.Draw(panel)
        draw.text(
            (10, 8),
            f"Target frame {indices[source + t]:02d} | A={names[0]}, B={names[1]}",
            fill="white",
        )
        panels = [
            ("A original future", a[source + t]),
            ("A self reconstruction", predictions["pred_a_act_a"][t]),
            ("A transfer (B action)", predictions["pred_a_act_b"][t]),
            ("B original future", b[source + t]),
            ("B self reconstruction", predictions["pred_b_act_b"][t]),
            ("B transfer (A action)", predictions["pred_b_act_a"][t]),
        ]
        for i, (title, frame) in enumerate(panels):
            x, y = (i % 3) * 220, 32 + (i // 3) * 204
            draw.text((x + 8, y + 4), title, fill="white")
            panel.paste(tile(frame), (x + 30, y + 24))
        animation.append(panel)
    animation[0].save(
        out_dir / "transfer.gif",
        save_all=True,
        append_images=animation[1:],
        duration=600,
        loop=0,
    )

    sequences = {"input_a": (a, 0), "input_b": (b, 0)}
    sequences.update({name: (frames, source) for name, frames in predictions.items()})
    for name, (frames, start) in sequences.items():
        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        for t, frame in enumerate(frames):
            vutils.save_image(frame, folder / f"frame_{indices[start + t]:02d}.png")


def main():
    parser = argparse.ArgumentParser(
        description="Paired transfer test. Relative paths use the project root."
    )
    parser.add_argument(
        "--traj",
        default="dataset_multi/test/0000000",
        help="Shared fallback for --traj-a and --traj-b",
    )
    parser.add_argument("--traj-a", help="Trajectory directory for video A")
    parser.add_argument("--traj-b", help="Trajectory directory for video B")
    parser.add_argument(
        "--require-same-trajectory",
        action="store_true",
        help="Reject videos with different object trajectories",
    )
    parser.add_argument("--variant-a", default="variant_00")
    parser.add_argument("--variant-b", default="variant_01")
    parser.add_argument(
        "--ckpt", default="logs_explicit_transfer/exp001/ckpts/checkpoint.pt"
    )
    parser.add_argument(
        "--config",
        help="Config YAML (default: checkpoint logging directory/config.yaml)",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=6)
    parser.add_argument(
        "--source", type=int, default=4, help="Number of context frames"
    )
    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.0,
        help="Hidden patch fraction; default: fully visible",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="test_multi")
    args = parser.parse_args()
    if args.offset < 0 or args.stride < 1 or args.max_frames < 2:
        parser.error("Require offset >= 0, stride >= 1, max-frames >= 2")
    if not 0 <= args.mask_ratio < 1:
        parser.error("mask-ratio must be in [0, 1)")
    if any(Path(v).name != v for v in (args.variant_a, args.variant_b)):
        parser.error(
            "Variants must be directory names within their trajectory directories"
        )

    ckpt_path = resolve_path(args.ckpt)
    config_path = (
        resolve_path(args.config)
        if args.config
        else ckpt_path.parent.parent.parent / "config.yaml"
    )
    traj_a = resolve_path(args.traj_a or args.traj)
    traj_b = resolve_path(args.traj_b or args.traj)
    video_a, video_b = traj_a / args.variant_a, traj_b / args.variant_b
    out_dir = resolve_path(args.out)
    if video_a.resolve() == video_b.resolve():
        parser.error("Select two different video directories")
    for path in (ckpt_path, config_path):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    try:
        a, indices, meta_a = load_video(
            video_a, args.offset, args.stride, args.max_frames
        )
        b, indices_b, meta_b = load_video(
            video_b, args.offset, args.stride, args.max_frames
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    same_trajectory = True
    try:
        validate_pair(meta_a, meta_b)
    except (ValueError, KeyError) as exc:
        same_trajectory = False
        if args.require_same_trajectory:
            parser.error(str(exc))
    if indices != indices_b or a.shape != b.shape:
        parser.error("Selected videos must have matching frame indices and shapes")
    if not 1 <= args.source < len(indices):
        parser.error(
            f"source must be between 1 and {len(indices) - 1} for the selected frames"
        )

    cfg = load_config(config_dir=str(config_path.parent), config_name=config_path.name)
    if tuple(a.shape[-2:]) != (cfg.image_size, cfg.image_size):
        parser.error(f"Frame size must match model image_size={cfg.image_size}")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (
        WorldModel(**{k: v for k, v in cfg.model.items() if k != "_target_"})
        .to(device)
        .eval()
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    del ckpt, state
    patches = (cfg.image_size // cfg.patch_size) ** 2

    def sample_mask():
        mask = torch.zeros(patches, dtype=torch.bool)
        mask[
            torch.randperm(patches)[: max(1, int(patches * (1 - args.mask_ratio)))]
        ] = True
        return mask

    mask_a, mask_b = sample_mask(), sample_mask()
    # Each transfer decoder receives ONLY its own context frames and the other
    # video's action tokens. Donor target frames are used to extract those actions.
    with torch.inference_mode():
        result = model(
            images_a=a.unsqueeze(0).to(device),
            images_b=b.unsqueeze(0).to(device),
            source=args.source,
            target=len(indices) - args.source,
            mask_a=mask_a.unsqueeze(0).to(device),
            mask_b=mask_b.unsqueeze(0).to(device),
        )
    predictions = {key: value[0].cpu().clamp(0, 1) for key, value in result.items()}
    metrics = {}
    for key, pred in predictions.items():
        if not same_trajectory and key in ("pred_a_act_b", "pred_b_act_a"):
            continue  # Different motions have no paired transfer ground truth.
        gt = (a if key.startswith("pred_a_") else b)[args.source :]
        error = pred - gt
        metrics[key] = {
            "mae": error.abs().mean().item(),
            "mse": error.square().mean().item(),
            "mae_per_frame": error.abs().mean(dim=(1, 2, 3)).tolist(),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_visualizations(
        out_dir,
        a,
        b,
        predictions,
        indices,
        args.source,
        mask_a,
        mask_b,
        cfg.patch_size,
        (f"{traj_a.name}/{args.variant_a}", f"{traj_b.name}/{args.variant_b}"),
        same_trajectory,
    )
    report = {
        "trajectory_a": str(traj_a),
        "trajectory_b": str(traj_b),
        "same_trajectory": same_trajectory,
        "transfer_metrics_available": same_trajectory,
        "transfer_metrics_note": (
            "Compared with recipient future"
            if same_trajectory
            else "Omitted: different trajectories have no paired transfer ground truth"
        ),
        "checkpoint": str(ckpt_path),
        "config": str(config_path),
        "variant_a": args.variant_a,
        "variant_b": args.variant_b,
        "frame_indices": indices,
        "context_frames": indices[: args.source],
        "target_frames": indices[args.source :],
        "mask_ratio": args.mask_ratio,
        "seed": args.seed,
        "visible_patch_indices_a": mask_a.nonzero().flatten().tolist(),
        "visible_patch_indices_b": mask_b.nonzero().flatten().tolist(),
        "protocol": "Bidirectional transfer using donor video actions and recipient context only; not future forecasting.",
        "metrics": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Loaded {ckpt_path}\nPair: {video_a} <-> {video_b}")
    print(
        f"Context frames: {report['context_frames']}; target frames: {report['target_frames']}"
    )
    print(json.dumps(metrics, indent=2))
    print(
        f"Saved comparison.png, transfer.gif, metrics.json and frame PNGs to {out_dir}"
    )


if __name__ == "__main__":
    main()
