"""Create inspectable trajectory, appearance and paired-video galleries."""

# ruff: noqa: E402

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.generator import VideoGenerator, save_generated_video
from src.data.trajectories import FAMILIES


def frame_image(frame, size):
    pixels = (frame.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(pixels).resize((size, size), Image.Resampling.NEAREST)


def grid_frame(videos, labels, frame_id, columns=3, size=192):
    rows = (len(videos) + columns - 1) // columns
    canvas = Image.new(
        "RGB", (columns * (size + 8) + 8, rows * (size + 32) + 8), "#f3f3f3"
    )
    draw = ImageDraw.Draw(canvas)
    for i, (video, label) in enumerate(zip(videos, labels)):
        x, y = 8 + (i % columns) * (size + 8), 8 + (i // columns) * (size + 32)
        draw.text((x + 3, y + 3), label, fill="#222222")
        canvas.paste(frame_image(video["frames"][frame_id], size), (x, y + 24))
    return canvas


def save_gif(videos, labels, out, columns=3):
    frames = [
        grid_frame(videos, labels, t, columns) for t in range(len(videos[0]["frames"]))
    ]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=125, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="tmp/synthetic_rich_preview")
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument(
        "--image-backgrounds",
        action="store_true",
        help="Use image backgrounds for every trajectory preview",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--svg-only", action="store_true", help="Use SVG icons for all moving objects"
    )
    group.add_argument(
        "--text-only",
        action="store_true",
        help="Use character SVGs for all moving objects",
    )
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(ROOT / "configs/config.yaml")
    if args.svg_only:
        cfg.data_generation.shape_types = ["svg"]
    elif args.text_only:
        cfg.data_generation.shape_types = ["text"]
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    generator = VideoGenerator(cfg, split=args.split)
    videos = []
    for i, family in enumerate(FAMILIES):
        video = generator.generate_video(
            trajectory_type=family,
            num_objects=2,
            background_type=(
                "image"
                if args.image_backgrounds
                else ["image", "procedural", "solid"][i % 3]
            ),
        )
        save_generated_video(video, out / "trajectories" / family)
        videos.append(video)
    labels = [
        f"{family} / {v['meta']['background']['kind']}"
        for family, v in zip(FAMILIES, videos)
    ]
    save_gif(videos, labels, out / "trajectory_gallery.gif")
    grid_frame(videos, labels, 8).save(out / "trajectory_gallery.png")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for ax, family, video in zip(axes.flat, FAMILIES, videos):
        for obj in video["meta"]["objects"]:
            (line,) = ax.plot(obj["xs"], obj["ys"], ".-", linewidth=1)
            ax.scatter(obj["xs"][0], obj["ys"][0], marker="s", color=line.get_color())
        ax.set(
            xlim=(0, cfg.image_size),
            ylim=(cfg.image_size, 0),
            title=family,
            aspect="equal",
        )
        ax.grid(alpha=0.2)
    fig.suptitle("Saved object centers; squares mark frame 0")
    fig.tight_layout()
    fig.savefig(out / "trajectory_curves.png", dpi=140)
    plt.close(fig)

    # Center the same rendered appearances to show the vocabulary without motion
    # clipping/occlusion hiding their silhouettes.
    appearance_videos, names = [], []
    for shape in cfg.data_generation.shape_types:
        video = generator.generate_video(shape, num_objects=1, background_type="solid")
        obj = dict(
            video["meta"]["objects"][0], cx=cfg.image_size / 2, cy=cfg.image_size / 2
        )
        obj["geom"] = dict(obj["geom"], angle=0)
        frame = generator.renderer.render_frame([obj], "#eeeeee")
        appearance_videos.append({"frames": frame.unsqueeze(0)})
        identity = obj["appearance"].get("text", obj["appearance"].get("asset_id", ""))
        names.append(f"{shape} {identity}".strip())
    grid_frame(appearance_videos, names, 0, columns=4, size=160).save(
        out / "appearances.png"
    )

    pair = generator.generate_video_variants(3, num_objects=3, background_type="image")
    for i, video in enumerate(pair):
        save_generated_video(video, out / "paired" / f"variant_{i:02d}")
    save_gif(
        pair, [f"same motion / appearance {i}" for i in range(3)], out / "paired.gif"
    )
    sampled = [
        {"frames": video["frames"][t : t + 1]}
        for video in pair
        for t in (0, 4, 8, 12, 16)
    ]
    labels = [f"appearance {i}, frame {t}" for i in range(3) for t in (0, 4, 8, 12, 16)]
    grid_frame(sampled, labels, 0, columns=5, size=128).save(
        out / "paired_contact_sheet.png"
    )
    (out / "preview.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "asset_split": args.split,
                "svg_inventory": generator.appearances.svg_inventory(),
                "text_inventory": generator.appearances.text_inventory(),
                "background_inventory": generator.backgrounds.image_inventory(),
                "trajectory_families": list(FAMILIES),
                "shape_classes": list(cfg.data_generation.shape_types),
                "paired_motion_id": pair[0]["meta"]["motion_id"],
                "config": OmegaConf.to_container(cfg.data_generation, resolve=True),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved previews and replayable video metadata in {out.resolve()}")


if __name__ == "__main__":
    main()
