"""Synthetic multi-object videos with independent motion and appearance factors."""

import hashlib
import json
from pathlib import Path
import random
from typing import List

import numpy as np
from omegaconf import DictConfig
from PIL import Image
import torch

from .appearance import AppearanceSampler
from .backgrounds import BackgroundSampler
from .svg_renderer import SvgRenderer, random_fg_color
from .trajectories import TrajectorySampler, weighted_choice


class VideoGenerator:
    """Render independent videos or appearance variants of identical motions."""

    def __init__(self, cfg: DictConfig, split="train"):
        self.cfg = cfg
        self.renderer = SvgRenderer(cfg.image_size)
        self.patch_pixel_area = cfg.patch_size * cfg.patch_size
        self.trajectories = TrajectorySampler(cfg)
        self.appearances = AppearanceSampler(cfg, split=split)
        self.backgrounds = BackgroundSampler(cfg, split=split)

    def _random_trajectory(self):
        x, y, _ = self.trajectories.sample()
        return x, y

    def _sample_motions(self, trajectory_type=None, num_objects=None):
        if num_objects is None:
            num_objects = int(
                weighted_choice(self.cfg.data_generation.num_objects_probs)
            )
        if not isinstance(num_objects, int) or num_objects < 1:
            raise ValueError("num_objects must be a positive integer")
        return [self.trajectories.sample(trajectory_type) for _ in range(num_objects)]

    def _scene(self, motions, shape_type=None, background_type=None):
        d = self.cfg.data_generation
        background, background_meta, reference_color = self.backgrounds.sample(
            background_type
        )
        colors, objects = [], []
        for index, (xs, ys, motion) in enumerate(motions):
            color = random_fg_color(
                reference_color,
                existing=colors,
                min_distance=d.color_distance_threshold,
            )
            colors.append(color)
            target_area = float(
                np.random.uniform(*d.object_area_range) * self.patch_pixel_area
            )
            obj = self.appearances.sample(color, target_area, shape_type)
            obj.update(
                object_id=index,
                z_order=index,
                xs=xs.tolist(),
                ys=ys.tolist(),
                motion=motion,
            )
            obj.update(self.renderer.object_measurements(obj))
            positions = np.column_stack((xs, ys))
            obj["sampled_velocity"] = np.gradient(positions, axis=0).tolist()
            obj["sampled_velocity_definition"] = (
                "central_difference_interior_one_sided_endpoints_pixels_per_frame"
            )
            objects.append(obj)
        motion_identity = hashlib.sha256(
            json.dumps([o["motion"] for o in objects], sort_keys=True).encode()
        ).hexdigest()
        meta = {
            "schema": "worldmodel.synthetic_video",
            "schema_version": 2,
            "num_objects": len(objects),
            "objects": objects,
            "motion_id": motion_identity,
            "background": background_meta,
            "image_size": int(self.cfg.image_size),
            "occlusion_order": [o["object_id"] for o in objects],
        }
        if background_meta["kind"] == "solid":
            meta["bg_color"] = background_meta["color"]
        frames = []
        for t in range(d.num_frames):
            render_objects = [dict(o, cx=o["xs"][t], cy=o["ys"][t]) for o in objects]
            frames.append(
                self.renderer.render_frame(render_objects, background=background)
            )
        return {
            "frames": torch.stack(frames),
            "meta": meta,
            "background": np.asarray(background).copy(),
        }

    def generate_video(
        self,
        shape_type=None,
        *,
        trajectory_type=None,
        num_objects=None,
        background_type=None,
    ):
        motions = self._sample_motions(trajectory_type, num_objects)
        return self._scene(motions, shape_type, background_type)

    def generate_video_variants(
        self,
        num_variants=3,
        *,
        trajectory_type=None,
        num_objects=None,
        shape_type=None,
        background_type=None,
    ):
        """Keep object identity, trajectory parameters, positions and depth order.

        Shapes, SVG assets/text, size, static rotation, color and static background
        are resampled independently for each appearance variant.
        """
        if num_variants < 1:
            raise ValueError("num_variants must be positive")
        motions = self._sample_motions(trajectory_type, num_objects)
        videos = []
        for index in range(num_variants):
            video = self._scene(motions, shape_type, background_type)
            video["meta"]["variant_index"] = index
            videos.append(video)
        return videos

    def save_video(self, output_dir, video_id):
        path = Path(output_dir) / f"{video_id:07d}"
        save_generated_video(self.generate_video(), path)
        return path

    def generate_dataset(self, num_videos=None, seed=42) -> List[dict]:
        np.random.seed(seed)
        random.seed(seed)
        count = (
            num_videos
            if num_videos is not None
            else self.cfg.data_generation.num_train_videos
        )
        return [self.generate_video() for _ in range(count)]


def save_generated_video(video, directory):
    """Save the existing PNG/meta layout, plus an exact static background image."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frames = video["frames"]
    meta = dict(video["meta"])
    meta["frames"] = []
    for t, frame in enumerate(frames):
        name = f"frame_{t:02d}.png"
        pixels = (
            (frame.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        )
        Image.fromarray(pixels).save(directory / name)
        meta["frames"].append(
            {"file_path": name, "w": int(frame.shape[2]), "h": int(frame.shape[1])}
        )
    Image.fromarray(video["background"]).save(directory / "background.png")
    (directory / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )


def save_dataset(videos: List[dict], path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(videos, str(path))


def load_dataset(path):
    return torch.load(path, weights_only=False)
