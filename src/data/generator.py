"""
Data generator for Action-Conditioned World Model.
Generates clean videos of 2D shapes moving on parabolic trajectories.
Output: PNG frames + metadata JSON.
"""

import json
import math
import torch
import numpy as np
from typing import Tuple, List
from pathlib import Path
from PIL import Image
from omegaconf import DictConfig
from .svg_renderer import (
    SvgRenderer,
    random_bg_color,
    random_fg_color,
    polygon_area,
)


class VideoGenerator:
    """Generate videos of shapes moving on parabolic trajectories."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.renderer = SvgRenderer(cfg.image_size)
        self.patch_pixel_area = cfg.patch_size * cfg.patch_size

    def _random_trajectory(
        self, max_attempts: int = 200
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        d = cfg.data_generation
        lo, hi = d.margin, cfg.image_size - d.margin
        T = cfg.data_generation.num_frames - 1
        g = d.g
        half_g_T2 = 0.5 * g * T * T

        for _ in range(max_attempts):
            x0 = np.random.uniform(*d.start_x_range)
            y0 = np.random.uniform(*d.start_y_range)
            vx = np.random.uniform(*d.vx_range)

            # vy feasible range ensures trajectory stays within [lo, hi]
            vy_max = (hi - y0 - half_g_T2) / T
            if y0 > lo:
                vy_min = -math.sqrt(2 * g * (y0 - lo))
            else:
                vy_min = 0.0
            # Also check that y(T) won't go above margin if vy is very negative
            vy_min_y_end = (lo - y0 - half_g_T2) / T
            vy_min = max(vy_min, vy_min_y_end)

            if vy_min > vy_max:
                continue  # no feasible vy for this y0

            vy = np.random.uniform(vy_min, vy_max)

            t = np.arange(cfg.data_generation.num_frames, dtype=np.float32)
            xs = x0 + vx * t
            ys = y0 + vy * t + 0.5 * g * t**2

            if xs.min() >= lo and xs.max() <= hi and ys.min() >= lo and ys.max() <= hi:
                return xs, ys

        # Fallback
        x0 = np.random.uniform(lo + 4, hi - 4)
        y0 = np.random.uniform(lo + 4, hi - 4)
        vx = np.random.uniform(-2.0, 2.0)
        vy = 0.0
        t = np.arange(cfg.data_generation.num_frames, dtype=np.float32)
        return np.clip(x0 + vx * t, lo, hi), np.clip(
            y0 + vy * t + 0.5 * g * t**2, lo, hi
        )

    def generate_video(self, shape_type: str | None = None) -> dict:
        cfg = self.cfg
        d = cfg.data_generation
        obj_probs = d.num_objects_probs
        counts = list(obj_probs.keys())
        probs = list(obj_probs.values())
        num_objects = np.random.choice(counts, p=probs)

        shapes = list(d.shape_types)
        bg_color = random_bg_color()
        fg_colors: List[str] = []
        objects = []
        for _ in range(num_objects):
            st = (
                shape_type
                if shape_type is not None
                else shapes[np.random.randint(len(shapes))]
            )
            xs, ys = self._random_trajectory()
            fg = random_fg_color(
                bg_color, existing=fg_colors, min_distance=d.color_distance_threshold
            )
            fg_colors.append(fg)

            # Target pixel area from config
            a_min, a_max = d.object_area_range
            target_area = np.random.uniform(a_min, a_max) * self.patch_pixel_area

            if st == "circle":
                # Base ellipse: random aspect ratio, scale to match target area
                ratio = np.random.uniform(0.2, 0.5)
                base_area = math.pi * 1.0 * ratio
                scale = math.sqrt(target_area / base_area)
                geom = {
                    "rx": 1.0 * scale,
                    "ry": ratio * scale,
                    "angle": np.random.uniform(0, 360),
                }
            else:
                # Base polygon with minimum angular separation to avoid slivers
                n_verts = 4 if st == "square" else 3
                min_gap = 0.6 if n_verts == 3 else 0.35  # ~34° / ~20°
                base_pts = []
                for _ in range(50):
                    angles = sorted(np.random.uniform(0, 2 * math.pi, n_verts))
                    gaps = [angles[i + 1] - angles[i] for i in range(n_verts - 1)]
                    gaps.append(angles[0] + 2 * math.pi - angles[-1])
                    if min(gaps) >= min_gap:
                        for a in angles:
                            rr = np.random.uniform(0.5, 1.0)
                            base_pts.append((rr * math.cos(a), rr * math.sin(a)))
                        break
                if not base_pts:  # fallback: evenly spaced
                    for i in range(n_verts):
                        a = 2 * math.pi * i / n_verts
                        rr = np.random.uniform(0.5, 0.8)
                        base_pts.append((rr * math.cos(a), rr * math.sin(a)))
                # Center points at origin so centroid aligns with trajectory
                cx_m = sum(p[0] for p in base_pts) / n_verts
                cy_m = sum(p[1] for p in base_pts) / n_verts
                base_pts = [(x - cx_m, y - cy_m) for x, y in base_pts]
                base_area = polygon_area(base_pts)
                scale = math.sqrt(target_area / base_area)
                geom = {
                    "points": [(x * scale, y * scale) for x, y in base_pts],
                }

            if cfg.debug:
                if st == "circle":
                    ginfo = f"rx={geom['rx']:.1f} ry={geom['ry']:.1f} angle={geom['angle']:.0f}"
                else:
                    ginfo = f"n_verts={len(geom['points'])} area={polygon_area(geom['points']):.0f}px²"
                print(f"  [{st}] {ginfo} area_target={target_area:.0f}px² color={fg}")

            objects.append(
                {
                    "shape": st,
                    "xs": xs,
                    "ys": ys,
                    "fg_color": fg,
                    "geom": geom,
                }
            )

        frames = []

        for t in range(cfg.data_generation.num_frames):
            render_objs = []
            for obj in objects:
                render_objs.append(
                    {
                        "shape": obj["shape"],
                        "cx": float(obj["xs"][t]),
                        "cy": float(obj["ys"][t]),
                        "fg_color": obj["fg_color"],
                        "geom": obj["geom"],
                    }
                )
            frames.append(self.renderer.render_frame(render_objs, bg_color))

        meta = {
            "num_objects": int(num_objects),
            "objects": [
                {"shape": o["shape"], "xs": o["xs"].tolist(), "ys": o["ys"].tolist()}
                for o in objects
            ],
        }
        return {
            "frames": torch.stack(frames),
            "meta": meta,
        }

    def generate_video_variants(self, num_variants: int = 3) -> list[dict]:
        """Generate multiple videos sharing the SAME trajectories but with different
        visual appearances (shapes, colors, sizes, geometries). Useful for testing
        action transfer — motion is identical, appearance differs.
        """
        cfg = self.cfg
        d = cfg.data_generation
        obj_probs = d.num_objects_probs
        counts, probs = list(obj_probs.keys()), list(obj_probs.values())
        num_objects = np.random.choice(counts, p=probs)
        shapes = list(d.shape_types)

        # Step 1: generate trajectories once
        trajs = [self._random_trajectory() for _ in range(num_objects)]

        # Step 2: generate N visual variants on the same trajectories
        videos = []
        for _ in range(num_variants):
            bg_color = random_bg_color()
            fg_colors = []
            objects = []
            for (xs, ys), st in zip(trajs, [None] * num_objects):
                st = st or shapes[np.random.randint(len(shapes))]
                tg_area = (
                    np.random.uniform(*d.object_area_range) * self.patch_pixel_area
                )
                fg = random_fg_color(
                    bg_color,
                    existing=fg_colors,
                    min_distance=d.color_distance_threshold,
                )
                fg_colors.append(fg)
                geom = self._make_geom(st, tg_area)
                objects.append(
                    {"shape": st, "xs": xs, "ys": ys, "fg_color": fg, "geom": geom}
                )

            frames = self._render_frames(
                objects, bg_color, cfg.data_generation.num_frames
            )
            videos.append(
                {
                    "frames": torch.stack(frames),
                    "meta": {
                        "num_objects": int(num_objects),
                        "objects": [
                            {
                                "shape": o["shape"],
                                "xs": o["xs"].tolist(),
                                "ys": o["ys"].tolist(),
                            }
                            for o in objects
                        ],
                    },
                }
            )
        return videos

    def _make_geom(self, shape_type: str, target_area: float) -> dict:
        if shape_type == "circle":
            ratio = np.random.uniform(0.2, 0.5)
            scale = math.sqrt(target_area / (math.pi * ratio))
            return {
                "rx": scale,
                "ry": ratio * scale,
                "angle": np.random.uniform(0, 360),
            }
        n_verts = 4 if shape_type == "square" else 3
        min_gap = 0.6 if n_verts == 3 else 0.35
        base_pts = []
        for _ in range(50):
            angles = sorted(np.random.uniform(0, 2 * math.pi, n_verts))
            gaps = [angles[i + 1] - angles[i] for i in range(n_verts - 1)]
            gaps.append(angles[0] + 2 * math.pi - angles[-1])
            if min(gaps) >= min_gap:
                for a in angles:
                    rr = np.random.uniform(0.5, 1.0)
                    base_pts.append((rr * math.cos(a), rr * math.sin(a)))
                break
        if not base_pts:
            for i in range(n_verts):
                a = 2 * math.pi * i / n_verts
                base_pts.append(
                    (
                        np.random.uniform(0.5, 0.8) * math.cos(a),
                        np.random.uniform(0.5, 0.8) * math.sin(a),
                    )
                )
        # Center at origin so centroid = trajectory position
        cx_m = sum(p[0] for p in base_pts) / n_verts
        cy_m = sum(p[1] for p in base_pts) / n_verts
        base_pts = [(x - cx_m, y - cy_m) for x, y in base_pts]
        scale = math.sqrt(target_area / polygon_area(base_pts))
        return {"points": [(x * scale, y * scale) for x, y in base_pts]}

    def _render_frames(
        self, objects: list[dict], bg_color: str, num_frames: int
    ) -> list[torch.Tensor]:
        frames = []
        for t in range(num_frames):
            render_objs = [
                {
                    "shape": o["shape"],
                    "cx": float(o["xs"][t]),
                    "cy": float(o["ys"][t]),
                    "fg_color": o["fg_color"],
                    "geom": o["geom"],
                }
                for o in objects
            ]
            frames.append(self.renderer.render_frame(render_objs, bg_color))
        return frames

    def save_video(self, output_dir: str | Path, video_id: int):
        """Generate a video and save as PNG frames + meta.json."""
        video = self.generate_video()
        frames = video["frames"]  # (T, 3, H, W)
        meta = video["meta"]
        T, C, H, W = frames.shape

        video_dir = Path(output_dir) / f"{video_id:07d}"
        video_dir.mkdir(parents=True, exist_ok=True)

        frame_list = []
        for t in range(T):
            fname = f"frame_{t:02d}.png"
            img = (frames[t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(img).save(video_dir / fname)
            frame_list.append({"file_path": fname, "w": W, "h": H})

        meta["frames"] = frame_list

        with open(video_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    def generate_dataset(
        self, num_videos: int | None = None, seed: int = 42
    ) -> List[dict]:
        import random

        n = num_videos or self.cfg.data_generation.num_videos
        np.random.seed(seed)
        random.seed(seed)
        videos = []
        for _ in range(n):
            videos.append(self.generate_video())
        return videos


def save_dataset(videos: List[dict], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(videos, str(path))
    print(f"Saved {len(videos)} videos to {path}")


def load_dataset(path: str) -> List[dict]:
    return torch.load(path, weights_only=False)
