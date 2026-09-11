"""
SVG-based 2D shape renderer. Stateless — renders whatever geometry it receives.
"""

from typing import Tuple, List
import io
import math
import random
import colorsys
import cairosvg
import svgwrite
import torch
import numpy as np
from PIL import Image
from functools import lru_cache


def random_bg_color() -> str:
    """Sample a low-saturation background color (dark or light)."""
    v = random.choice([0.12, 0.18, 0.85, 0.92])
    r, g, b = colorsys.hsv_to_rgb(random.random(), random.uniform(0.02, 0.15), v)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def _hex_to_rgb(hex_str: str) -> Tuple[float, float, float]:
    return (
        int(hex_str[1:3], 16) / 255.0,
        int(hex_str[3:5], 16) / 255.0,
        int(hex_str[5:7], 16) / 255.0,
    )


def _rgb_distance(h1: str, h2: str) -> float:
    """Euclidean distance in RGB space, normalized to [0, 1]."""
    r1, g1, b1 = _hex_to_rgb(h1)
    r2, g2, b2 = _hex_to_rgb(h2)
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def random_fg_color(
    bg_hex: str,
    existing: List[str] | None = None,
    min_distance: float = 0.35,
    max_attempts: int = 500,
) -> str:
    """Sample a foreground color with guaranteed distance from background and existing colors."""
    existing = existing or []
    r, g, b = _hex_to_rgb(bg_hex)
    bg_v = 0.299 * r + 0.587 * g + 0.114 * b

    for _ in range(max_attempts):
        fg_v = random.uniform(0.70, 0.95) if bg_v < 0.5 else random.uniform(0.18, 0.40)
        fr, fg, fb = colorsys.hsv_to_rgb(
            random.random(), random.uniform(0.5, 1.0), fg_v
        )
        fg_hex = f"#{int(fr * 255):02x}{int(fg * 255):02x}{int(fb * 255):02x}"
        if _rgb_distance(bg_hex, fg_hex) < min_distance:
            continue
        if any(_rgb_distance(fg_hex, e) < min_distance for e in existing):
            continue
        return fg_hex

    # Fallback
    v = 0.95 if bg_v < 0.5 else 0.2
    fr, fg, fb = colorsys.hsv_to_rgb(random.random(), 1.0, v)
    return f"#{int(fr * 255):02x}{int(fg * 255):02x}{int(fb * 255):02x}"


def polygon_area(pts: List[Tuple[float, float]]) -> float:
    """Shoelace formula."""
    n = len(pts)
    a = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


class SvgRenderer:
    """Render 2D shapes to RGB tensors via SVG."""

    def __init__(self, image_size: int = 64):
        self.size = image_size

    @staticmethod
    @lru_cache(maxsize=256)
    def _sprite(svg_source, target_area, angle, max_extent, tint):
        """Rasterize an appearance once; reuse it at every trajectory position."""
        if target_area <= 0 or max_extent <= 0:
            raise ValueError("Object area and maximum extent must be positive")
        png = cairosvg.svg2png(bytestring=svg_source.encode("utf-8"), output_width=256)
        sprite = Image.open(io.BytesIO(png)).convert("RGBA")
        bbox = sprite.getchannel("A").getbbox()
        if bbox is None:
            raise ValueError("SVG rendered an empty object; check its geometry/font")
        sprite = sprite.crop(bbox)
        if tint is not None:
            colored = Image.new("RGBA", sprite.size, tint)
            colored.putalpha(sprite.getchannel("A"))
            sprite = colored
        if angle:
            sprite = sprite.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=True
            )
            sprite = sprite.crop(sprite.getchannel("A").getbbox())
        area = np.asarray(sprite.getchannel("A"), dtype=float).sum() / 255
        factor = min(math.sqrt(target_area / area), max_extent / max(sprite.size))
        size = tuple(max(1, int(round(d * factor))) for d in sprite.size)
        sprite = sprite.resize(size, Image.Resampling.LANCZOS)
        return sprite

    def prepare_sprite(self, obj):
        geom = obj["geom"]
        return self._sprite(
            geom["svg_source"],
            geom["target_area"],
            geom["angle"],
            geom["max_extent"],
            geom.get("tint"),
        )

    def object_measurements(self, obj):
        sprite = self.prepare_sprite(obj)
        return {
            "area": float(np.asarray(sprite.getchannel("A"), dtype=float).sum() / 255),
            "area_definition": "unoccluded_raster_alpha_sum_pixels",
            "sprite_size": list(sprite.size),
            "position_anchor": "sprite_bbox_center",
        }

    def _render_svg_to_tensor(self, dwg: svgwrite.Drawing) -> torch.Tensor:
        svg_str = dwg.tostring()
        png = cairosvg.svg2png(
            bytestring=svg_str.encode(),
            output_width=self.size,
            output_height=self.size,
        )
        img = Image.open(io.BytesIO(png)).convert("RGB")
        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def render_frame(
        self,
        objects: List[dict],
        bg_color: str | None = None,
        background: Image.Image | None = None,
    ) -> torch.Tensor:
        """Render all objects onto one frame.
        Each object dict: {shape, cx, cy, fg_color, geom}.
        geom:
          - circle: {rx, ry, angle}
          - square/triangle: {points: [(cx_relative, cy_relative), ...]}
        Returns [3, H, W] tensor.
        """
        if background is not None or any(
            "svg_source" in obj["geom"] for obj in objects
        ):
            canvas = (
                background
                if background is not None
                else Image.new("RGB", (self.size, self.size), bg_color or "#ffffff")
            ).convert("RGBA")
            if canvas.size != (self.size, self.size):
                raise ValueError("Background image must match configured frame size")
            for obj in objects:
                sprite = self.prepare_sprite(obj)
                # Subpixel placement keeps the analytic motion smooth instead
                # of rounding centers to the nearest pixel at each frame.
                layer = sprite.transform(
                    canvas.size,
                    Image.Transform.AFFINE,
                    (
                        1,
                        0,
                        sprite.width / 2 - obj["cx"],
                        0,
                        1,
                        sprite.height / 2 - obj["cy"],
                    ),
                    resample=Image.Resampling.BICUBIC,
                )
                canvas = Image.alpha_composite(canvas, layer)
            array = np.asarray(canvas.convert("RGB"), dtype=np.float32) / 255
            return torch.from_numpy(array).permute(2, 0, 1)

        # Legacy direct geometry API, retained for existing visualization code.
        dwg = svgwrite.Drawing(size=(self.size, self.size))
        dwg.add(dwg.rect(insert=(0, 0), size=(self.size, self.size), fill=bg_color))

        for obj in objects:
            fg = obj["fg_color"]
            geom = obj["geom"]

            if obj["shape"] == "circle":
                ell = dwg.ellipse(
                    center=(obj["cx"], obj["cy"]),
                    r=(geom["rx"], geom["ry"]),
                    fill=fg,
                )
                if geom["angle"] != 0:
                    ell.rotate(geom["angle"], center=(obj["cx"], obj["cy"]))
                dwg.add(ell)
            else:
                pts = [(obj["cx"] + p[0], obj["cy"] + p[1]) for p in geom["points"]]
                dwg.add(dwg.polygon(points=pts, fill=fg))

        return self._render_svg_to_tensor(dwg)
