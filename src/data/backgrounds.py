"""Static per-video backgrounds, with original-source train/test holdouts."""

from collections import Counter
import json
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .appearance import asset_identity, find_assets, resolve_asset_path
from .svg_renderer import random_bg_color
from .trajectories import weighted_choice


class BackgroundSampler:
    def __init__(self, cfg, split="train"):
        if split not in ("train", "test"):
            raise ValueError("Background asset split must be train or test")
        self.split = split
        self.size = int(cfg.image_size)
        self.options = cfg.data_generation.get("backgrounds", {})
        self.weights = self.options.get("weights", {"solid": 1})
        if set(self.weights) - {"solid", "procedural", "image"}:
            raise ValueError("Background types are solid, procedural, and image")
        shared_files = find_assets(
            self.options.get("image_dirs", []),
            {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
        )
        self.records = {}
        self.catalog = None
        catalog_file = self.options.get("image_catalog")
        if catalog_file:
            path = resolve_asset_path(catalog_file)
            catalog = json.loads(path.read_text())
            if (
                catalog.get("schema") != "worldmodel.background_assets"
                or catalog.get("version") != 1
            ):
                raise ValueError(f"Unsupported background catalog: {path}")
            self.catalog = asset_identity(path)
            seen_ids, seen_paths, source_splits, hash_splits = set(), set(), {}, {}
            for entry in catalog["assets"]:
                image_path = (path.parent / entry["file"]).resolve()
                if (
                    not image_path.is_relative_to(path.parent)
                    or not image_path.is_file()
                ):
                    raise ValueError(f"Missing or invalid background: {image_path}")
                if entry["asset_id"] in seen_ids or image_path in seen_paths:
                    raise ValueError(
                        "Background catalog contains duplicate IDs or paths"
                    )
                seen_ids.add(entry["asset_id"])
                seen_paths.add(image_path)
                asset_split = entry["split"]
                if asset_split not in ("train", "test"):
                    raise ValueError("Background catalog requires train/test splits")
                for mapping, key in (
                    (source_splits, entry["source_asset_id"]),
                    (hash_splits, entry["sha256"]),
                ):
                    if mapping.setdefault(key, asset_split) != asset_split:
                        raise ValueError(
                            "The same background source/image occurs in train and test"
                        )
                if asset_split == split:
                    self.records[image_path] = entry
                elif image_path in shared_files:
                    raise ValueError(
                        "image_dirs includes a held-out background; use image_catalog alone"
                    )
        self.images = sorted(set(shared_files) | set(self.records))
        if self.weights.get("image", 0) > 0 and not self.images:
            raise ValueError(
                "Image backgrounds enabled but image_catalog/image_dirs contains no images"
            )
        self.identities = {}
        self.ranges = {}
        for name, default in {
            "crop_scale_range": [1.0, 1.0],
            "brightness_range": [0.8, 1.1],
            "contrast_range": [1.0, 1.0],
            "saturation_range": [1.0, 1.0],
            "blur_radius_range": [0.0, 0.5],
        }.items():
            values = list(self.options.get(name, default))
            if (
                len(values) != 2
                or not np.isfinite(values).all()
                or not 0 <= values[0] <= values[1]
            ):
                raise ValueError(f"Invalid background {name}: {values}")
            if name == "crop_scale_range" and not 0 < values[0] <= values[1] <= 1:
                raise ValueError("crop_scale_range must be within (0, 1]")
            self.ranges[name] = values

    def image_inventory(self):
        return {
            "catalog": self.catalog,
            "split": self.split,
            "asset_ids": sorted(entry["asset_id"] for entry in self.records.values()),
            "source_asset_ids": sorted(
                {entry["source_asset_id"] for entry in self.records.values()}
            ),
            "counts_by_provider": dict(
                Counter(entry["provider"] for entry in self.records.values())
            ),
            "catalog_image_count": len(self.records),
            "shared_image_count": len(set(self.images) - set(self.records)),
            "total_image_count": len(self.images),
        }

    def sample(self, kind=None):
        kind = kind or weighted_choice(self.weights)
        size = self.size
        meta = {"kind": kind, "static_within_video": True}
        if kind == "solid":
            color = random_bg_color()
            image = Image.new("RGB", (size, size), color)
            meta["color"] = color
        elif kind == "procedural":
            seed = int(np.random.randint(0, 2**31))
            rng = np.random.default_rng(seed)
            pattern = str(rng.choice(["gradient", "stripes", "checker", "noise"]))
            yy, xx = np.mgrid[0:size, 0:size] / size
            colors = rng.uniform(0.1, 0.85, (2, 3))
            frequency = int(rng.integers(2, 7))
            if pattern == "gradient":
                mix = (xx + yy) / 2
            elif pattern == "stripes":
                mix = 0.5 + 0.5 * np.sin(2 * np.pi * frequency * (xx + yy))
            elif pattern == "checker":
                mix = (np.floor(xx * frequency) + np.floor(yy * frequency)) % 2
            else:
                mix = rng.uniform(0, 1, (size, size))
            rgb = colors[0] + mix[..., None] * (colors[1] - colors[0])
            rgb += rng.normal(0, 0.025, rgb.shape)
            image = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))
            meta.update(
                seed=seed, pattern=pattern, colors=colors.tolist(), frequency=frequency
            )
        elif kind == "image":
            if not self.images:
                raise ValueError("No background image assets configured")
            path = self.images[int(np.random.randint(len(self.images)))]
            entry = self.records.get(path)
            if path not in self.identities:
                identity = asset_identity(path)
                if entry and identity["sha256"] != entry["sha256"]:
                    raise ValueError(f"Background checksum mismatch: {path}")
                self.identities[path] = identity
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            w, h = image.size
            crop_scale = float(np.random.uniform(*self.ranges["crop_scale_range"]))
            side = max(1, round(min(w, h) * crop_scale))
            left = int(np.random.randint(w - side + 1))
            top = int(np.random.randint(h - side + 1))
            crop = [left, top, left + side, top + side]
            image = image.crop(crop).resize((size, size), Image.Resampling.LANCZOS)
            flip = (
                bool(np.random.randint(2))
                if self.options.get("horizontal_flip", True)
                else False
            )
            if flip:
                image = ImageOps.mirror(image)
            brightness = float(np.random.uniform(*self.ranges["brightness_range"]))
            contrast = float(np.random.uniform(*self.ranges["contrast_range"]))
            saturation = float(np.random.uniform(*self.ranges["saturation_range"]))
            blur = float(np.random.uniform(*self.ranges["blur_radius_range"]))
            image = ImageEnhance.Brightness(image).enhance(brightness)
            image = ImageEnhance.Contrast(image).enhance(contrast)
            image = ImageEnhance.Color(image).enhance(saturation)
            if blur:
                image = image.filter(ImageFilter.GaussianBlur(blur))
            meta.update(
                asset=self.identities[path],
                asset_split=entry["split"] if entry else "shared",
                original_size=[w, h],
                crop_xyxy=crop,
                crop_scale=crop_scale,
                horizontal_flip=flip,
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                blur_radius=blur,
            )
            if entry:
                meta.update(
                    {
                        key: entry[key]
                        for key in (
                            "asset_id",
                            "source_asset_id",
                            "provider",
                            "category",
                            "source_url",
                            "author",
                            "license",
                            "license_url",
                        )
                    }
                )
                meta["catalog"] = self.catalog
        else:
            raise ValueError(f"Unsupported background type: {kind}")
        mean = np.asarray(image).mean(axis=(0, 1))
        meta["mean_rgb"] = (mean / 255).tolist()
        meta["file_path"] = "background.png"
        reference_color = "#" + "".join(f"{int(round(c)):02x}" for c in mean)
        return image, meta, reference_color
