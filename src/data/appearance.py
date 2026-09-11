"""Geometric shapes, self-contained SVG assets, and SVG text appearances."""

import hashlib
import html
import json
import math
from pathlib import Path
import re

import numpy as np
from defusedxml.ElementTree import fromstring

from .trajectories import weighted_choice
from .characters import character_class, text_vocabulary

ROOT = Path(__file__).resolve().parents[2]
SHAPES = (
    "circle",
    "square",
    "triangle",
    "pentagon",
    "hexagon",
    "star",
    "cross",
    "heart",
    "crescent",
    "svg",
    "text",
)


def resolve_asset_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def find_assets(directories, suffixes):
    found = set()
    for directory in directories:
        path = resolve_asset_path(directory)
        if not path.is_dir():
            raise ValueError(f"Asset directory does not exist: {path}")
        found.update(
            p.resolve()
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in suffixes
        )
    return sorted(found)


def asset_identity(path):
    try:
        name = str(path.relative_to(ROOT))
    except ValueError:
        name = str(path)
    return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def svg_document(body, width=100, height=100):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{body}</svg>'


def validate_svg(source, label="SVG"):
    root = fromstring(source)
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError(f"Expected an SVG root in {label}")
    # Rendering workers accept self-contained SVGs. No implicit remote requests
    # or extra local file dependencies are introduced by an asset.
    for node in root.iter():
        for name, value in node.attrib.items():
            if name.rsplit("}", 1)[-1] == "href" and not value.startswith(
                ("#", "data:")
            ):
                raise ValueError(
                    f"External SVG reference in {label}: embed resources as data URIs"
                )
        values = " ".join(node.attrib.values()) + " " + (node.text or "")
        for match in re.findall(r"url\(\s*['\"]?([^)'\"]+)", values):
            if not match.startswith(("#", "data:")):
                raise ValueError(f"External SVG style reference in {label}")
    return root


class AppearanceSampler:
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        if split not in ("train", "test"):
            raise ValueError("SVG asset split must be train or test")
        self.split = split
        self.options = cfg.data_generation.get("appearance", {})
        self.shapes = list(cfg.data_generation.shape_types)
        if set(self.shapes) - set(SHAPES) or not self.shapes:
            raise ValueError(f"Supported shapes are {SHAPES}; got {self.shapes}")
        configured_weights = self.options.get("shape_weights", {})
        if set(configured_weights) - set(SHAPES):
            raise ValueError("Unknown shape in appearance.shape_weights")
        self.weights = {name: configured_weights.get(name, 1) for name in self.shapes}
        dirs = list(self.options.get("svg_dirs", []))
        if "svg" in self.shapes and self.options.get("include_builtin_svg", True):
            dirs.append(str(ROOT / "assets/synthetic/svg"))
        shared_files = find_assets(dirs, {".svg"})
        self.svg_records = {}
        self.svg_catalog = None
        catalog_file = self.options.get("svg_catalog")
        if "svg" in self.shapes and catalog_file:
            path = resolve_asset_path(catalog_file)
            catalog = json.loads(path.read_text())
            if (
                catalog.get("schema") != "worldmodel.svg_assets"
                or catalog.get("version") != 1
            ):
                raise ValueError(f"Unsupported SVG asset catalog: {path}")
            self.svg_catalog = asset_identity(path)
            seen_ids, seen_paths = set(), set()
            for entry in catalog["assets"]:
                asset_path = (path.parent / entry["file"]).resolve()
                if (
                    not asset_path.is_relative_to(path.parent)
                    or not asset_path.is_file()
                ):
                    raise ValueError(f"Missing or invalid catalog SVG: {asset_path}")
                if entry["asset_id"] in seen_ids or asset_path in seen_paths:
                    raise ValueError(
                        "SVG catalog contains duplicate asset IDs or paths"
                    )
                seen_ids.add(entry["asset_id"])
                seen_paths.add(asset_path)
                if entry["split"] not in ("train", "test"):
                    raise ValueError("SVG catalog entries require train/test splits")
                if entry["split"] == split:
                    self.svg_records[asset_path] = entry
                elif asset_path in shared_files:
                    raise ValueError(
                        "svg_dirs includes a held-out catalog asset; use svg_catalog alone"
                    )
        self.svg_files = sorted(set(shared_files) | set(self.svg_records))
        if "svg" in self.shapes and not self.svg_files:
            raise ValueError("shape_types includes svg but no SVG assets were found")
        self.svg_cache = {}
        self.texts = []
        self.text_fonts = []
        self.text_weights = []
        self.text_records = {}
        self.text_catalog = None
        if "text" in self.shapes:
            self._init_text_assets()

    def _init_text_assets(self):
        self.texts = text_vocabulary(self.options)
        self.text_fonts = list(
            dict.fromkeys(self.options.get("font_families", ["DejaVu Sans"]))
        )
        self.text_weights = list(
            dict.fromkeys(self.options.get("font_weights", ["normal", "bold"]))
        )
        if not self.text_fonts or not self.text_weights:
            raise ValueError("Text requires nonempty font_families and font_weights")
        catalog_file = self.options.get("text_catalog")
        if not catalog_file:
            return
        path = resolve_asset_path(catalog_file)
        catalog = json.loads(path.read_text())
        if (
            catalog.get("schema") != "worldmodel.character_assets"
            or catalog.get("version") != 1
        ):
            raise ValueError(f"Unsupported character asset catalog: {path}")
        self.text_catalog = asset_identity(path)
        records, ids, paths = {}, set(), set()
        for entry in catalog["assets"]:
            asset_path = (path.parent / entry["file"]).resolve()
            if not asset_path.is_relative_to(path.parent) or not asset_path.is_file():
                raise ValueError(f"Missing or invalid character SVG: {asset_path}")
            key = (entry["text"], entry["font_family"], entry["font_weight"])
            if key in records or entry["asset_id"] in ids or asset_path in paths:
                raise ValueError(
                    "Character catalog contains duplicate glyphs, IDs or paths"
                )
            records[key] = (asset_path, entry)
            ids.add(entry["asset_id"])
            paths.add(asset_path)
        for text in self.texts:
            for font in self.text_fonts:
                for weight in self.text_weights:
                    key = (text, font, weight)
                    if key not in records:
                        raise ValueError(
                            f"Character catalog lacks {key!r}; regenerate assets or restrict the vocabulary"
                        )
                    self.text_records[key] = records[key]

    def _read_svg_asset(self, path, expected_hash=None):
        if path not in self.svg_cache:
            source = path.read_text(encoding="utf-8")
            validate_svg(source, str(path))
            asset = asset_identity(path)
            if expected_hash and asset["sha256"] != expected_hash:
                raise ValueError(f"SVG differs from its catalog checksum: {path}")
            self.svg_cache[path] = source, asset
        return self.svg_cache[path]

    def text_inventory(self):
        return {
            "catalog": self.text_catalog,
            "split_policy": "shared characters and font faces across train and test",
            "characters": self.texts,
            "font_families": self.text_fonts,
            "font_weights": self.text_weights,
            "asset_ids": [
                record["asset_id"] for _, record in self.text_records.values()
            ],
        }

    def svg_inventory(self):
        """Record the actual asset vocabulary used by a dataset split."""
        return {
            "split": self.split,
            "catalog": self.svg_catalog,
            "asset_ids": [
                self.svg_records[p]["asset_id"] if p in self.svg_records else p.stem
                for p in self.svg_files
            ],
        }

    def sample(self, fg_color, target_area, shape=None):
        shape = shape or weighted_choice(self.weights)
        if shape not in SHAPES:
            raise ValueError(f"Unsupported shape: {shape}")
        identity = {"category": shape, "color_mode": "uniform"}
        angle = float(np.random.uniform(-180, 180))
        if shape == "svg":
            path = self.svg_files[int(np.random.randint(len(self.svg_files)))]
            source, asset = self._read_svg_asset(
                path, self.svg_records.get(path, {}).get("sha256")
            )
            identity.update(asset=asset, asset_id=path.stem)
            if path in self.svg_records:
                record = self.svg_records[path]
                identity.update(
                    asset_id=record["asset_id"],
                    asset_name=record["name"],
                    asset_split=record["split"],
                    asset_split_group=record["split_group"],
                    semantic_category=record.get("category"),
                    semantic_category_source=record.get("category_source"),
                    tags=record.get("tags", []),
                    catalog=self.svg_catalog,
                )
            mode = self.options.get("svg_color_mode", "preserve")
            if mode == "preserve":
                identity["color_mode"] = "source"
            elif mode == "tint":
                # Applied to the rendered alpha mask, including gradients and
                # embedded pixels; this guarantees a uniform foreground label.
                identity["color_mode"] = "uniform"
            else:
                raise ValueError("svg_color_mode must be preserve or tint")
        elif shape == "text":
            if not self.texts:
                self._init_text_assets()
            text = self.texts[int(np.random.randint(len(self.texts)))]
            font = self.text_fonts[int(np.random.randint(len(self.text_fonts)))]
            weight = self.text_weights[int(np.random.randint(len(self.text_weights)))]
            angle = float(
                np.random.uniform(*self.options.get("text_angle_range", [-25, 25]))
            )
            identity.update(
                text=text,
                font_family=font,
                font_weight=weight,
                character_class=character_class(text),
            )
            if self.text_catalog:
                path, record = self.text_records[(text, font, weight)]
                source, asset = self._read_svg_asset(path, record["sha256"])
                identity.update(
                    asset=asset,
                    asset_id=record["asset_id"],
                    codepoint=record["codepoint"],
                    glyph_name=record["glyph_name"],
                    font_id=record["font_id"],
                    font_axes=record.get("font_axes", {}),
                    asset_split="shared",
                    catalog=self.text_catalog,
                )
            else:
                source = svg_document(
                    f'<text x="10" y="82" font-size="80" font-family="{html.escape(font, quote=True)}" font-weight="{weight}" fill="{fg_color}">{html.escape(text)}</text>',
                    width=max(100, 100 * len(text)),
                )
        elif shape == "circle":
            ry = float(np.random.uniform(22, 46))
            identity["ellipse_ratio"] = ry / 46
            source = svg_document(
                f'<ellipse cx="50" cy="50" rx="46" ry="{ry}" fill="{fg_color}"/>'
            )
        elif shape in ("square", "triangle", "pentagon", "hexagon", "star"):
            n = {"square": 4, "triangle": 3, "pentagon": 5, "hexagon": 6, "star": 10}[
                shape
            ]
            radii = np.full(n, 46.0)
            if shape == "star":
                radii[1::2] *= np.random.uniform(0.35, 0.6)
            points = [
                (
                    50 + r * math.cos(2 * math.pi * i / n - math.pi / 2),
                    50 + r * math.sin(2 * math.pi * i / n - math.pi / 2),
                )
                for i, r in enumerate(radii)
            ]
            identity["vertices"] = n
            source = svg_document(
                '<polygon points="'
                + " ".join(f"{x:.5f},{y:.5f}" for x, y in points)
                + f'" fill="{fg_color}"/>'
            )
        elif shape == "cross":
            source = svg_document(
                f'<path d="M35 5 H65 V35 H95 V65 H65 V95 H35 V65 H5 V35 H35 Z" fill="{fg_color}"/>'
            )
        elif shape == "heart":
            source = svg_document(
                f'<path d="M50 91 C40 80 5 57 5 30 C5 2 38 0 50 24 C62 0 95 2 95 30 C95 57 60 80 50 91 Z" fill="{fg_color}"/>'
            )
        else:
            source = svg_document(
                f'<path d="M72 8 A45 45 0 1 0 72 92 A47 47 0 0 1 72 8 Z" fill="{fg_color}"/>'
            )
        # SVG source is embedded in metadata: custom assets remain replayable if
        # their original directory is moved, while asset hashes retain identity.
        geom = {
            "svg_source": source,
            "target_area": float(target_area),
            "angle": angle,
            "max_extent": float(
                self.options.get("max_extent_fraction", 0.7) * self.cfg.image_size
            ),
            "tint": (
                fg_color
                if (shape == "svg" and identity["color_mode"] == "uniform")
                or (shape == "text" and self.text_catalog is not None)
                else None
            ),
        }
        result = {"shape": shape, "appearance": identity, "geom": geom}
        if identity["color_mode"] == "uniform":
            result["fg_color"] = fg_color
        return result
