"""Behavioral checks for trajectory parameters, paired factors, and data loaders."""

# ruff: noqa: E402

import copy
import hashlib
import json
from pathlib import Path
import random
import string
import sys
import tempfile
import unittest

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from src.data.generator import VideoGenerator, save_generated_video  # noqa: E402
from src.data.trajectories import (
    FAMILIES,
    TrajectorySampler,
    evaluate_trajectory,
)  # noqa: E402
from src.data.appearance import SHAPES, AppearanceSampler, validate_svg  # noqa: E402
from src.data.backgrounds import BackgroundSampler
from src.eval.probe_data import labels_from_metadata  # noqa: E402
from scripts.build_dataset import build_split, build_validate_split  # noqa: E402
from scripts.linear_probe import dataset_shape_classes  # noqa: E402
from train.data.datasets.synthetic import SyntheticDataset  # noqa: E402
from train.data.datasets.synthetic_transfer import (
    SyntheticTransferDataset,
)  # noqa: E402


class SyntheticDataChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load(ROOT / "configs/config.yaml")
        np.random.seed(20260910)
        random.seed(20260910)
        torch.set_num_threads(1)

    def test_all_curve_parameters_reconstruct_saved_centers(self):
        sampler = TrajectorySampler(self.cfg)
        for family in FAMILIES:
            for _ in range(15):
                x, y, motion = sampler.sample(family)
                xy = np.column_stack((x, y))
                self.assertTrue(np.isfinite(xy).all())
                self.assertGreaterEqual(
                    xy.min(), self.cfg.data_generation.margin - 1e-4
                )
                self.assertLessEqual(
                    xy.max(),
                    self.cfg.image_size - self.cfg.data_generation.margin + 1e-4,
                )
                np.testing.assert_allclose(xy, evaluate_trajectory(motion), atol=1e-5)
                self.assertGreater(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(), 1)

    def test_parabola_fallback_remains_quadratic(self):
        self.cfg.data_generation.g = 1000
        x, y, motion = TrajectorySampler(self.cfg).sample("parabola")
        self.assertTrue(motion["bounded_fallback"])
        np.testing.assert_allclose(
            np.diff(y.astype(np.float64), n=2),
            motion["parameters"]["g"],
            atol=4 * np.finfo(y.dtype).eps * self.cfg.image_size,
        )
        np.testing.assert_allclose(
            np.column_stack((x, y)), evaluate_trajectory(motion), atol=1e-5
        )
        _, _, second = TrajectorySampler(self.cfg).sample("parabola")
        self.assertNotEqual(motion["parameters"], second["parameters"])

    def test_active_shape_subset(self):
        self.cfg.data_generation.shape_types = ["circle", "text"]
        video = VideoGenerator(self.cfg).generate_video(num_objects=4)
        self.assertTrue(
            all(o["shape"] in {"circle", "text"} for o in video["meta"]["objects"])
        )

    def test_every_shape_renders_and_records_honest_labels(self):
        generator = VideoGenerator(self.cfg)
        for shape in SHAPES:
            video = generator.generate_video(
                shape, trajectory_type="linear", num_objects=1, background_type="image"
            )
            self.assertEqual(
                tuple(video["frames"].shape),
                (
                    self.cfg.data_generation.num_frames,
                    3,
                    self.cfg.image_size,
                    self.cfg.image_size,
                ),
            )
            obj = video["meta"]["objects"][0]
            self.assertGreater(obj["area"], 0)
            self.assertLessEqual(
                max(obj["sprite_size"]),
                np.ceil(
                    self.cfg.image_size
                    * self.cfg.data_generation.appearance.max_extent_fraction
                ),
            )
            self.assertNotIn("bg_color", video["meta"])
            if (
                shape == "svg"
                and self.cfg.data_generation.appearance.svg_color_mode == "preserve"
            ):
                self.assertNotIn("fg_color", obj)
                self.assertEqual(obj["appearance"]["color_mode"], "source")
            else:
                self.assertIn("fg_color", obj)
            background = (
                torch.from_numpy(video["background"].copy()).permute(2, 0, 1) / 255
            )
            self.assertGreater(float((video["frames"] - background).abs().sum()), 1)
            labels, count, _ = labels_from_metadata(
                video["meta"],
                [0, 3, 6, 9, 12, 15],
                4,
                list(self.cfg.data_generation.shape_types),
                4,
            )
            self.assertEqual(count, 1)
            self.assertTrue(np.isfinite(labels["area"]).all())
            self.assertTrue(np.isfinite(labels["shape"]).all())
            self.assertTrue(np.isnan(labels["background_rgb"]).all())

    def test_paired_motion_is_exact_and_appearance_changes(self):
        generator = VideoGenerator(self.cfg)
        for family in FAMILIES:
            videos = generator.generate_video_variants(
                3, trajectory_type=family, num_objects=4
            )
            first = videos[0]
            for other in videos[1:]:
                self.assertEqual(first["meta"]["motion_id"], other["meta"]["motion_id"])
                for a, b in zip(first["meta"]["objects"], other["meta"]["objects"]):
                    for key in ("object_id", "z_order", "xs", "ys", "motion"):
                        self.assertEqual(a[key], b[key])
                self.assertFalse(torch.equal(first["frames"], other["frames"]))
                self.assertNotEqual(
                    first["meta"]["background"], other["meta"]["background"]
                )

    def test_appearance_configuration_cannot_change_same_seed_motion(self):
        changed = copy.deepcopy(self.cfg)
        changed.data_generation.backgrounds.weights = {"solid": 1}
        changed.data_generation.appearance.svg_color_mode = "tint"
        results = []
        for cfg in (self.cfg, changed):
            np.random.seed(192)
            random.seed(192)
            results.append(VideoGenerator(cfg).generate_video()["meta"]["motion_id"])
        self.assertEqual(*results)

    def test_external_svg_and_background_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            (temp / "custom.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="60"><path d="M5 5 L75 30 L5 55 Z" fill="red"/></svg>'
            )
            Image.new("RGB", (96, 72), (40, 80, 120)).save(temp / "photo.jpg")
            self.cfg.data_generation.appearance.svg_dirs = [str(temp)]
            self.cfg.data_generation.appearance.svg_catalog = None
            self.cfg.data_generation.appearance.include_builtin_svg = False
            self.cfg.data_generation.backgrounds.image_dirs = [str(temp)]
            self.cfg.data_generation.backgrounds.image_catalog = None
            self.cfg.data_generation.appearance.svg_color_mode = "tint"
            video = VideoGenerator(self.cfg).generate_video(
                "svg", num_objects=1, background_type="image"
            )
            obj = video["meta"]["objects"][0]
            self.assertEqual(obj["appearance"]["asset_id"], "custom")
            self.assertEqual(
                obj["appearance"]["asset"]["sha256"],
                hashlib.sha256((temp / "custom.svg").read_bytes()).hexdigest(),
            )
            self.assertIn("fg_color", obj)
            save_generated_video(video, temp / "saved")
            saved = json.loads((temp / "saved/meta.json").read_text())
            self.assertEqual(len(saved["frames"]), 17)
            np.testing.assert_array_equal(
                np.asarray(Image.open(temp / "saved/background.png")),
                video["background"],
            )

    def test_worker_count_reproducibility_and_real_training_loaders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for workers in (1, 2):
                build_split(
                    self.cfg,
                    "train",
                    4,
                    991,
                    workers,
                    root / f"single{workers}",
                    "check single",
                )
                build_validate_split(
                    self.cfg,
                    "train",
                    2,
                    667,
                    workers,
                    root / f"paired{workers}",
                    2,
                    "check paired",
                )
            for kind in ("single", "paired"):
                first, second = root / f"{kind}1/train", root / f"{kind}2/train"
                files = list(first.rglob("meta.json")) + list(first.rglob("*.png"))
                for path in files:
                    self.assertEqual(
                        path.read_bytes(),
                        (second / path.relative_to(first)).read_bytes(),
                    )
            common = self.cfg.data.train.common_config
            flat = SyntheticDataset(common, DIR=str(root / "single1"))
            paired = SyntheticTransferDataset(common, DIR=str(root / "paired1"))
            self.assertEqual(len(flat.get_data(0, 6)["images"]), 6)
            item = paired.get_data(0, 6)
            self.assertEqual(len(item["images_a"]), 6)
            self.assertEqual(len(item["images_b"]), 6)
            self.assertNotEqual(item["variant_a"], item["variant_b"])
            # Test split propagation through BOTH builders, using only SVGs.
            svg_cfg = copy.deepcopy(self.cfg)
            svg_cfg.data_generation.appearance.shape_weights = {
                shape: int(shape == "svg") for shape in SHAPES
            }
            svg_cfg.data_generation.backgrounds.weights = {"image": 1}
            build_split(svg_cfg, "test", 2, 11, 1, root / "single1", "check SVG test")
            build_validate_split(
                svg_cfg, "test", 1, 12, 1, root / "paired1", 2, "check paired SVG test"
            )
            for kind in ("single", "paired"):
                train_manifest = json.loads(
                    (root / f"{kind}1/train/manifest.json").read_text()
                )
                test_manifest = json.loads(
                    (root / f"{kind}1/test/manifest.json").read_text()
                )
                train_ids = set(train_manifest["svg_inventory"]["asset_ids"])
                test_ids = set(test_manifest["svg_inventory"]["asset_ids"])
                self.assertTrue(train_ids and test_ids)
                self.assertFalse(train_ids & test_ids)
                train_bg_ids = set(
                    train_manifest["background_inventory"]["source_asset_ids"]
                )
                test_bg_ids = set(
                    test_manifest["background_inventory"]["source_asset_ids"]
                )
                self.assertTrue(train_bg_ids and test_bg_ids)
                self.assertFalse(train_bg_ids & test_bg_ids)
                for path in (root / f"{kind}1/test").rglob("meta.json"):
                    meta = json.loads(path.read_text())
                    self.assertEqual(meta["background"]["asset_split"], "test")
                    self.assertIn(meta["background"]["source_asset_id"], test_bg_ids)
                    for obj in meta["objects"]:
                        self.assertEqual(obj["shape"], "svg")
                        self.assertEqual(obj["appearance"]["asset_split"], "test")
                        self.assertIn(obj["appearance"]["asset_id"], test_ids)
            # A rich dataset defines classes even when probing a 3-class encoder.
            self.assertEqual(
                dataset_shape_classes(
                    root / "single1", ["circle", "square", "triangle"]
                ),
                list(self.cfg.data_generation.shape_types),
            )

    def test_svg_holdout_and_identity_preserve_motion(self):
        samplers = [
            AppearanceSampler(self.cfg, split=split) for split in ("train", "test")
        ]
        self.assertFalse(set(samplers[0].svg_files) & set(samplers[1].svg_files))
        for key in ("asset_id", "split_group", "alpha_sha256"):
            values = [
                {record[key] for record in s.svg_records.values()} for s in samplers
            ]
            self.assertTrue(all(values))
            self.assertFalse(values[0] & values[1])
        videos = []
        for split in ("train", "test"):
            np.random.seed(234)
            random.seed(234)
            video = VideoGenerator(self.cfg, split=split).generate_video(
                "svg", num_objects=4
            )
            videos.append(video)
            for obj in video["meta"]["objects"]:
                identity = obj["appearance"]
                self.assertTrue(identity["asset_id"].startswith("tabler-filled/"))
                self.assertEqual(identity["asset_split"], split)
                self.assertTrue(identity["semantic_category"])
                self.assertTrue(identity["semantic_category_source"])
                self.assertIn("fg_color", obj)
        self.assertEqual(videos[0]["meta"]["motion_id"], videos[1]["meta"]["motion_id"])
        self.assertFalse(torch.equal(videos[0]["frames"], videos[1]["frames"]))
        # Preserve remains available when a later experiment needs source colors.
        self.cfg.data_generation.appearance.svg_color_mode = "preserve"
        obj = VideoGenerator(self.cfg).generate_video("svg", num_objects=1)["meta"][
            "objects"
        ][0]
        self.assertEqual(obj["appearance"]["color_mode"], "source")
        self.assertNotIn("fg_color", obj)

    def test_background_source_holdout_and_augmentation_replay(self):
        samplers = [BackgroundSampler(self.cfg, split) for split in ("train", "test")]
        self.assertFalse(set(samplers[0].images) & set(samplers[1].images))
        for key in ("asset_id", "source_asset_id", "sha256"):
            values = [{entry[key] for entry in s.records.values()} for s in samplers]
            self.assertTrue(all(values))
            self.assertFalse(values[0] & values[1])
        for sampler in samplers:
            self.assertEqual(
                set(sampler.image_inventory()["counts_by_provider"]),
                {"wikimedia", "polyhaven", "ambientcg"},
            )
            # Exercise each provider's stored images through the actual sampler.
            for provider in ("wikimedia", "polyhaven", "ambientcg"):
                sampler.images = [
                    p for p, e in sampler.records.items() if e["provider"] == provider
                ]
                image, meta, _ = sampler.sample("image")
                self.assertEqual(meta["asset_split"], sampler.split)
                self.assertEqual(meta["provider"], provider)
                self.assertEqual(image.size, (self.cfg.image_size,) * 2)
                for key in ("source_url", "license", "asset_id"):
                    self.assertTrue(meta[key])
                with Image.open(ROOT / meta["asset"]["path"]) as source:
                    replay = ImageOps.exif_transpose(source).convert("RGB")
                replay = replay.crop(meta["crop_xyxy"]).resize(
                    image.size, Image.Resampling.LANCZOS
                )
                if meta["horizontal_flip"]:
                    replay = ImageOps.mirror(replay)
                replay = ImageEnhance.Brightness(replay).enhance(meta["brightness"])
                replay = ImageEnhance.Contrast(replay).enhance(meta["contrast"])
                replay = ImageEnhance.Color(replay).enhance(meta["saturation"])
                replay = replay.filter(ImageFilter.GaussianBlur(meta["blur_radius"]))
                np.testing.assert_array_equal(image, replay)
        # Extra directories must not silently reintroduce held-out files.
        self.cfg.data_generation.backgrounds.image_dirs = ["assets/backgrounds/images"]
        with self.assertRaisesRegex(ValueError, "held-out background"):
            BackgroundSampler(self.cfg)

    def test_character_catalog_covers_ascii_without_font_references(self):
        first = AppearanceSampler(self.cfg, split="train").text_inventory()
        second = AppearanceSampler(self.cfg, split="test").text_inventory()
        self.assertEqual(first, second)
        expected = set(string.ascii_letters + string.digits + string.punctuation)
        self.assertEqual(set(first["characters"]), expected)
        self.assertEqual(
            len(first["asset_ids"]),
            len(expected) * len(first["font_families"]) * len(first["font_weights"]),
        )
        catalog_path = ROOT / self.cfg.data_generation.appearance.text_catalog
        catalog = json.loads(catalog_path.read_text())
        for entry in catalog["assets"]:
            path = catalog_path.parent / entry["file"]
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"]
            )
            root = validate_svg(path.read_text())
            tags = {node.tag.rsplit("}", 1)[-1] for node in root.iter()}
            self.assertIn("path", tags)
            self.assertNotIn("text", tags)
            self.assertNotIn("image", tags)

    def test_character_punctuation_rendering_and_paired_motion(self):
        self.cfg.data_generation.shape_types = ["text"]
        self.cfg.data_generation.appearance.text_charsets = []
        for character in [
            "&",
            "<",
            ">",
            '"',
            "'",
            "\\",
            "$",
            "{",
            "}",
            "`",
            ".",
            ",",
            "@",
        ]:
            self.cfg.data_generation.appearance.texts = [character]
            video = VideoGenerator(self.cfg).generate_video(num_objects=1)
            obj = video["meta"]["objects"][0]
            self.assertEqual(obj["appearance"]["text"], character)
            self.assertEqual(obj["appearance"]["codepoint"], f"U+{ord(character):04X}")
            self.assertEqual(obj["appearance"]["asset_split"], "shared")
            self.assertNotIn("<text", obj["geom"]["svg_source"])
            # Fully opaque pixels must use the sampled foreground color, not
            # the default black of the source currentColor glyph.
            rgb = torch.tensor([int(obj["fg_color"][i : i + 2], 16) for i in (1, 3, 5)])
            pixels = (video["frames"].permute(0, 2, 3, 1) * 255).round().to(torch.int64)
            self.assertTrue(bool((pixels == rgb).all(dim=-1).any()))
        self.cfg.data_generation.appearance.texts = ["A", "a", "7", "&"]
        videos = VideoGenerator(self.cfg).generate_video_variants(3, num_objects=4)
        self.assertEqual(len({v["meta"]["motion_id"] for v in videos}), 1)
        self.assertFalse(torch.equal(videos[0]["frames"], videos[1]["frames"]))
        self.cfg.data_generation.appearance.texts = ["AI"]
        with self.assertRaisesRegex(ValueError, "catalog lacks"):
            VideoGenerator(self.cfg)
        # Existing configurations can still opt into font-rendered words.
        self.cfg.data_generation.appearance.text_catalog = None
        self.cfg.data_generation.appearance.font_families = ["DejaVu Sans"]
        obj = VideoGenerator(self.cfg).generate_video(num_objects=1)["meta"]["objects"][
            0
        ]
        self.assertEqual(obj["appearance"]["text"], "AI")
        self.assertIn("<text", obj["geom"]["svg_source"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
