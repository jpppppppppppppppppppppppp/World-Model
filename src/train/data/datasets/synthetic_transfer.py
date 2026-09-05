import json
import logging
import os
import os.path as osp
import random

import numpy as np

from train.data.base_dataset import BaseDataset
from train.data.data_utils import read_image_cv2


class SyntheticTransferDataset(BaseDataset):
    """Pairs two appearances that share the same underlying trajectory."""

    def __init__(
        self,
        common_config,
        split: str = "train",
        DIR: str | None = None,
        min_num_images: int = 10,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        super().__init__(common_config=common_config)

        if DIR is None:
            raise ValueError("DIR must be specified.")
        if split not in {"train", "test", "validate"}:
            raise ValueError(f"Invalid split: {split}")

        self.debug = common_config.debug
        self.inside_random = common_config.inside_random
        self.DIR = osp.join(DIR, split)
        self.min_num_images = min_num_images
        self.len_train = len_train if split == "train" else len_test

        self.data_store = {}
        manifest_path = osp.join(self.DIR, "manifest.json")
        if osp.isfile(manifest_path):
            self._load_manifest(manifest_path, split)
            index_source = "manifest"
        else:
            self._load_legacy_index()
            index_source = "per-variant meta.json"

        self.sequence_list = list(self.data_store)
        self.sequence_list_len = len(self.sequence_list)
        if self.sequence_list_len == 0:
            raise RuntimeError(
                f"No trajectory with at least two valid variants found in {self.DIR}"
            )

        logging.info(
            "%s: explicit-transfer trajectories=%d, dataset length=%d, index=%s",
            split.capitalize(),
            self.sequence_list_len,
            len(self),
            index_source,
        )

    def _load_manifest(self, manifest_path: str, split: str) -> None:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        if manifest.get("schema") != "worldmodel.synthetic_dataset":
            raise ValueError(f"Unsupported manifest schema in {manifest_path}")
        if (
            manifest.get("version") != 1
            or manifest.get("layout") != "trajectory_variants"
        ):
            raise ValueError(f"Unsupported transfer manifest in {manifest_path}")
        if manifest.get("split") not in {None, split}:
            raise ValueError(
                f"Manifest split {manifest.get('split')} does not match {split}"
            )

        frames = manifest.get("frame_files", [])
        variants = manifest.get("variants", [])
        if len(frames) < self.min_num_images:
            raise ValueError(
                f"Manifest has only {len(frames)} frames per variant, "
                f"but {self.min_num_images} are required"
            )
        if len(variants) < 2:
            raise ValueError(
                f"Transfer manifest must contain at least two variants: {manifest_path}"
            )

        trajectories = manifest.get("trajectories", [])
        if self.debug:
            trajectories = trajectories[:100]
        shared_frames = tuple(frames)
        self.data_store = {
            trajectory_name: {
                variant_name: shared_frames for variant_name in variants
            }
            for trajectory_name in trajectories
        }

    def _load_legacy_index(self) -> None:
        trajectory_names = sorted(os.listdir(self.DIR))
        if self.debug:
            trajectory_names = trajectory_names[:100]

        for trajectory_name in trajectory_names:
            trajectory_dir = osp.join(self.DIR, trajectory_name)
            if not osp.isdir(trajectory_dir):
                continue

            variants = {}
            for variant_name in sorted(os.listdir(trajectory_dir)):
                variant_dir = osp.join(trajectory_dir, variant_name)
                metadata_path = osp.join(variant_dir, "meta.json")
                if not variant_name.startswith("variant_") or not osp.isfile(
                    metadata_path
                ):
                    continue
                with open(metadata_path, "r") as f:
                    frames = json.load(f)["frames"]
                if len(frames) >= self.min_num_images:
                    variants[variant_name] = frames

            if len(variants) >= 2:
                self.data_store[trajectory_name] = variants

    @staticmethod
    def _sample_frame_ids(num_frames: int, img_per_seq: int) -> list[int]:
        if num_frames < img_per_seq:
            raise ValueError(
                f"Sequence has {num_frames} frames, but {img_per_seq} are required."
            )
        if img_per_seq == 1:
            return [random.randrange(num_frames)]

        max_stride = max(1, (num_frames - 1) // (img_per_seq - 1))
        stride = random.randint(1, max_stride)
        max_offset = num_frames - (img_per_seq - 1) * stride - 1
        offset = random.randint(0, max(0, max_offset))
        return [offset + i * stride for i in range(img_per_seq)]

    def _read_variant(
        self,
        trajectory_name: str,
        variant_name: str,
        metadata: list[dict],
        ids: list[int],
        target_image_shape: np.ndarray,
    ) -> list[np.ndarray]:
        images = []
        for frame_id in ids:
            frame_path = osp.join(
                self.DIR,
                trajectory_name,
                variant_name,
                (
                    metadata[frame_id]
                    if isinstance(metadata[frame_id], str)
                    else metadata[frame_id]["file_path"]
                ),
            )
            image = read_image_cv2(frame_path)
            if image is None:
                raise RuntimeError(f"Failed to read image: {frame_path}")
            images.append(self.process_one_image(image, target_image_shape))
        return images

    def get_data(
        self,
        seq_index: int = 0,
        img_per_seq: int = 10,
        aspect_ratio: float = 1.0,
    ) -> dict:
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        else:
            seq_index %= self.sequence_list_len

        trajectory_name = self.sequence_list[seq_index]
        variants = self.data_store[trajectory_name]
        variant_a, variant_b = random.sample(list(variants), 2)
        metadata_a = variants[variant_a]
        metadata_b = variants[variant_b]
        ids = self._sample_frame_ids(
            min(len(metadata_a), len(metadata_b)), img_per_seq
        )
        target_image_shape = self.get_target_shape(aspect_ratio)

        return {
            "seq_name": trajectory_name,
            "variant_a": variant_a,
            "variant_b": variant_b,
            "ids": ids,
            "images_a": self._read_variant(
                trajectory_name, variant_a, metadata_a, ids, target_image_shape
            ),
            "images_b": self._read_variant(
                trajectory_name, variant_b, metadata_b, ids, target_image_shape
            ),
            "self_supervised": False,
        }
