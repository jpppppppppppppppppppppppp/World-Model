import json
import os.path as osp
import os
import logging

import random
import numpy as np

from train.data.base_dataset import BaseDataset
from train.data.data_utils import read_image_cv2


class SyntheticDataset(BaseDataset):
    def __init__(
        self,
        common_config,
        split: str = "train",
        DIR: str = None,
        min_num_images: int = 10,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        """
        Initialize the SyntheticDataset.

        Args:
            cfg: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            DIR (str): Directory path to synthetic data.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
        Raises:
            ValueError: If DIR is not specified.
        """
        super().__init__(common_config=common_config)

        self.debug = common_config.debug
        self.inside_random = common_config.inside_random

        if DIR is None:
            raise ValueError("DIR must be specified.")
        if split not in {"train", "test", "validate"}:
            raise ValueError(f"Invalid split: {split}")

        DIR = osp.join(DIR, split)
        logging.info(f"DIR is {DIR}")
        self.DIR = DIR

        if split == "train":
            self.len_train = len_train
        else:
            self.len_train = len_test

        self.invalid_sequence = []
        self.category_map = {}
        self.data_store = {}
        self.seqlen = None
        self.min_num_images = min_num_images

        manifest_path = osp.join(DIR, "manifest.json")
        if osp.isfile(manifest_path):
            total_frame_num = self._load_manifest(manifest_path, split)
            index_source = "manifest"
        else:
            total_frame_num = self._load_legacy_index(DIR)
            index_source = "per-sequence meta.json"

        self.sequence_list = list(self.data_store.keys())
        self.sequence_list_len = len(self.sequence_list)
        self.total_frame_num = total_frame_num
        if self.sequence_list_len == 0:
            raise RuntimeError(f"No valid synthetic sequences found in {self.DIR}")

        status = split.capitalize()
        logging.info(
            f"{status}: Synthetic Data size: {self.sequence_list_len} "
            f"(index={index_source})"
        )
        logging.info(
            f"{status}: Synthetic Data total frames size: {self.total_frame_num}"
        )
        logging.info(f"{status}: Synthetic Data dataset length: {len(self)}")

    def _load_manifest(self, manifest_path: str, split: str) -> int:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        if manifest.get("schema") != "worldmodel.synthetic_dataset":
            raise ValueError(f"Unsupported manifest schema in {manifest_path}")
        if manifest.get("version") != 1 or manifest.get("layout") != "single":
            raise ValueError(f"Unsupported single-video manifest in {manifest_path}")
        if manifest.get("split") not in {None, split}:
            raise ValueError(
                f"Manifest split {manifest.get('split')} does not match {split}"
            )

        frames = manifest.get("frame_files", [])
        if len(frames) < self.min_num_images:
            raise ValueError(
                f"Manifest has only {len(frames)} frames per sequence, "
                f"but {self.min_num_images} are required"
            )
        sequences = manifest.get("sequences", [])
        if self.debug:
            sequences = sequences[:100]
        shared_frames = tuple(frames)
        self.data_store = {name: shared_frames for name in sequences}
        return len(sequences) * len(shared_frames)

    def _load_legacy_index(self, directory: str) -> int:
        category = sorted(os.listdir(directory))
        if self.debug:
            category = category[:100]

        total_frame_num = 0
        for c in category:
            anno_file_path = osp.join(directory, c, "meta.json")
            if not osp.exists(anno_file_path):
                continue
            with open(anno_file_path, "r") as f:
                seq_data = json.load(f)["frames"]
            if len(seq_data) < self.min_num_images:
                continue

            total_frame_num += len(seq_data)
            self.data_store[c] = seq_data
        return total_frame_num

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific sequence.

        Args:
            seq_index (int): Index of the sequence to retrieve.
            img_per_seq (int): Number of images per sequence.
            seq_name (str): Name of the sequence.
            ids (list): Specific IDs to retrieve.
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images, depths, and other metadata.
        """
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        else:
            seq_index %= self.sequence_list_len

        seq_name = self.sequence_list[seq_index]
        metadata = self.data_store[seq_name]

        assert (
            len(metadata) >= img_per_seq
        ), f"{seq_name} has only {len(metadata)} frames, but {img_per_seq} are required."

        if img_per_seq == 1:
            ids = [random.randrange(len(metadata))]
        else:
            max_stride = max(1, (len(metadata) - 1) // (img_per_seq - 1))
            stride = random.randint(1, max_stride)
            offset = random.randint(
                0, max(0, len(metadata) - (img_per_seq - 1) * stride - 1)
            )
            ids = [offset + i * stride for i in range(img_per_seq)]
        annos = [metadata[i] for i in ids]

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        original_sizes = []

        for anno in annos:
            filepath = anno if isinstance(anno, str) else anno["file_path"]

            image_path = osp.join(self.DIR, seq_name, filepath)
            image = read_image_cv2(image_path)
            if image is None:
                raise RuntimeError(f"Failed to read image: {image_path}")

            original_size = np.array(image.shape[:2])

            image = self.process_one_image(image, target_image_shape)
            images.append(image)
            original_sizes.append(original_size)

        batch = {
            "seq_name": seq_name,
            "ids": ids,
            "frame_num": len(images),
            "images": images,
            "original_sizes": original_sizes,
        }
        return batch
