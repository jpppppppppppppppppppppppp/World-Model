from abc import ABC
from omegaconf import DictConfig
from hydra.utils import instantiate
import random
import torch
import numpy as np
from torch.utils.data import Dataset, ConcatDataset
import bisect


class ComposedDataset(Dataset, ABC):
    """
    Composes multiple base datasets and applies common configurations.

    This dataset provides a flexible way to combine multiple base datasets while
    applying shared augmentations, track generation, and other processing steps.
    It handles image normalization, tensor conversion, and other preparations
    needed for training computer vision models with sequences of images.
    """

    def __init__(
        self, dataset_configs: DictConfig, common_config: DictConfig, **kwargs
    ):
        """
        Initializes the ComposedDataset.

        Args:
            dataset_configs (dict): List of Hydra configurations for base datasets.
            common_config (dict): Shared configurations (augs, tracks, mode, etc.).
            **kwargs: Additional arguments (unused).
        """
        base_dataset_list = []

        # Instantiate each base dataset with common configuration
        for baseset_dict in dataset_configs:
            baseset = instantiate(baseset_dict, common_config=common_config)
            base_dataset_list.append(baseset)

        self.base_dataset = TupleConcatDataset(base_dataset_list, common_config)
        self.common_config = common_config
        self.total_samples = len(self.base_dataset)

        self.image_size = common_config.image_size
        self.patch_size = common_config.patch_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.mask_ratio_range = common_config.mask_ratio_range
        self.explicit_transfer_mask_prob = common_config.get(
            "explicit_transfer_mask_prob", 0.3
        )

    def __len__(self):
        return self.total_samples

    def _sample_mask(self) -> torch.Tensor:
        """Return visible patches after hiding a sampled fraction of the image."""
        r_min, r_max = self.mask_ratio_range
        mask_ratio = np.random.uniform(r_min, r_max)
        n_visible = max(1, int(self.num_patches * (1.0 - mask_ratio)))

        indices = torch.randperm(self.num_patches)[:n_visible]
        mask = torch.zeros(self.num_patches)
        mask[indices] = 1.0
        return mask.bool()

    @staticmethod
    def _images_to_tensor(images) -> torch.Tensor:
        images = torch.from_numpy(np.stack(images).astype(np.float32)).contiguous()
        return images.permute(0, 3, 1, 2).to(torch.get_default_dtype()).div(255)

    def __getitem__(self, idx_tuple):
        batch = self.base_dataset[idx_tuple]

        self_supervised = bool(batch.get("self_supervised", True))
        images_a = self._images_to_tensor(batch.get("images_a", batch.get("images")))
        if self_supervised:
            images_b = images_a.clone()
            variant_a = variant_b = batch["seq_name"]
        else:
            images_b = self._images_to_tensor(batch["images_b"])
            variant_a = batch["variant_a"]
            variant_b = batch["variant_b"]

        # Self-supervised samples always use two independent masks. Explicit
        # transfer samples only use masks according to the configured probability.
        use_mask = self_supervised or (
            np.random.random() < self.explicit_transfer_mask_prob
        )
        if use_mask:
            mask_a = self._sample_mask()
            mask_b = self._sample_mask()
        else:
            mask_a = torch.ones(self.num_patches, dtype=torch.bool)
            mask_b = torch.ones(self.num_patches, dtype=torch.bool)

        return {
            "seq_name": batch["seq_name"],
            "variant_a": variant_a,
            "variant_b": variant_b,
            "ids": batch["ids"],
            "images_a": images_a,
            "images_b": images_b,
            "self_supervised": torch.tensor(self_supervised, dtype=torch.bool),
            "use_mask": torch.tensor(use_mask, dtype=torch.bool),
            "mask_a": mask_a,
            "mask_b": mask_b,
        }


class TupleConcatDataset(ConcatDataset):
    """
    A custom ConcatDataset that supports indexing with a tuple.

    Standard PyTorch ConcatDataset only accepts an integer index. This class extends
    that functionality to allow passing a tuple like (sample_idx, num_images, aspect_ratio),
    where the first element is used to determine which sample to fetch, and the full
    tuple is passed down to the selected dataset's __getitem__ method.

    It also supports an option to randomly sample across all datasets, ignoring the
    provided index. This is useful during training when shuffling the entire dataset
    might cause memory issues due to duplicating dictionaries. If doing this, you can
    set pytorch's dataloader shuffle to False.
    """

    def __init__(self, datasets, common_config):
        """
        Initialize the TupleConcatDataset.

        Args:
            datasets (iterable): An iterable of PyTorch Dataset objects to concatenate.
            common_config (dict): Common configuration dict, used to check for random sampling.
        """
        super().__init__(datasets)
        # If True, ignores the input index and samples randomly across all datasets
        # This provides an alternative to dataloader shuffling for large datasets
        self.inside_random = common_config.inside_random

    def __getitem__(self, idx):
        """
        Retrieves an item using either an integer index or a tuple index.

        Args:
            idx (int or tuple): The index. If tuple, the first element is the sequence
                               index across the concatenated datasets, and the rest are
                               passed down. If int, it's treated as the sequence index.

        Returns:
            The item returned by the underlying dataset's __getitem__ method.

        Raises:
            ValueError: If the index is out of range or the tuple doesn't have exactly 3 elements.
        """
        idx_tuple = None
        if isinstance(idx, tuple):
            idx_tuple = idx
            idx = idx_tuple[0]  # Extract the sequence index

        # Override index with random value if inside_random is enabled
        if self.inside_random:
            total_len = self.cumulative_sizes[-1]
            idx = random.randint(0, total_len - 1)

        # Handle negative indices
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx

        # Find which dataset the index belongs to
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]

        idx_tuple = (sample_idx,) + idx_tuple[1:]

        # Pass the modified tuple to the appropriate dataset
        return self.datasets[dataset_idx][idx_tuple]
