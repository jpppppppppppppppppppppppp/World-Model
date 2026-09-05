"""Patch-level random spatial masking for dataloader augmentation."""

import torch
import numpy as np
from typing import Tuple
from omegaconf import DictConfig


class MaskGenerator:
    """Generate two independent random masks for self-supervised views."""

    def __init__(self, cfg: DictConfig):
        self.image_size = cfg.image_size
        self.patch_size = cfg.patch_size
        self.num_h = cfg.image_size // cfg.patch_size
        self.num_w = cfg.image_size // cfg.patch_size
        self.num_patches = self.num_h * self.num_w
        mask_cfg = (
            cfg
            if "mask_ratio_range" in cfg
            else cfg.data.train.common_config
        )
        self.r_min, self.r_max = mask_cfg.mask_ratio_range

    def _sample_visible_mask(self) -> torch.Tensor:
        mask_ratio = np.random.uniform(self.r_min, self.r_max)
        num_visible = max(1, int(self.num_patches * (1.0 - mask_ratio)))
        visible = torch.randperm(self.num_patches)[:num_visible]
        mask = torch.zeros(self.num_patches)
        mask[visible] = 1.0
        mask = mask.reshape(1, 1, self.num_h, self.num_w)
        return mask.repeat_interleave(self.patch_size, dim=2).repeat_interleave(
            self.patch_size, dim=3
        )

    def generate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return independent visible masks as two (H, W) tensors in {0,1}."""
        mask_a = self._sample_visible_mask()
        mask_b = self._sample_visible_mask()
        return mask_a.squeeze(0).squeeze(0), mask_b.squeeze(0).squeeze(0)

    def apply(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply freshly generated masks to a (T, C, H, W) frame tensor."""
        mask_a, mask_b = self.generate()
        return frames * mask_a, frames * mask_b
