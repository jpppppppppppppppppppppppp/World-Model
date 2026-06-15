"""Patch-level random spatial masking for dataloader augmentation."""

import torch
import numpy as np
from typing import Tuple
from omegaconf import DictConfig


class MaskGenerator:
    """Generate complementary random patch masks for XFactor-style self-supervision."""

    def __init__(self, cfg: DictConfig):
        self.image_size = cfg.image_size
        self.patch_size = cfg.patch_size
        self.num_h = cfg.image_size // cfg.patch_size
        self.num_w = cfg.image_size // cfg.patch_size
        self.num_patches = self.num_h * self.num_w
        self.r_min, self.r_max = cfg.mask_ratio_range

    def generate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mask_a, mask_b) as (H, W) tensors in {0,1}, complementary."""
        ratio = np.random.uniform(self.r_min, self.r_max)
        num_visible = max(1, int(self.num_patches * ratio))

        idx = torch.randperm(self.num_patches)
        visible_a = idx[:num_visible]
        visible_b = idx[num_visible:]

        mask_a = torch.zeros(self.num_patches)
        mask_a[visible_a] = 1.0
        mask_a = mask_a.reshape(1, 1, self.num_h, self.num_w)
        mask_a = mask_a.repeat_interleave(self.patch_size, dim=2).repeat_interleave(
            self.patch_size, dim=3
        )

        mask_b = torch.zeros(self.num_patches)
        mask_b[visible_b] = 1.0
        mask_b = mask_b.reshape(1, 1, self.num_h, self.num_w)
        mask_b = mask_b.repeat_interleave(self.patch_size, dim=2).repeat_interleave(
            self.patch_size, dim=3
        )

        return mask_a.squeeze(0).squeeze(0), mask_b.squeeze(0).squeeze(0)

    def apply(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply freshly generated masks to a (T, C, H, W) frame tensor."""
        mask_a, mask_b = self.generate()
        return frames * mask_a, frames * mask_b
