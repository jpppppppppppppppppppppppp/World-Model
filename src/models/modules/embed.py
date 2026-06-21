from abc import ABC
from typing import Final, Optional, Callable, Tuple
import torch
from torch import Tensor, nn
from einops import rearrange
from einops.layers.torch import Rearrange
from .mlp import MLP


class _PatchifyBase(nn.Module, ABC):
    """Shared validation, location grid, and inverse for all patchifiers."""

    gH: Final[int]
    gW: Final[int]
    pH: Final[int]
    pW: Final[int]
    C: Final[int]
    D: Final[int]

    def __init__(
        self,
        img_size: int | Tuple[int, int] = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        H, W = img_size
        if H % patch_size != 0 or W % patch_size != 0:
            raise ValueError(
                f"Image {img_size} must be divisible by patch_size {patch_size}."
            )
        self.gH, self.gW = H // patch_size, W // patch_size
        self.pH, self.pW = patch_size, patch_size
        self.C, self.D = in_channels, embed_dim

        loc = torch.stack(
            torch.meshgrid(
                torch.arange(self.gH, dtype=torch.float32),
                torch.arange(self.gW, dtype=torch.float32),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 2)
        self.register_buffer("_loc", loc, persistent=False)

    @property
    def flat_dim(self) -> int:
        return self.pH * self.pW * self.C

    @property
    def n_patches(self) -> int:
        return self.gH * self.gW

    def get_loc(self) -> Tensor:
        return self._loc

    def unpachify(self) -> Rearrange:
        return Rearrange(
            "... (gH gW) (pH pW C) -> ... C (gH pH) (gW pW)",
            gH=self.gH,
            gW=self.gW,
            pH=self.pH,
            pW=self.pW,
            C=self.C,
        )

    def pachify(self) -> Rearrange:
        return Rearrange(
            "... C (gH pH) (gW pW) -> ... (gH gW) (pH pW C)",
            gH=self.gH,
            gW=self.gW,
            pH=self.pH,
            pW=self.pW,
            C=self.C,
        )


class PatchifyDummy(_PatchifyBase):
    pass


class PatchifyConv2D(_PatchifyBase):
    """Conv2d-based patch embedding: (B,C,H,W) -> (B,P,D)."""

    def __init__(
        self,
        img_size: int | Tuple[int, int] = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
    ):
        super().__init__(img_size, patch_size, in_channels, embed_dim)
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, imgs: Tensor) -> Tuple[Tensor, Tensor]:
        *batch_size, _, _, _ = imgs.shape
        x = self.proj(imgs)
        x = self.norm(x.flatten(2).transpose(-1, -2))
        loc = self._loc  # .expand(*batch_size, self.n_patches, 2)
        return x, loc


class PatchifyMLP(_PatchifyBase):
    """MLP-based patch embedding with per-patch position encoding."""

    def __init__(
        self,
        img_size: int | Tuple[int, int] = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__(img_size, patch_size, in_channels, embed_dim)
        self.proj = MLP(self.flat_dim, hidden_dim=self.flat_dim * 4, out_dim=embed_dim)

    def forward(self, imgs: Tensor) -> Tuple[Tensor, Tensor]:
        *batch_size, _, _, _ = imgs.shape
        x = rearrange(
            imgs,
            "... C (gH pH) (gW pW) -> ... (gH gW) (pH pW C)",
            gH=self.gH,
            gW=self.gW,
            pH=self.pH,
            pW=self.pW,
            C=self.C,
        )
        x = self.proj(x)
        loc = self._loc  # .expand(*batch_size, self.n_patches, 2)
        return x, loc
