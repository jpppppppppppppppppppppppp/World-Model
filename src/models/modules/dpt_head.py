from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPTHead(nn.Module):
    """DPT head: ViT patch tokens → multi-scale scratch fusion → pixel RGB image."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 8,
        output_dim: int = 3,
        features: int = 256,
        out_channels: List[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: List[int] = [0, 1, 2, 3],
        use_scratch: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.down_ratio = 1
        self.use_scratch = use_scratch

        if not use_scratch:
            # Simple single-scale: token → grid → upsample → RGB
            self.out_proj = nn.Sequential(
                nn.Conv2d(dim_in, features, kernel_size=3, padding=1),
                nn.GELU(),
                nn.ConvTranspose2d(
                    features, features // 2, kernel_size=4, stride=4, padding=0
                ),
                nn.GELU(),
                nn.ConvTranspose2d(
                    features // 2, features // 4, kernel_size=2, stride=2, padding=0
                ),
                nn.GELU(),
                nn.Conv2d(features // 4, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, output_dim, kernel_size=1),
            )
            return

        # DPT scratch mode
        out_channels = out_channels
        self.intermediate_layer_idx = intermediate_layer_idx
        self.norm = nn.LayerNorm(dim_in)

        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(
                    out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),
                nn.Conv2d(
                    out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1
                ),
            ]
        )

        self.scratch = _make_scratch(out_channels, features, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        self.scratch.output_conv1 = nn.Conv2d(
            features, features // 2, kernel_size=3, stride=1, padding=1
        )
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, output_dim, kernel_size=1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Convert flattened tokens to pixel images.

        Args:
            tokens: (N, P, D) where N = B*T (batch × frames),
                    or list of (N, P, D) for multi-scale scratch mode.

        Returns:
            (N, C, H, W) pixel images.
        """
        if not self.use_scratch:
            return self._single_forward(tokens, *self._token_dims(tokens))

        token_list = tokens if isinstance(tokens, list) else [tokens]
        return self._scratch_forward(token_list, *self._token_dims(token_list[-1]))

    def _token_dims(self, tokens: torch.Tensor):
        N, P, D = tokens.shape
        g = int(P**0.5)
        H = W = g * self.patch_size
        return N, P, D, g, H, W

    def _single_forward(self, tokens: torch.Tensor, N, P, D, g, H, W) -> torch.Tensor:
        x = tokens.view(N, g, g, D).permute(0, 3, 1, 2)  # (N, D, 8, 8)
        return self.out_proj(x)  # ConvTranspose chain: 8→32→64

    def _scratch_forward(
        self, tokens_list: list[torch.Tensor], N, P, D, g, H, W
    ) -> torch.Tensor:
        # Select layers by intermediate_layer_idx
        idx = [min(i, len(tokens_list) - 1) for i in self.intermediate_layer_idx]
        selected = [tokens_list[i] for i in idx]

        feats = []
        for i, t in enumerate(selected):
            x = self.norm(t).view(N, g, g, D).permute(0, 3, 1, 2)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            feats.append(x)

        l1, l2, l3, l4 = feats
        rn1 = self.scratch.layer1_rn(l1)
        rn2 = self.scratch.layer2_rn(l2)
        rn3 = self.scratch.layer3_rn(l3)
        rn4 = self.scratch.layer4_rn(l4)

        out = self.scratch.refinenet4(rn4, size=rn3.shape[2:])
        out = self.scratch.refinenet3(out, rn3, size=rn2.shape[2:])
        out = self.scratch.refinenet2(out, rn2, size=rn1.shape[2:])
        out = self.scratch.refinenet1(out, rn1)
        out = self.scratch.output_conv1(out)
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=True)
        return self.scratch.output_conv2(out)


################################################################################
# Modules
################################################################################


def _make_fusion_block(
    features: int, size: int = None, has_residual: bool = True, groups: int = 1
) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=True),
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=size,
        has_residual=has_residual,
        groups=groups,
    )


def _make_scratch(
    in_shape: List[int], out_shape: int, groups: int = 1, expand: bool = False
) -> nn.Module:
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    if len(in_shape) >= 4:
        out_shape4 = out_shape

    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        if len(in_shape) >= 4:
            out_shape4 = out_shape * 8

    scratch.layer1_rn = nn.Conv2d(
        in_shape[0],
        out_shape1,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
        groups=groups,
    )
    scratch.layer2_rn = nn.Conv2d(
        in_shape[1],
        out_shape2,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
        groups=groups,
    )
    scratch.layer3_rn = nn.Conv2d(
        in_shape[2],
        out_shape3,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
        groups=groups,
    )
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(
            in_shape[3],
            out_shape4,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            groups=groups,
        )
    return scratch


class ResidualConvUnit(nn.Module):
    """Residual convolution module."""

    def __init__(self, features, activation, bn, groups=1):
        """Init.

        Args:
            features (int): number of features
        """
        super().__init__()

        self.bn = bn
        self.groups = groups
        self.conv1 = nn.Conv2d(
            features,
            features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            groups=self.groups,
        )
        self.conv2 = nn.Conv2d(
            features,
            features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            groups=self.groups,
        )

        self.norm1 = None
        self.norm2 = None

        self.activation = activation
        self.skip_add = nn.quantized.FloatFunctional()

    def forward(self, x):
        """Forward pass.

        Args:
            x (tensor): input

        Returns:
            tensor: output
        """

        out = self.activation(x)
        out = self.conv1(out)
        if self.norm1 is not None:
            out = self.norm1(out)

        out = self.activation(out)
        out = self.conv2(out)
        if self.norm2 is not None:
            out = self.norm2(out)

        return self.skip_add.add(out, x)


class FeatureFusionBlock(nn.Module):
    """Feature fusion block."""

    def __init__(
        self,
        features,
        activation,
        deconv=False,
        bn=False,
        expand=False,
        align_corners=True,
        size=None,
        has_residual=True,
        groups=1,
    ):
        """Init.

        Args:
            features (int): number of features
        """
        super(FeatureFusionBlock, self).__init__()

        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = groups
        self.expand = expand
        out_features = features
        if self.expand:
            out_features = features // 2

        self.out_conv = nn.Conv2d(
            features,
            out_features,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
            groups=self.groups,
        )

        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(
                features, activation, bn, groups=self.groups
            )

        self.has_residual = has_residual
        self.resConfUnit2 = ResidualConvUnit(
            features, activation, bn, groups=self.groups
        )

        self.skip_add = nn.quantized.FloatFunctional()
        self.size = size

    def forward(self, *xs, size=None):
        """Forward pass.

        Returns:
            tensor: output
        """
        output = xs[0]

        if self.has_residual:
            res = self.resConfUnit1(xs[1])
            output = self.skip_add.add(output, res)

        output = self.resConfUnit2(output)

        if (size is None) and (self.size is None):
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": self.size}
        else:
            modifier = {"size": size}

        output = custom_interpolate(
            output, **modifier, mode="bilinear", align_corners=self.align_corners
        )
        output = self.out_conv(output)

        return output


def custom_interpolate(
    x: torch.Tensor,
    size: Tuple[int, int] = None,
    scale_factor: float = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Custom interpolate to avoid INT_MAX issues in nn.functional.interpolate.
    """
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))

    INT_MAX = 1610612736

    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]

    if input_elements > INT_MAX:
        chunks = torch.chunk(x, chunks=(input_elements // INT_MAX) + 1, dim=0)
        interpolated_chunks = [
            nn.functional.interpolate(
                chunk, size=size, mode=mode, align_corners=align_corners
            )
            for chunk in chunks
        ]
        x = torch.cat(interpolated_chunks, dim=0)
        return x.contiguous()
    else:
        return nn.functional.interpolate(
            x, size=size, mode=mode, align_corners=align_corners
        )
