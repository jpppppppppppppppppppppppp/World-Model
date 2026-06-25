from typing import Tuple, List
import math
import torch
from torch import nn, Tensor
from torch.nn.init import trunc_normal_

from .modules import Block, MultiViewBlock
from .modules import PatchifyDummy, PatchifyConv2D
from .modules import MLP
from .modules.dpt_head import DPTHead
from .modules import RotaryPositionEmbedding2D


def sinusoidal_pos_embed_2d(grid_h: int, grid_w: int, dim: int) -> Tensor:
    """2D sinusoidal position embedding: (1, grid_h * grid_w, dim)."""
    assert dim % 4 == 0, f"dim {dim} must be divisible by 4"
    half = dim // 2
    omega = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, 2, dtype=torch.float32) / half
    )

    y = torch.arange(grid_h, dtype=torch.float32)
    x = torch.arange(grid_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(y, x, indexing="ij")  # (H, W)

    emb_y = torch.cat(
        [torch.sin(omega * gy.unsqueeze(-1)), torch.cos(omega * gy.unsqueeze(-1))],
        dim=-1,
    )
    emb_x = torch.cat(
        [torch.sin(omega * gx.unsqueeze(-1)), torch.cos(omega * gx.unsqueeze(-1))],
        dim=-1,
    )
    return torch.cat([emb_y, emb_x], dim=-1).reshape(1, -1, dim)


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 128,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
    ):
        super().__init__()
        self.patch_embed = PatchifyConv2D(img_size, patch_size, in_channels, embed_dim)
        g = self.patch_embed.gH
        self.pos_embed = nn.Parameter(sinusoidal_pos_embed_2d(g, g, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.blocks = nn.ModuleList(
            [
                Block(embed_dim, num_heads, mlp_ratio, qkv_bias, proj_bias, ffn_bias)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.mask_token, std=1e-6)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tuple[Tensor, Tensor]:
        x, loc = self.patch_embed(x)
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), x, self.mask_token)
        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x, pos=loc)

        x = self.norm(x)
        return x, loc


class MultiViewVisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        init_values: float = 0.01,
        frame_depth: int = 1,
        global_depth: int = 1,
        aa_order: List[str] = ["frame", "global"],
        num_action_tokens: int = 1,
        has_out_proj: bool = False,
        has_patchify: bool = True,
        Patchify: nn.Module | None = PatchifyConv2D,
        use_dpt: bool = True,
        use_scratch: bool = False,
        intermediate_layer_idx: List[int] = [],
        rope_freq: float = 100.0,
    ):
        super().__init__()
        self.use_scratch = use_scratch
        Patchify = Patchify if has_patchify else PatchifyDummy
        self.patch_embed = Patchify(img_size, patch_size, in_channels, embed_dim)
        self.unpachify_t = self.patch_embed.unpachify()
        self.num_patches = self.patch_embed.n_patches
        self.embed_dim = embed_dim

        self.rope = (
            RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        )

        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.num_action = num_action_tokens
        self.has_action_token = (num_action_tokens > 0) and (not has_out_proj)
        if self.has_action_token:
            self.content_tokens = nn.Parameter(
                torch.zeros(1, 1, num_action_tokens, embed_dim)
            )
            self.action_tokens = nn.Parameter(
                torch.zeros(1, 1, num_action_tokens, embed_dim)
            )

        self.blocks = nn.ModuleList(
            [
                MultiViewBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    proj_bias,
                    ffn_bias,
                    init_values=init_values,
                    frame_depth=frame_depth,
                    global_depth=global_depth,
                    aa_order=aa_order,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.has_out_proj = has_out_proj
        self.intermediate_layer_idx = intermediate_layer_idx
        self.use_dpt = use_dpt
        if has_out_proj:
            self.action_proj = MLP(self.num_action * embed_dim, out_dim=embed_dim)
            self.out_proj = nn.Sequential(
                (
                    DPTHead(
                        embed_dim,
                        patch_size=self.patch_embed.pH,
                        output_dim=3,
                        intermediate_layer_idx=[
                            i for i in range(len(intermediate_layer_idx))
                        ],
                        use_scratch=use_scratch,
                    )
                    if use_dpt
                    else MLP(embed_dim, out_dim=self.patch_embed.flat_dim)
                ),
                nn.Sigmoid(),
            )

        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        if self.has_action_token:
            nn.init.normal_(self.content_tokens, std=0.02)
            nn.init.normal_(self.action_tokens, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def process_image(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        if x.dim() == 4:
            x = x.unsqueeze(0)  # (S, C, H, W) → (1, S, C, H, W)
        # Flatten batch and sequence dims for Conv2d: (B, S, C, H, W) → (B*S, C, H, W)
        B, S = x.shape[:2]
        x = x.view(B * S, *x.shape[2:])
        tokens, loc = self.patch_embed(x)  # (B*S, P, D), (P, 2)
        return tokens, loc

    def process_mask(self, x: Tensor, mask: Tensor) -> Tensor:
        """
        x shape: (B, S, P, D)
        mask shape: (B, P)
        """
        return torch.where(mask.view(-1, 1, mask.shape[-1], 1), x, self.mask_token)

    def process_token(self, x: Tensor, loc: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        assert not self.has_out_proj

        B, S, _, _ = x.shape
        loc = loc.view(1, 1, -1, 2).expand(B, S, -1, -1)  # (B, S, P, 2)

        if self.has_action_token:
            c = self.content_tokens.expand(B, 1, -1, -1)
            a = self.action_tokens.expand(B, S - 1, -1, -1)
            ca = torch.cat([c, a], dim=1)
            x = torch.cat([ca, x], dim=2)
            loc = torch.cat(
                [
                    torch.zeros(
                        B, S, self.num_action, 2, device=loc.device, dtype=loc.dtype
                    ),
                    loc,
                ],
                dim=2,
            )

        for blk in self.blocks:
            x = blk(x, pos=loc)

        x = self.norm(x)

        a_out = x[:, :, : self.num_action]
        p_out = x[:, :, self.num_action :]
        return a_out, p_out, loc

    def process_token_with_action(self, x: Tensor, loc: Tensor, act: Tensor) -> Tensor:
        assert self.has_out_proj
        # assert self.num_action > 0

        B, S, P, D = x.shape
        _, T, _, _ = act.shape

        if self.num_action == 0:
            new_frame_tokens = torch.zeros(B, T, P, D, device=x.device, dtype=x.dtype)
        else:
            flat_act = act.view(B, T, 1, -1)
            new_frame_token = self.action_proj(flat_act)  # [B, T, 1, D]
            new_frame_tokens = new_frame_token.expand(-1, -1, P, -1)  # [B, T, P, D]

        x = torch.cat([x, new_frame_tokens], dim=1)  # [B, S+T, P, D]
        loc = loc.view(1, 1, self.num_patches, 2).expand(B, S + T, -1, -1).clone()
        # (B, S+T, P, 2)

        # loc = torch.cat(
        #     [loc, torch.zeros(B, T, P, 2, device=loc.device, dtype=loc.dtype)], dim=1
        # )  # (B, S+T, P, 2)

        intermediate = [] if self.use_scratch else None
        for blk_id, blk in enumerate(self.blocks):
            x = blk(x, pos=loc)
            if self.use_scratch and blk_id in self.intermediate_layer_idx:
                intermediate.append(x)

        x = self.norm(x)
        if self.use_scratch:
            intermediate[-1] = x

        x_out = x[:, S:]  # [B, T, P, D]
        B, T, P, D = x_out.shape
        x_out = x_out.reshape(B * T, P, D)  # (B*T, P, D)
        if self.use_scratch:
            inter_out = [t[:, S:].reshape(B * T, P, D) for t in intermediate]
            x_out = self.out_proj(inter_out)
        else:
            x_out = self.out_proj(x_out)
        x_out = x_out.view(B, T, *x_out.shape[1:])  # (B, T, 3, H, W)
        if not self.use_dpt:
            x_out = self.unpachify_t(x_out)
        return x_out
