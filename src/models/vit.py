import torch
from torch import nn, Tensor
from torch.nn.init import trunc_normal_

from .modules.block import Block, MultiViewBlock
from .modules.embed import PatchifyConv2D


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
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.n_patches, embed_dim)
        )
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
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=1e-6)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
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
        frame_depth: int = 1,
        global_depth: int = 1,
        aa_order: list[str] = ["frame", "global"],
        num_action_tokens: int = 1,
    ):
        super().__init__()
        self.patch_embed = PatchifyConv2D(img_size, patch_size, in_channels, embed_dim)
        self.num_patches = self.patch_embed.n_patches
        self.num_action = num_action_tokens

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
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
                    frame_depth=frame_depth,
                    global_depth=global_depth,
                    aa_order=aa_order,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.init_weights()

    def init_weights(self):
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=1e-6)
        nn.init.normal_(self.content_tokens, std=1e-6)
        nn.init.normal_(self.action_tokens, std=1e-6)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        B, S, H, W, C = x.shape
        x = x.view(B * S, H, W, C)
        x, loc = self.patch_embed(x)
        if mask is not None:
            x = torch.where(mask.view(B * S, -1).unsqueeze(-1), x, self.mask_token)
        x = x + self.pos_embed

        x = x.view(B, S, self.num_patches, -1)

        c = self.content_tokens.expand(B, 1, -1, -1)
        a = self.action_tokens.expand(B, S - 1, -1, -1)
        ca = torch.cat([c, a], dim=1)
        x = torch.cat([ca, x], dim=2)

        for blk in self.blocks:
            x = blk(x, pos=loc)

        x = self.norm(x)
        a_out = x[:, 1:, : self.num_action]
        p_out = x[:, :, self.num_action :]
        return a_out, p_out, loc
