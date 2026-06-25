from typing import Callable, List, Tuple
from torch import nn, Tensor

from .attention import Attention
from .mlp import MLP
from .norm import LayerScale


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        init_values=None,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
        rope=None,
    ) -> None:
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, rope=rope
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )
        self.norm2 = norm_layer(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            dim, hidden_dim=hidden_dim, out_dim=dim, bias1=ffn_bias, bias2=ffn_bias
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        )

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos=pos))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class MultiViewBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        init_values=None,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
        frame_depth: int = 1,
        global_depth: int = 1,
        aa_order: List[str] = ["frame", "global"],
        rope=None,
    ) -> None:
        super().__init__()
        self.frame_depth = frame_depth
        self.global_depth = global_depth
        self.depth = frame_depth + global_depth
        assert self.depth == len(aa_order), "a_order doesn't match depth"
        self.aa_order = aa_order
        self.frame_block = nn.ModuleList(
            [
                Block(
                    dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    proj_bias,
                    ffn_bias,
                    init_values,
                    norm_layer,
                    attn_class,
                    rope,
                )
                for _ in range(frame_depth)
            ]
        )
        self.global_block = nn.ModuleList(
            [
                Block(
                    dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    proj_bias,
                    ffn_bias,
                    init_values,
                    norm_layer,
                    attn_class,
                    rope,
                )
                for _ in range(global_depth)
            ]
        )

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        B, S, P, C = x.shape
        frame_idx, global_idx = 0, 0
        for depth in range(self.depth):
            if self.aa_order[depth] == "frame":
                x, frame_idx = self.process_frame_attn(
                    x, B, S, P, C, frame_idx, pos=pos
                )
            else:
                x, global_idx = self.process_global_attn(
                    x, B, S, P, C, global_idx, pos=pos
                )
        return x.view(B, S, P, C)

    def process_frame_attn(
        self, x: Tensor, B, S, P, C, frame_idx, pos: Tensor | None = None
    ) -> Tuple[Tensor, int]:
        x = x.view(B * S, P, C)
        if pos is not None:
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)
        block = self.frame_block[frame_idx]
        x = block(x, pos=pos)
        x = x.view(B, S, P, C)
        frame_idx += 1
        return x, frame_idx

    def process_global_attn(
        self, x: Tensor, B, S, P, C, global_idx, pos: Tensor | None = None
    ) -> Tuple[Tensor, int]:
        x = x.view(B, S * P, C)
        if pos is not None:
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)
        block = self.global_block[global_idx]
        x = block(x, pos=pos)
        x = x.view(B, S, P, C)
        global_idx += 1
        return x, global_idx
