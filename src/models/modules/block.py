from typing import Callable
from torch import nn, Tensor

from .attention import Attention
from .mlp import MLP2


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
    ) -> None:
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias
        )

        self.norm2 = norm_layer(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP2(
            dim, hidden_dim=hidden_dim, out_dim=dim, bias1=ffn_bias, bias2=ffn_bias
        )

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), pos=pos)
        x = x + self.mlp(self.norm2(x))
        return x
