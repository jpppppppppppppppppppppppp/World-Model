from torch import Tensor, nn


class MLP2(nn.Module):
    def __init__(self, dim, *, hidden_dim=None, out_dim=None, bias1=True, bias2=False):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim * 4
        self.out_dim = out_dim if out_dim is not None else dim

        self.fc1 = nn.Linear(self.dim, self.hidden_dim, bias=bias1)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim, bias=bias2)
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x: Tensor) -> Tensor:
        assert x.size(-1) == self.dim
        return self.fc2(self.act(self.fc1(x)))


class MlpResidual(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        mid_mult: int = 4,
        output_layer: nn.Module | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.input_norm = nn.LayerNorm(dim, bias=False)
        self.mlp = MLP2(
            self.dim, hidden_dim=self.dim * mid_mult, bias1=True, bias2=False
        )
        self.output_layer = output_layer if output_layer is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        out = self.mlp(self.input_norm(x))
        return self.output_layer(out)
