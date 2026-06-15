from torch import Tensor, nn


class MLP(nn.Module):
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
