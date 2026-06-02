import torch
import torch.nn as nn


_ACTIVATIONS = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class PromptResidualAdapter(nn.Module):
    def __init__(
        self,
        point_dim: int,
        prompt_dim: int,
        hidden_dim: int = 64,
        scale: float = 1.0,
        act: str = "gelu",
    ):
        super().__init__()
        if act not in _ACTIVATIONS:
            raise ValueError(f"Unsupported residual prompt activation: {act}")

        activation = _ACTIVATIONS[act]
        self.scale = scale
        self.net = nn.Sequential(
            nn.Linear(point_dim + prompt_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, prompt_dim),
        )
        self._zero_init_last_layer()

    def _zero_init_last_layer(self):
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, point_features: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        delta = self.net(torch.cat([point_features, prompt], dim=-1))
        return prompt + self.scale * delta
