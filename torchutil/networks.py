import torch
import torch.nn as nn


class FC(nn.Module):
  def __init__(
    self,
    in_dim: int,
    out_dim: int,
    hidden_dims: list[int],
    activation_fc: callable,
    device: str,
  ):
    super().__init__()
    layers = []
    in_features = in_dim
    for i, out_features in enumerate(hidden_dims):
      fc = nn.Linear(in_features=in_features, out_features=out_features)
      in_features = out_features
      layers.append(fc)
      layers.append(activation_fc)
    layers.append(nn.Linear(in_features=hidden_dims[-1], out_features=out_dim))
    self.network = nn.Sequential(*layers).to(device)

  def forward(self, input: torch.Tensor):
    output = self.network(input)
    return output
