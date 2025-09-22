from typing import Sequence, Callable
import jax.numpy as jnp
import flax.nnx as nnx

default_activation = nnx.relu


class FC(nnx.Module):
  # hidden_dims: Sequence[int]
  # out_dim: int
  # rngs: nnx.Rngs
  # activation_fc: Callable = default_activation

  def __init__(
    self,
    in_dim: int,
    out_dim: int,
    hidden_dims: list[int],
    rngs: nnx.Rngs,
    activation_fc: Callable = nnx.relu,
  ):
    fcs = []
    in_features_ = in_dim
    for hidden_features in hidden_dims:
      fcs.append(
        nnx.Linear(in_features=in_features_, out_features=hidden_features, rngs=rngs)
      )
      in_features_ = hidden_features
      fcs.append(activation_fc)
    fcs.append(nnx.Linear(in_features=in_features_, out_features=out_dim, rngs=rngs))
    self.fcs = nnx.Sequential(*fcs)

  def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
    x = self.fcs(x)
    return x


# # https://github.com/xuefeng-cs/A3RL/blob/main/a3rl/networks/mlp.py

# from typing import Callable, Optional, Sequence

# import flax.linen as nn
# import jax.numpy as jnp

# default_init = nn.initializers.xavier_uniform


# class MLP(nn.Module):
#     hidden_dims: Sequence[int]
#     activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
#     activate_final: bool = False
#     use_layer_norm: bool = False
#     scale_final: Optional[float] = None
#     dropout_rate: Optional[float] = None
#     use_pnorm: bool = False

#     @nn.compact
#     def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
#         for i, size in enumerate(self.hidden_dims):
#             if i + 1 == len(self.hidden_dims) and self.scale_final is not None:
#                 x = nn.Dense(size, kernel_init=default_init(self.scale_final))(x)
#             else:
#                 x = nn.Dense(size, kernel_init=default_init())(x)

#             if i + 1 < len(self.hidden_dims) or self.activate_final:
#                 if self.dropout_rate is not None and self.dropout_rate > 0:
#                     x = nn.Dropout(rate=self.dropout_rate)(
#                         x, deterministic=not training
#                     )
#                 if self.use_layer_norm:
#                     x = nn.LayerNorm()(x)
#                 x = self.activations(x)
#         if self.use_pnorm:
#             x /= jnp.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)
#         return x
