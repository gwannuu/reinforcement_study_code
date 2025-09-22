from typing import Callable, Sequence, Tuple

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import tensorflow_probability.substrates.jax.bijectors as tfb
import tensorflow_probability.substrates.jax.distributions as tfd

from jaxutil.networks.mlp import FC


class TanhGaussianPolicy(nnx.Module):
  def __init__(
    self,
    state_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int],
    activation_fc: Callable = nnx.relu,
    log_std_min: float = -5.0,
    log_std_max: float = 2.0,
    mean_min: float = -9.0,
    mean_max: float = 9.0,
    *,
    rngs: nnx.Rngs,
  ):
    self.log_std_min = log_std_min
    self.log_std_max = log_std_max
    self.mean_min = mean_min
    self.mean_max = mean_max

    self.mlp = FC(
      in_dim=state_dim,
      hidden_dims=hidden_dims,
      out_dim=action_dim * 2,
      activation_fc=activation_fc,
      rngs=rngs,
    )

  def __call__(
    self, state: jnp.ndarray, deterministic: bool, key: jax.random
  ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    output = self.mlp(state)
    mean, log_std = jnp.split(output, 2, axis=-1)

    mean = jnp.clip(mean, self.mean_min, self.mean_max)
    log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
    std = jnp.exp(log_std)

    base_dist = tfd.Normal(loc=mean, scale=std)
    tanh_bijector = tfb.Tanh()
    dist = tfd.TransformedDistribution(distribution=base_dist, bijector=tanh_bijector)

    def sample_stochastic():
      action = dist.sample(seed=key)
      log_prob = dist.log_prob(action).sum(axis=-1, keepdims=True)
      return action, log_prob

    def sample_deterministic():
      action = tanh_bijector(mean)
      log_prob = jnp.zeros_like(mean).sum(axis=-1, keepdims=True)
      return action, log_prob

    action, log_prob = jax.lax.cond(
      deterministic,
      sample_deterministic,
      sample_stochastic,
    )

    return action, mean, log_std, log_prob


if __name__ == "__main__":
  STATE_DIM = 27
  ACTION_DIM = 8
  HIDDEN_DIMS = [256, 256]

  policy = TanhGaussianPolicy(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    hidden_dims=HIDDEN_DIMS,
    rngs=nnx.Rngs(0),
  )
  dummy_state = jnp.ones((1, STATE_DIM))
  key_sample, key_another = jax.random.split(jax.random.PRNGKey(1))

  print("--- Stochastic Action ---")
  action_stochastic, mean, log_std, log_prob = policy(
    dummy_state, deterministic=False, key=key_sample
  )
  print(f"Action: {action_stochastic.flatten()}")
  print(f"Log Prob: {log_prob.item()}")

  print("\n--- Deterministic Action ---")
  action_deterministic, _, _, _ = policy(
    dummy_state, deterministic=True, key=key_another
  )
  print(f"Action: {action_deterministic.flatten()}")
