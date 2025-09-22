import os
from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict

from cql.d4rl import MinariDataset  # A helpful dataclass to manage state
from cql.policy import TanhGaussianPolicy
from jaxutil.networks.mlp import FC
import gymnasium as gym
import gymnasium_robotics
from rich.progress import Progress
import optax


class QNetwork(nnx.Module):
  activation_fc: Callable = nnx.relu

  def __init__(
    self, state_dim: int, action_dim: int, hidden_dims: list[int], rngs: nnx.Rngs
  ):
    layers = []
    in_features = state_dim + action_dim
    for i, out_features in enumerate(hidden_dims):
      fc = nnx.Linear(in_features=in_features, out_features=out_features, rngs=rngs)
      in_features = out_features
      layers.append(fc)
      layers.append(self.activation_fc)
    layers.append(nnx.Linear(in_features=hidden_dims[-1], out_features=1, rngs=rngs))
    self.network = nnx.Sequential(layers)


@dataclass
class Config:
  file_name: str = os.path.basename(__file__)[: -len(".py")]

  torch_deterministic: bool = True
  seed: int = 42
  train_env_seed: int = 1
  eval_env_seed: int = 2
  env_id: str = "Walker2d-v5"

  total_timesteps: int = 5000000

  p_learning_rate: float = 3e-4
  policy_learning_rate: float = 3e-4
  alpha_learning_rate: float = 3e-4
  learning_rate: float = 3e-4
  buffer_size: int = 100000
  batch_size: int = 256
  gamma: float = 0.99
  v_tau: float = 0.005
  update_start_buffer_size: int = 50000
  train_frequency: int = 1
  num_update_per_train: int = 1
  gradient_steps: int = 1
  reward_scale_factor: float = 1 / 10
  epoch: int = 100

  track: bool = False
  capture_video: bool = False
  # model_save_frequency: int = 50000  # env step
  loss_logging_frequency: int = 5000  # env step
  eval_frequency: int = 25000  # env step
  record_every_n_eval_steps: int = 5  # env step
  num_eval_episodes: int = 10


def policy_loss_fn(
  policy,
  log_alpha,
  q1,
  q2,
  target_q1,
  target_q2,
  batch,
  key,
  target_entropy,
  discount,
  use_automatic_entropy_tuning=True,
):
  # --- Policy Forward Pass ---
  # `deterministic=False`로 샘플링, key는 재사용하지 않도록 분리
  obs = batch["observations"]
  actions = batch["actions"]
  rewards = batch["rewards"]
  next_obs = batch["next_observations"]
  terms = batch["terminations"]

  (
    pi_actions,
    mean,
    log_std,
    log_prob,
  ) = policy(obs, deterministic=False, key=key)

  # Alpha Loss
  if use_automatic_entropy_tuning:
    detached_log_pi = jax.lax.stop_gradient(
      log_prob
    )  # detach() -> jax.lax.stop_gradient()
    alpha_loss = -jnp.mean(log_alpha * (detached_log_pi + target_entropy))
  else:
    alpha_loss = 0.0

  # Policy Loss
  obs_pi_actions = jnp.concatenate([obs, pi_actions], axis=-1)

  q1_pred = jax.lax.stop_gradient(q1(obs_pi_actions))
  q2_pred = jax.lax.stop_gradient(q2(obs_pi_actions))
  min_q_pred = jnp.minimum(q1_pred, q1_pred)

  alpha = jnp.exp(jax.lax.stop_gradient(log_alpha.value))
  policy_loss = (alpha * log_prob - min_q_pred).mean()

  # Q Loss
  next_actions, _, _, log_prob_next = policy(next_obs, deterministic=False, key=key)
  next_obs_actions = jnp.concatenate([next_obs, next_actions], axis=-1)
  target_q1_pred = target_q1(next_obs_actions)
  target_q2_pred = target_q2(next_obs_actions)
  min_target_q = jnp.minimum(target_q1_pred, target_q2_pred)
  min_target_q = min_target_q - alpha * log_prob_next
  q_target = jax.lax.stop_gradient(rewards + (1.0 - terms) * discount + min_target_q)

  obs_actions = jnp.concatenate([obs, actions], axis=-1)
  q1_pred, q2_pred = q1(obs_actions), q2(obs_actions)
  q1_loss = ((q1_pred - q_target) ** 2).mean()
  q2_loss = ((q2_pred - q_target) ** 2).mean()

  return alpha_loss, policy_loss, q1_loss, q2_loss


if __name__ == "__main__":
  config = Config()
  rngs = nnx.Rngs(config.seed)

  gym.register_envs(gymnasium_robotics)
  env = gym.make("AntMaze_Medium-v4")
  action_dim = env.action_space.shape[0]
  state_dim = env.observation_space["observation"].shape[0]
  target_entropy = -np.prod(env.action_space.shape).item()

  log_alpha = nnx.Param(0.0)
  p1 = FC(in_dim=state_dim + action_dim, out_dim=1, hidden_dims=[256, 256], rngs=rngs)
  p2 = FC(in_dim=state_dim + action_dim, out_dim=1, hidden_dims=[256, 256], rngs=rngs)
  target_p1 = FC(
    in_dim=state_dim + action_dim, out_dim=1, hidden_dims=[256, 256], rngs=rngs
  )
  target_p2 = FC(
    in_dim=state_dim + action_dim, out_dim=1, hidden_dims=[256, 256], rngs=rngs
  )

  p1_optim = nnx.Optimizer(
    model=p1, tx=optax.adam(learning_rate=config.p_learning_rate)
  )

  p2_optim = nnx.Optimizer(
    model=p2, tx=optax.adam(learning_rate=config.p_learning_rate)
  )

  policy = TanhGaussianPolicy(
    state_dim=state_dim,
    action_dim=action_dim,
    hidden_dims=[256, 256],
  )

  alpha_optim = nnx.Optimizer(
    model={"log_alpha": log_alpha},
    tx=optax.adam(learning_rate=config.alpha_learning_rate),
  )

  policy_optim = nnx.Optimizer(
    model=policy, tx=optax.adam(learning_rate=config.policy_learning_rate)
  )

  dataset = MinariDataset(
    dataset_ids=["D4RL/antmaze/medium-play-v1"],
    p_simple=0.0,
    p_medium=1.0,
    p_expert=0.0,
    rng=jax.random.PRNGKey(seed=config.seed),
  )

  with Progress() as progress:
    task = progress.add_task(f"Epoch {config.epoch}", total=config.epoch)
    for batch in MinariDataset:
      policy_loss_fn(policy=policy, log_alpha=np.exp(alpha))
      progress.update(task, advance=1)


def loss_fn():
  # Policy and alpha
  detached_log_pi = jax.lax.stop_gradient(log_pi)
  alpha_loss = -jnp.mean(log_alpha * (detached_log_pi + agent.target_entropy))

  alpha_grad_fn = nnx.grad()
