# import minari

# dataset = minari.load_dataset("D4RL/antmaze/medium-play-v1", download=True)

# for episode_data in dataset.iterate_episodes():
#     observations = episode_data.observations
#     actions = episode_data.actions
#     rewards = episode_data.rewards
#     terminations = episode_data.terminations
#     truncations = episode_data.truncations
#     infos = episode_data.infos


# https://github.com/xuefeng-cs/A3RL/blob/main/a3rl/data/dataset.py
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import flax
import jax
import jax.numpy as jnp
import minari
import numpy as np
from flax.core import frozen_dict
from gymnasium.utils import seeding
from jax import random
from rich.progress import track

# recursive definition
DataType = Union[np.ndarray, Dict[str, "DataType"]]
PRNGKey = Any
Params = flax.core.FrozenDict[str, Any]
DatasetDict = Dict[str, DataType]


def _check_lengths(dataset_dict: DatasetDict, dataset_len: Optional[int] = None) -> int:
  for v in dataset_dict.values():
    if isinstance(v, dict):
      dataset_len = dataset_len or _check_lengths(v, dataset_len)
    elif isinstance(v, jnp.ndarray) or isinstance(v, np.ndarray):
      item_len = len(v)
      dataset_len = dataset_len or item_len
      assert dataset_len == item_len, "Inconsistent item lengths in the dataset."
    else:
      raise TypeError("Unsupported type.")
  return dataset_len


def _subselect(dataset_dict: DatasetDict, index: jnp.ndarray) -> DatasetDict:
  new_dataset_dict = {}
  for k, v in dataset_dict.items():
    if isinstance(v, dict):
      new_v = _subselect(v, index)
    elif isinstance(v, jnp.ndarray):
      new_v = v[index]
    else:
      raise TypeError("Unsupported type.")
    new_dataset_dict[k] = new_v
  return new_dataset_dict


def _sample(
  dataset_dict: Union[jnp.ndarray, DatasetDict], indx: jnp.ndarray
) -> DatasetDict:
  if isinstance(dataset_dict, jnp.ndarray):
    return dataset_dict[indx]
  elif isinstance(dataset_dict, dict):
    batch = {}
    for k, v in dataset_dict.items():
      batch[k] = _sample(v, indx)
  else:
    raise TypeError("Unsupported type.")
  return batch


class Dataset(object):
  def __init__(self, dataset_dict: DatasetDict, seed: Optional[int] = None):
    self.dataset_dict = dataset_dict
    self.dataset_len = _check_lengths(dataset_dict)

    # Seeding similar to OpenAI Gym:
    # https://github.com/openai/gym/blob/master/gym/spaces/space.py#L46
    self._np_random = None
    self._seed = None
    if seed is not None:
      self.seed(seed)

  @property
  def np_random(self) -> np.random.Generator:
    if self._np_random is None:
      self.seed()
    return self._np_random

  def seed(self, seed: Optional[int] = None) -> list:
    self._np_random, self._seed = seeding.np_random(seed)

  def __len__(self) -> int:
    return self.dataset_len

  def sample(
    self,
    batch_size: int,
    keys: Optional[Iterable[str]] = None,
    indx: Optional[jnp.ndarray] = None,
  ) -> frozen_dict.FrozenDict:
    if indx is None:
      if hasattr(self.np_random, "integers"):
        indx = self.np_random.integers(len(self), size=batch_size)
      else:
        indx = self.np_random.randint(len(self), size=batch_size)

    batch = dict()

    if keys is None:
      keys = self.dataset_dict.keys()

    for k in keys:
      if isinstance(self.dataset_dict[k], dict):
        batch[k] = _sample(self.dataset_dict[k], indx)
      else:
        batch[k] = self.dataset_dict[k][indx]

    return frozen_dict.freeze(batch)

  def sample_jax(self, batch_size: int, keys: Optional[Iterable[str]] = None):
    if not hasattr(self, "rng"):
      self.rng = jax.random.key(self._seed or 42)

      if keys is None:
        keys = self.dataset_dict.keys()

      jax_dataset_dict = {k: self.dataset_dict[k] for k in keys}
      jax_dataset_dict = jax.device_put(jax_dataset_dict)

      @jax.jit
      def _sample_jax(rng):
        key, rng = jax.random.split(rng)
        indx = jax.random.randint(key, (batch_size,), minval=0, maxval=len(self))
        return rng, jax.tree.map(lambda d: jnp.take(d, indx, axis=0), jax_dataset_dict)

      self._sample_jax = _sample_jax

    self.rng, sample = self._sample_jax(self.rng)
    return sample

  def split(self, ratio: float) -> Tuple["Dataset", "Dataset"]:
    assert 0 < ratio and ratio < 1
    index = jnp.arange(len(self), dtype=jnp.int32)
    self.np_random.shuffle(index)
    train_index = index[: int(self.dataset_len * ratio)]
    test_index = index[int(self.dataset_len * ratio) :]

    train_dataset_dict = _subselect(self.dataset_dict, train_index)
    test_dataset_dict = _subselect(self.dataset_dict, test_index)
    return Dataset(train_dataset_dict), Dataset(test_dataset_dict)

  def _trajectory_boundaries_and_returns(self) -> Tuple[list, list, list]:
    episode_starts = [0]
    episode_ends = []

    episode_return = 0
    episode_returns = []

    for i in range(len(self)):
      episode_return += self.dataset_dict["rewards"][i]

      if self.dataset_dict["dones"][i]:
        episode_returns.append(episode_return)
        episode_ends.append(i + 1)
        if i + 1 < len(self):
          episode_starts.append(i + 1)
        episode_return = 0.0

    return episode_starts, episode_ends, episode_returns

  def filter(self, take_top: Optional[float] = None, threshold: Optional[float] = None):
    assert (take_top is None and threshold is not None) or (
      take_top is not None and threshold is None
    )

    (
      episode_starts,
      episode_ends,
      episode_returns,
    ) = self._trajectory_boundaries_and_returns()

    if take_top is not None:
      threshold = jnp.percentile(episode_returns, 100 - take_top)

    bool_indx = jnp.full((len(self),), False, dtype=bool)

    for i in range(len(episode_returns)):
      if episode_returns[i] >= threshold:
        bool_indx[episode_starts[i] : episode_ends[i]] = True

    self.dataset_dict = _subselect(self.dataset_dict, bool_indx)

    self.dataset_len = _check_lengths(self.dataset_dict)

  def normalize_returns(self, scaling: float = 1000):
    (_, _, episode_returns) = self._trajectory_boundaries_and_returns()
    self.dataset_dict["rewards"] /= jnp.max(episode_returns) - jnp.min(episode_returns)
    self.dataset_dict["rewards"] *= scaling


def flatten_observation(obs, obs_space):
  flattened_obs = np.concatenate(
    [np.asarray(obs[key]).ravel() for key in obs_space.spaces.keys()]
  )
  print(flattened_obs.shape)  # Check the shape of the flattened observation


class MinariDataset(Dataset):
  """
  Minari dataset (with action space (-1, 1))
  """

  minari_dataset: minari.MinariDataset

  def __init__(
    self,
    dataset_ids: List[str],
    p_simple,
    p_medium,
    p_expert,
    rng,
    clip_to_eps: bool = True,
    eps: float = 1e-5,
  ):
    """
    Convert a Minari dataset (episode-based) to interaction-based.

    The class takes in a list of environments, and concatenates all of them.
    """
    all_observations = []
    all_next_observations = []
    all_actions = []
    all_rewards = []
    all_terminations = []
    all_truncations = []
    for dataset_id in track(dataset_ids):
      dataset_observations = []
      dataset_next_observations = []
      dataset_actions = []
      dataset_rewards = []
      dataset_terminations = []
      dataset_truncations = []

      key, rng = random.split(rng)
      try:
        self.minari_dataset = minari.load_dataset(dataset_id, download=True)
      except Exception as e:
        raise ValueError(f"Failed to load Minari dataset {dataset_id}: {e}") from e

      for episode in self.minari_dataset:
        # observation이 딕셔너리 형태인지 확인
        if isinstance(episode.observations, dict):
          obs_data = episode.observations["observation"]
        else:
          obs_data = episode.observations
        dataset_observations.extend(obs_data[:-1])
        dataset_next_observations.extend(obs_data[1:])
        dataset_actions.extend(episode.actions)
        dataset_rewards.extend(episode.rewards)
        dataset_terminations.extend(episode.terminations)
        dataset_truncations.extend(episode.truncations)

      p = 1
      if "simple" in dataset_id or "human" in dataset_id:
        p = p_simple
      elif "medium" in dataset_id or "cloned" in dataset_id:
        p = p_medium
      elif "expert" in dataset_id:
        p = p_expert

      # choose a random fraction of dataset
      dataset_indices = random.choice(
        key,
        len(dataset_observations),
        shape=(int(p * len(dataset_observations)),),
        replace=False,
      )

      print(f"Getting {int(p * len(dataset_observations))} from dataset {dataset_id}")

      all_observations.extend([dataset_observations[i] for i in dataset_indices])
      all_next_observations.extend(
        [dataset_next_observations[i] for i in dataset_indices]
      )
      all_actions.extend([dataset_actions[i] for i in dataset_indices])
      all_rewards.extend([dataset_rewards[i] for i in dataset_indices])
      all_terminations.extend([dataset_terminations[i] for i in dataset_indices])
      all_truncations.extend([dataset_truncations[i] for i in dataset_indices])

    print(f"Number of observations: {len(all_observations)}")
    print(f"Number of next observations: {len(all_next_observations)}")
    print(f"Number of actions: {len(all_actions)}")
    print(f"Number of rewards: {len(all_rewards)}")
    print(f"Number of terminations: {len(all_terminations)}")
    print(f"Number of truncations: {len(all_truncations)}")

    # mix everything together
    key, rng = random.split(key)
    indices = random.permutation(key, len(all_observations))

    all_observations = [all_observations[i] for i in indices]
    all_next_observations = [all_next_observations[i] for i in indices]
    all_actions = [all_actions[i] for i in indices]
    all_rewards = [all_rewards[i] for i in indices]
    all_terminations = [all_terminations[i] for i in indices]
    all_truncations = [all_truncations[i] for i in indices]

    dataset_dict = {
      "observations": jnp.array(all_observations),
      "next_observations": jnp.array(all_next_observations),
      "actions": jnp.array(all_actions),
      "rewards": jnp.array(all_rewards),
      "terminations": jnp.array(all_terminations),
      # "truncations": jnp.array(all_truncations)
    }

    if clip_to_eps:
      lim = 1 - eps
      dataset_dict["actions"] = jnp.clip(dataset_dict["actions"], -lim, lim)

    dataset_dict["masks"] = 1.0 - jnp.array(all_terminations).astype(jnp.float32)

    for k, v in dataset_dict.items():
      dataset_dict[k] = v.astype(jnp.float32)

    super().__init__(dataset_dict)


if __name__ == "__main__":
  a = MinariDataset(
    dataset_ids=["D4RL/antmaze/medium-play-v1"],
    p_simple=0.0,
    p_medium=1.0,
    p_expert=0.0,
    rng=random.PRNGKey(42),
  )
  b = a.sample_jax(
    256,
    keys=["observations", "actions", "rewards", "next_observations", "terminations"],
  )
  print(b)
