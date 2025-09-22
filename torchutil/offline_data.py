import minari


def parsing_batch(batch):
    """
    return: obs, actions, rewards, terminals, next_obs
    """
    obs = batch["observations"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    terminals = batch["terminals"]
    next_obs = batch["next_observations"]
    return obs, actions, rewards, terminals, next_obs
