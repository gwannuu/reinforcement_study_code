import torch
import numpy as np


def from_numpy(*args, **kwargs):
    return torch.from_numpy(*args, **kwargs)


def get_numpy(tensor: torch.Tensor):
    return tensor.to("cpu").detach().numpy()


def torch_ify(np_array_or_other):
    if isinstance(np_array_or_other, np.ndarray):
        return from_numpy(np_array_or_other)
    else:
        return np_array_or_other


def np_ify(tensor_or_other):
    if isinstance(tensor_or_other, torch.autograd.Variable):
        return get_numpy(tensor_or_other)
    else:
        return tensor_or_other
