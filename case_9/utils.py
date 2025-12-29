from torch import nn
import torch
import torch.nn.functional as F
import numpy as np


def get_default_device():
    # pick GPU if available, else CPU
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def to_device(data, device):
    # move tensor(s) to chosen device
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)


def uniform_sample_in_box(lo: torch.Tensor, hi: torch.Tensor,
                          num_samples) -> torch.Tensor:
    """
    Take uniform samples in the box lo <= x <= hi.
    @return samples A num_samples x x_dim tensor.
    """
    x_dim = lo.numel()
    assert (hi.shape == (x_dim, ))
    samples = torch.rand(num_samples, x_dim)
    samples = samples @ torch.diag(hi - lo)
    samples += torch.reshape(lo, (1, x_dim))

    return samples


def uniform_sample_on_box_boundary(lo: torch.Tensor, hi: torch.Tensor,
                                   num_samples) -> torch.Tensor:
    """
    Uniformly samples on the boundary of the box lo <= x <= hi
    """
    samples_in_box = uniform_sample_in_box(lo, hi, num_samples)
    x_dim = lo.numel()
    boundary_face_rand = torch.rand((num_samples, )) * 2 - 1
    for i in range(num_samples):
        boundary_face_index = int(
            (torch.abs(boundary_face_rand[i]) * x_dim).item())
        samples_in_box[i, boundary_face_index] = lo[
            boundary_face_index] if boundary_face_rand[i] < 0 else hi[
                boundary_face_index]
    return samples_in_box


def uniform_sample_in_region(lo: torch.Tensor, hi: torch.Tensor,
                             num_samples) -> torch.Tensor:

    num_samples_inner = int(0.8 * num_samples)
    num_samples_boundary = int(0.2 * num_samples)
    samples_in_box = uniform_sample_in_box(lo, hi, num_samples_inner)
    samples_on_boundary = uniform_sample_on_box_boundary(lo, hi, num_samples_boundary)

    samples = torch.cat((samples_in_box, samples_on_boundary), 0)
    return samples
