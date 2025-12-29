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


def uniform_sample_in_projector(lo: torch.Tensor, hi: torch.Tensor,
                             num_samples) -> torch.Tensor:

    # x1-x3, x4-x6
    # samples in the plant x1-x3
    x_dim = lo.numel()
    samples = torch.zeros(1, x_dim)
    num = 3
    for i in range(num):
        for j in range(i+1, num):
            sample_in_projector = np.zeros([100 ** 2, x_dim])
            X = np.linspace(lo[i], hi[i], 100)
            Y = np.linspace(lo[j], hi[j], 100)
            x, y = np.meshgrid(X, Y)
            sample_in_projector[:, i] = x.reshape(100 ** 2)
            sample_in_projector[:, j] = y.reshape(100 ** 2)
            samples = torch.cat((samples, torch.tensor(sample_in_projector, dtype=torch.float32)), 0)

    # samples in the plant x4-x6
    num = 6
    for i in range(3, num):
        for j in range(i + 1, num):
            sample_in_projector = np.zeros([100 ** 2, x_dim])
            X = np.linspace(lo[i], hi[i], 100)
            Y = np.linspace(lo[j], hi[j], 100)
            x, y = np.meshgrid(X, Y)
            sample_in_projector[:, i] = x.reshape(100 ** 2)
            sample_in_projector[:, j] = y.reshape(100 ** 2)
            samples = torch.cat((samples, torch.tensor(sample_in_projector, dtype=torch.float32)), 0)

    sample_in_projector = np.zeros([100 ** 2, x_dim])
    X = np.linspace(lo[1], hi[1], 100)
    Y = np.linspace(lo[3], hi[3], 100)
    x, y = np.meshgrid(X, Y)
    sample_in_projector[:, 1] = x.reshape(100 ** 2)
    sample_in_projector[:, 3] = y.reshape(100 ** 2)
    samples = torch.cat((samples, torch.tensor(sample_in_projector, dtype=torch.float32)), 0)
    return samples


def del_tensor_ele_n(arr, con):
    y = arr.detach()
    con = con.squeeze(-1)
    index = torch.nonzero(con >= 1e-6, as_tuple=False)
    x = torch.index_select(y, dim=0, index=index.squeeze())
    x.requires_grad = True
    return x


def tensor_shuffle(arr):
    y = arr.detach()
    # y = arr
    idx = torch.randperm(y.shape[0])
    x = y[idx, :].view(y.size())
    x.requires_grad = True
    return x


