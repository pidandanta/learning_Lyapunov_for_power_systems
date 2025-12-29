import torch
import numpy as np
import scipy
import scipy.linalg


def test_system(x):
    if isinstance(x, np.ndarray):
        cos = np.cos
        sin = np.sin
    elif isinstance(x, torch.Tensor):
        cos = torch.cos
        sin = torch.sin
    y = []
    for i in range(len(x)):
        x1 = x[i][0]
        x2 = x[i][1]
        x3 = x[i][2]
        x4 = x[i][3]
        x5 = x[i][4]
        x6 = x[i][5]
        x7 = x[i][6]
        x8 = x[i][7]
        x9 = x[i][8]
        x10 = x[i][9]

        f = [
            x2,
            0.2207 * (x1 ** 2) * x3 - 0.15625 * x2 - 0.4414 * x3 - 0.48842 * x1 * x3 - 0.57026 * x1 - \
                    0.13052 * (x1 ** 2) + 0.081913 * (x1 ** 3),
            0.12178 * (x1 ** 3) - 0.40427 * (x1 ** 2) - 0.7307 * x1 - 1.2462 * x3,
            0.53756 * (x5 ** 3) - 5.8633 * (x5 ** 2) - 3.2253 * x5 - 0.61134 * x6 ** 3 + 5.6445 * x6 ** 2 + \
                    3.668 * x6 - 0.62547 * x4,
            1.6127 * x5 ** 3 - 17.59 * x5 ** 2 - 9.676 * x5 - 1.8341 * x6 ** 3 + 16.934 * x6 ** 2 + \
                    11.004 * x6 - 1.7764 * x4,
            0.024754 * x4 ** 3 + 0.12761 * x4 ** 2 * x5 + 0.022862 * x4 ** 2 * x6 - 0.037846 * x4 ** 2 - \
                    0.35467 * x4 * x5 ** 2 + 0.8342 * x4 * x5 * x6 - 0.1951 * x4 * x5 - 0.34433 * x4 * x6 ** 2 + \
                    0.023739 * x4 * x6 + 0.12153 * x4 - 0.10444 * x5 ** 3 - 1.7687 * x5 ** 2 * x6 + 1.1391 * x5 ** 2 + \
                    1.2968 * x5 * x6 ** 2 - 0.97293 * x5 * x6 + 0.62662 * x5 + 0.24991 * x6 ** 3 + \
                    0.05571 * x6 ** 2 - 0.77327 * x6,
            - 0.047126 * x7 - 0.2 * x8 - 0.17888 * x9 - 1.0 * x8 * x9,
            0.2 * x7 - 0.0025528 * x8 + 1.01 * x9 + 0.0094819 * x10 + x7 * x9,
            0.036386 * x9 ** 3 + 0.018036 * x9 ** 2 - 0.097302 * x9 + 0.11282 * x10,
            - 0.040388 * x9 ** 3 - 0.020023 * x9 ** 2 - 0.9012 * x9 - 0.12524 * x10
        ]
        y.append(f)
    y = torch.tensor(y)
    return y


def test_system_v1(x):
    if isinstance(x, np.ndarray):
        cos = np.cos
        sin = np.sin
    elif isinstance(x, torch.Tensor):
        cos = torch.cos
        sin = torch.sin
    y = []
    for i in range(len(x)):
        x1 = x[i][0]
        x2 = x[i][1]
        x3 = x[i][2]

        f = [
            314.16 * x2,
            0.2207 * (x1 ** 2) * x3 - 0.15625 * x2 - 0.4414 * x3 - 0.48842 * x1 * x3 - 0.57026 * x1 - \
                    0.13052 * (x1 ** 2) + 0.081913 * (x1 ** 3),
            0.12178 * (x1 ** 3) - 0.40427 * (x1 ** 2) - 0.7307 * x1 - 1.2462 * x3
        ]
        y.append(f)
    y = torch.tensor(y)
    return y


# Two-SG Versus Infinite Bus System
class TSGVIBS:
    def __init__(self, dtype):
        self.dtype = dtype

    def dynamics(self, x):
        # Compute the time derivative of the state.
        # The dynamics is explained in
        # Minimum Snap Trajectory Generation for TSGVIBS
        x1 = x[0]
        x2 = x[1]
        x3 = x[2]
        x4 = x[3]

        if isinstance(x, np.ndarray):
            x2dot = 0.2499 * x1 ** 3 - 0.2498 * x1 ** 2 * x3 + 0.2498 * x1 * x3 ** 2 + 0.02 * x1 * x3 - \
                    1.499 * x1 - 0.08327 * x3 ** 3 - 0.01 * x3 ** 2 + 0.4996 * x3 - 0.4 * x2
            x4dot = -0.08327 * x1 ** 3 + 0.2498 * x1 ** 2 * x3 + 0.01 * x1 ** 2 - 0.2498 * x1 * x3 ** 2 - 0.02 * x1 * \
                    x3 + 0.4996 * x1 + 0.1664 * x3 ** 3 + 0.025 * x3 ** 2 - 0.9987 * x3 - 0.4 * x4
            return np.array([x2, x2dot, x4, x4dot])
        elif isinstance(x, torch.Tensor):
            x2dot = 0.2499 * x1 ** 3 - 0.2498 * x1 ** 2 * x3 + 0.2498 * x1 * x3 ** 2 + 0.02 * x1 * x3 - \
                    1.499 * x1 - 0.08327 * x3 ** 3 - 0.01 * x3 ** 2 + 0.4996 * x3 - 0.4 * x2
            x4dot = -0.08327 * x1 ** 3 + 0.2498 * x1 ** 2 * x3 + 0.01 * x1 ** 2 - 0.2498 * x1 * x3 ** 2 - 0.02 * x1 * \
                    x3 + 0.4996 * x1 + 0.1664 * x3 ** 3 + 0.025 * x3 ** 2 - 0.9987 * x3 - 0.4 * x4
            return torch.cat((x2.view(1), x2dot.view(1),
                              x4.view(1), x4dot.view(1)))

    def dynamics_precise(self, x):
        x1 = x[0]
        x2 = x[1]
        x3 = x[2]
        x4 = x[3]
        if isinstance(x, np.ndarray):
            x2dot = 0.02 * np.cos(x1) * np.cos(x3) - 0.02 * np.cos(x1) - 0.9998 * np.sin(
                x1) - 0.4 * x2 + 0.4996 * np.cos(
                x1) * np.sin(x3) - 0.4996 * np.cos(x3) * np.sin(x1) + 0.02 * np.sin(x1) * np.sin(x3)
            x4dot = 0.4996 * np.cos(x3) * np.sin(x1) - 0.03 * np.cos(x3) - 0.4991 * np.sin(x3) - 0.02 * np.cos(x1) * \
                    np.cos(x3) - 0.4996 * np.cos(x1) * np.sin(x3) - 0.4 * x4 - 0.02 * np.sin(x1) * np.sin(x3) + 0.05
            return np.array([x2, x2dot, x4, x4dot])
        elif isinstance(x, torch.Tensor):
            x2dot = 0.02 * torch.cos(x1) * torch.cos(x3) - 0.02 * torch.cos(x1) - 0.9998 * torch.sin(x1) - 0.4 * x2 + \
                    0.4996 * torch.cos(x1) * torch.sin(x3) - 0.4996 * torch.cos(x3) * torch.sin(x1) + \
                    0.02 * torch.sin(x1) * torch.sin(x3)
            x4dot = 0.4996 * torch.cos(x3) * torch.sin(x1) - 0.03 * torch.cos(x3) - 0.4991 * torch.sin(x3) - \
                    0.02 * torch.cos(x1) * torch.cos(x3) - 0.4996 * torch.cos(x1) * torch.sin(x3) - 0.4 * x4 - \
                    0.02 * torch.sin(x1) * torch.sin(x3) + 0.05
            return torch.cat((x2.view(1), x2dot.view(1),
                              x4.view(1), x4dot.view(1)))

    def dynamics_discrete(self, x, dt):

        return x + self.dynamics(x) * dt





