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
            0.2207*x1**2*x3 - 0.15625*x2 - 0.4414*x3 - 0.48842*x1*x3 - 0.57026*x1 - 0.13052*x1**2 + 0.081913*x1**3,
            0.12178*x1**3 - 0.40427*x1**2 - 0.7307*x1 - 1.2462*x3,

            -3.3 * x4,
            0.02864 * x4 * x6 ** 2 + 0.01389 * x4 * x6 - 0.005027 * x4 - 0.0001607 * x5 ** 3 + 0.003012 * x5 ** 2 * x6 - \
            0.04052 * x5 ** 2 + 0.01404 * x5 * x6 ** 2 + 0.5274 * x5 * x6 - 20.77 * x5 + 0.01186 * x6 ** 3 - 0.4624 * x6 ** 2 + 20.94 * x6,
            0.0004464 * x4 ** 2 * x6 - 0.0003257 * x4 ** 2 + 0.3126 * x4 * x6 ** 2 - 0.2281 * x4 * x6 +
            0.1664 * x4 - 0.0004464 * x5 ** 2 * x6 + 0.0003257 * x5 ** 2 - 0.3035 * x5 * x6 ** 2 + 0.2214 * x5 * x6 -
            0.1615 * x5 - 0.01382 * x6 ** 3 + 0.01009 * x6 ** 2 - 0.01478 * x6,

            1.005 * x8 - 0.14145 * x7 - 1.033 * x9 + 0.00030625 * x10 - 10.0 * x8 * x9,
            10.26 * x9 - 0.0058501 * x8 - 1.005 * x7 - 0.014974 * x10 + 10.0 * x8 * x9,
            - 0.23825 * x9 - 0.12046 * x10 + 0.021209 * x9 ** 2 + 0.2856 * x9 ** 3 - 0.00026434 * x10 ** 2,
            1.0739 * x9 - 0.05984 * x10 + 0.010536 * x9 ** 2 + 0.14187 * x9 ** 3 - 0.00013131 * x10 ** 2,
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





