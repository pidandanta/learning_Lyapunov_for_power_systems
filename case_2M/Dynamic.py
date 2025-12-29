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
        '''
        f = [
            x2,
            16.9715 * cos(x1) * sin(x3) - 31.6131 * cos(x1) - 50.8269 * sin(x1) - 1.9718 * cos(x1) * cos(
                x3) - 5.0 * x2 - 16.9715 * cos(x3) * sin(x1) - 1.9718 * sin(x1) * sin(x3) + 33.5849,
            x4,
            11.3986 * cos(x3) * sin(x1) - 47.2723 * cos(x3) - 87.4618 * sin(x3) - 1.2088 * cos(x1) * cos(
                x3) - 5.0 * x4 - 11.3986 * cos(x1) * sin(x3) - 1.2088 * sin(x1) * sin(x3) + 48.4811
            ]
        '''
        '''
        f = [
            x2,
            9.0999 * x1 ** 3 - 9.3839 * x1 ** 2 * x3 + 13.661 * x1 ** 2 + 9.3839 * x1 * x3 ** 2 - 3.0254 * x1 * x3 -
            54.599 * x1 - 3.1281 * x3 ** 3 + 1.5127 * x3 ** 2 + 18.768 * x3 - 2 * x2,
            x4,
            - 2.0882 * x1 ** 3 + 6.2643 * x1 ** 2 * x3 + 0.95442 * x1 ** 2 - 6.2643 * x1 * x3 ** 2 - 1.9088 * x1 * x3 +
            12.529 * x1 + 12.342 * x3 ** 3 + 19.167 * x3 ** 2 - 74.054 * x3 - 1.3333 * x4
        ]
        '''
        f = [
            x2,
            0.02*cos(x1)*cos(x3)-0.02*cos(x1)-0.9998*sin(x1)-0.40*x2+0.4996*cos(x1)*sin(x3) -
            0.4996*cos(x3)*sin(x1)+0.02*sin(x1)*sin(x3),
            x4,
            0.4996*cos(x3)*sin(x1)-0.0299*cos(x3)-0.4991*sin(x3)-0.02*cos(x1)*cos(x3) -
            0.4996*cos(x1)*sin(x3)-0.5*x4-0.02*sin(x1)*sin(x3)+0.05
        ]
        y.append(f)
    y = torch.tensor(y)
    return y


def test_system_v1(x):
    y = []
    for i in range(len(x)):
        x1 = x[i][0]
        x2 = x[i][1]
        x3 = x[i][2]
        x4 = x[i][3]
        x5 = x[i][4]
        x6 = x[i][5]
        f = [x2,
             0.322*x4 - 0.373*x3 - 0.867*x1 - 0.0376*x6 - 0.852*x1*x3 - 0.0312*x1*x4 - 0.373*x1*x6 + 0.388*x3*x4 -
             0.0291*x3*x6 + 0.305*x4*x6 + 0.0943*x1**2 - 0.092*x3**2 + 0.0199*x4**2,
             0.0178 * x4 - 0.625 * x3 - 0.107 * x1 + 0.212 * x6 + 0.224 * x1 * x4 - 0.0168 * x1 * x6 +
             0.0168 * x4 * x6 - 0.23 * x1 ** 2 - 0.112 * x4 ** 2,
             x5,
             0.121 * x1 - 0.0567 * x3 - 0.486 * x4 - 0.32 * x6 + 0.119 * x1 * x3 - 0.0565 * x1 * x4 +
             0.168 * x1 * x6 - 0.174 * x3 * x4 - 0.0525 * x3 * x6 - 0.46 * x4 * x6 + 0.0288 * x1 **2 +
             0.096 * x4 ** 2 - 0.0656 * x6 ** 2,
             0.0442 * x1 + 0.137 * x3 - 0.144 * x4 - 0.519 * x6 + 0.0435 * x1 * x3 + 0.139 * x1 * x4 -
             0.0435 * x3 * x4 - 0.0695 * x1 ** 2 - 0.162 * x4 ** 2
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





