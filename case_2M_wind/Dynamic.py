import torch
import numpy as np
import scipy
import scipy.linalg


def test_system(x):
    if isinstance(x, np.ndarray):
        cos = np.cos
        sin = np.sin
        atan = np.atan
    elif isinstance(x, torch.Tensor):
        cos = torch.cos
        sin = torch.sin
        atan = torch.atan
    y = []
    x_eq = [0.9351, -0.2759, 0.9, 0.3440, 0., 1.0502, 0.7437, 0.7294, 0.7247]
    for i in range(len(x)):
        x1 = x[i][0] + x_eq[0]
        x2 = x[i][1] + x_eq[1]
        x3 = x[i][2] + x_eq[2]
        x4 = x[i][3] + x_eq[3]
        x5 = x[i][4] + x_eq[4]
        x6 = x[i][5] + x_eq[5]
        x7 = x[i][6] + x_eq[6]
        x8 = x[i][7] + x_eq[7]
        x9 = x[i][8] + x_eq[8]

        f = [
            1.2 * x3 - 0.0596 * (7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) * (
                        0.0504 * cos(0.101 - 1.0 * atan(x1 / x2)) + 0.182 * sin(
                    0.101 - 1.0 * atan(x1 / x2)) + 0.00558 * (7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) + 1.0 * x6 * (
                                    0.0455 * cos(x4 + atan(x1 / x2) - 0.0814) - 0.151 * sin(
                                x4 + atan(x1 / x2) - 0.0814))) + (0.0596 * (
                        0.104 * x3 ** 5 - 1.98 * x3 ** 4 + 8.62 * x3 ** 3 - 16.2 * x3 ** 2 + 12.8 * x3 - 2.62)) / x3 - 1.08,
            5.0 * (7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) * (
                        0.182 * cos(0.101 - 1.0 * atan(x1 / x2)) - 0.0504 * sin(0.101 - 1.0 * atan(x1 / x2)) - 0.338 * (
                            7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) + x6 * (
                                    0.151 * cos(x4 + atan(x1 / x2) - 0.0814) + 0.0455 * sin(
                                x4 + atan(x1 / x2) - 0.0814))) + 13.6 * x1 ** 2 + 13.6 * x2 ** 2 - 1.8,
            (0.119 * (
                        0.104 * x3 ** 5 - 1.98 * x3 ** 4 + 8.62 * x3 ** 3 - 16.2 * x3 ** 2 + 12.8 * x3 - 2.62)) / x3 - 0.119 * (
                        7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) * (
                        0.0504 * cos(0.101 - 1.0 * atan(x1 / x2)) + 0.182 * sin(
                    0.101 - 1.0 * atan(x1 / x2)) + 0.00558 * (7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) + 1.0 * x6 * (
                                    0.0455 * cos(x4 + atan(x1 / x2) - 0.0814) - 0.151 * sin(
                                x4 + atan(x1 / x2) - 0.0814))),

            x5,
            0.0454 * (0.047 * cos(0.101 - 1.0 * atan(x1 / x2)) - 0.17 * sin(0.101 - 1.0 * atan(x1 / x2))) * (
                        7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) - 0.156 * x6 * (
                        0.627 * x6 + 0.546 * cos(x4 + 0.0195) + 2.1 * sin(x4 + 0.0195) + (
                            0.0455 * cos(x4 + atan(x1 / x2) - 0.0814) + 0.151 * sin(x4 + atan(x1 / x2) - 0.0814)) * (
                                    7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2)) + 0.0454 * x6 * (
                        0.509 * cos(x4 + 0.0195) - 1.96 * sin(x4 + 0.0195)) + 0.299,
            0.271 * cos(x4 + 0.0195) - 0.468 * x6 - 0.0706 * sin(x4 + 0.0195) + 0.129 * (
                        0.151 * cos(x4 + atan(x1 / x2) - 0.0814) - 0.0455 * sin(x4 + atan(x1 / x2) - 0.0814)) * (
                        7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) + 0.224,

            8.33 - 11.2 * x7,
            -(1.0 * ((0.00743 * x9 + (0.119 * x7 * (0.002 * x7 - 1.02)) / x9 - (
                        0.119 * x8 * (0.002 * x8 - 0.995)) / x9) / x9 ** 2 + (
                                 40.0 * x8 * (0.002 * x8 - 0.995)) / x9 + 40.0)) / ((0.015 * x8 - 3.73) / x9 - 1.0),
            (0.119 * x8 * (0.002 * x8 - 0.995)) / x9 - (0.119 * x7 * (0.002 * x7 - 1.02)) / x9 - 0.00743 * x9,

            ]
        y.append(f)
    y = torch.tensor(y)
    return y


def test_system_wind(x):
    if isinstance(x, np.ndarray):
        cos = np.cos
        sin = np.sin
        atan = np.atan
    elif isinstance(x, torch.Tensor):
        cos = torch.cos
        sin = torch.sin
        atan = torch.atan
    y = []
    for i in range(len(x)):
        x1 = x[i][0]
        x2 = x[i][1]
        x3 = x[i][2]
        x4 = x[i][3]
        x5 = x[i][4]
        x6 = x[i][5]

        f = [
            1.2 * x3,
            13.6 * (x2 - 0.276) ** 2 + 13.6 * (x1 + 0.935) ** 2 + 5.0 * (
                    7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                            0.18 * cos(atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) + 0.0496 * sin(
                        atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) + (x6 + 1.05) * (
                                        0.151 * cos(x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263) + 0.0455 * sin(
                                    x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263)) - 0.338 * (
                                        7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2)) - 1.96,

            (7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                    0.0021 * cos(atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) + 0.0076 * sin(
                atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416)) + 0.0447 * (x6 + 1.05) * (
                            0.509 * cos(x4 + 0.304) - 1.96 * sin(x4 + 0.304)) + (
                            1.52 * x3 - 1.93 * (x3 + 0.9) ** 2 + 1.03 * (x3 + 0.9) ** 3 - 0.236 * (
                                x3 + 0.9) ** 4 + 0.0124 * (x3 + 0.9) ** 5 + 1.06) / (x3 + 0.9) - 0.119 * (
                            7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                            0.0496 * cos(atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) - 0.18 * sin(
                        atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) + (x6 + 1.05) * (
                                        0.0455 * cos(x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263) - 0.151 * sin(
                                    x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263)) + 0.00558 * (
                                        7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2)) + 0.0226,

            x5,

            (7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                    0.0021 * cos(atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416) + 0.0076 * sin(
                atan((x1 + 0.935) / (x2 - 0.276)) - 0.0416)) + 0.0447 * (x6 + 1.05) * (
                            0.509 * cos(x4 + 0.304) - 1.96 * sin(x4 + 0.304)) - 0.156 * (x6 + 1.05) * (
                            0.627 * x6 + 0.538 * cos(x4 + 0.304) + 2.07 * sin(x4 + 0.304) + (
                                7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                                        0.0455 * cos(x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263) + 0.151 * sin(
                                    x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263)) + 0.658) + 0.272,

            0.267 * cos(x4 + 0.304) - 0.468 * x6 - 0.0695 * sin(x4 + 0.304) + (
                    7.13 * (x2 - 0.276) ** 2 + 7.13 * (x1 + 0.935) ** 2) ** (1 / 2) * (
                            0.0195 * cos(x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263) - 0.00587 * sin(
                        x4 + atan((x1 + 0.935) / (x2 - 0.276)) + 0.263)) - 0.273,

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





