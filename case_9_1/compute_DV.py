import dreal
from dreal import *
import numpy as np


def DV(result):
    x1 = Variable("x1")
    x2 = Variable("x2")
    x3 = Variable("x3")
    x4 = Variable("x4")
    x5 = Variable("x5")
    x6 = Variable("x6")

    vars_ = [x1, x2, x3, x4, x5, x6]
    '''
    f_system = [x2,
                0.1967 - 0.0312 * cos(x1 - x4) - 0.395 * sin(x1 - x4) - 0.157 * cos(x1) - 0.0085 * cos(
                    x4) - 0.472 * sin(x1) - 0.0722 * sin(x4)
                          - 0.0307 * x3 * cos(x1 - x4) - 0.0296 * x6 * cos(x1 - x4) - 0.388 * x3 * sin(
                            x1 - x4) - 0.373 * x6 * sin(x1 - x4) - 0.155 * x3 * cos(x1)
                          - 0.00805 * x6 * cos(x4) - 0.464 * x3 * sin(x1) - 0.0684 * x6 * sin(
                            x4) - 0.092 * x3 ** 2 - 0.0291 * x3 * x6 * cos(x1 - x4) - 0.367 * x3 * x6 * sin(x1 - x4)
                          - 0.187 * x3,
                 0.224 * cos(x1 - x4) - 0.625 * x3 - 0.0178 * sin(x1 - x4) + 0.252 * cos(x1 + 0.36) + 0.212 * x6 * cos(
                     x1 - x4) - 0.0168 * x6 * sin(x1 - x4) - 0.4598,
                 x5,
                0.177 * sin(x1 - x4) - 0.0565 * cos(x1 - x4) - 0.139 * x6 - 0.00117 * cos(x1) - 0.135 * cos(
                    x4) - 0.0565 * sin(x1) - 0.309 * sin(x4) - 0.0555 * x3 * cos(x1 - x4) - 0.0534 * x6 * cos(
                    x1 - x4) + 0.174 * x3 * sin(x1 - x4) + 0.168 * x6 * sin(x1 - x4) - 0.00115 * x3 * cos(
                    x1) - 0.128 * x6 * cos(x4) - 0.0556 * x3 * sin(x1) - 0.292 * x6 * sin(
                    x4) - 0.0656 * x6 ** 2 - 0.0525 * x3 * x6 * cos(x1 - x4) +
                          0.165 * x3 * x6 * sin(x1 - x4) + 0.1927,
                 0.139 * cos(x1 - x4) - 0.519 * x6 + 0.0442 * sin(x1 - x4) + 0.21 * cos(x4 + 0.492) + 0.137 * x3 * cos(
                     x1 - x4) + 0.0435 * x3 * sin(x1 - x4) - 0.3241
                 ]
    '''
    f_system = [x2,
                0.322*x4 - 0.373*x3 - 0.867*x1 - 0.0376*x6 - 0.852*x1*x3 - 0.0312*x1*x4 - 0.373*x1*x6 + 0.388*x3*x4 - 0.0291*x3*x6 +
                0.305*x4*x6 + 0.0943*x1**2 - 0.092*x3**2 + 0.0199*x4**2,
                0.0178*x4 - 0.625*x3 - 0.107*x1 + 0.212*x6 + 0.224*x1*x4 - 0.0168*x1*x6 + 0.0168*x4*x6 - 0.23*x1**2 - 0.112*x4**2,
                x5,
                0.121*x1 - 0.0567*x3 - 0.486*x4 - 0.32*x6 + 0.119*x1*x3 - 0.0565*x1*x4 + 0.168*x1*x6 - 0.174*x3*x4 - 0.0525*x3*x6 -
                0.46*x4*x6 + 0.0288*x1**2 + 0.096*x4**2 - 0.0656*x6**2,
                0.0442*x1 + 0.137*x3 - 0.144*x4 - 0.519*x6 + 0.0435*x1*x3 + 0.139*x1*x4 - 0.0435*x3*x4 - 0.0695*x1**2 - 0.162*x4**2
                 ]

    V_learn = 28.7 * x1 ** 2 - 0.753 * x1 * x2 - 33.3 * x1 * x3 + 32.2 * x1 * x4 - 0.262 * x1 * x5 + 24.2 * x1 * x6 + 14.7 * x2 ** 2 - \
              1.04 * x2 * x3 - 18.2 * x2 * x4 + 29.1 * x2 * x5 - 1.87 * x2 * x6 - 2.96 * x3 ** 2 + 0.864 * x3 * x4 - 3.47 * x3 * x5 + \
              16.1 * x3 * x6 - 27.2 * x4 ** 2 - 8.91 * x4 * x5 + 45.0 * x4 * x6 + 22.6 * x5 ** 2 - 34.3 * x5 * x6 + 27.2 * x6 ** 2

    # V_learn = V
    lie_derivative_of_V = Expression(0)

    for i in range(len(vars_)):
        lie_derivative_of_V += f_system[i] * V_learn.Differentiate(vars_[i])

    answers = {}
    x = result[0]
    V = np.zeros_like(x)
    DV = np.zeros_like(x)

    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            for n in range(len(vars_)):
                answers[vars_[n]] = result[n][i][j]
            V[i][j] = V_learn.Evaluate(answers)
            DV[i][j] = lie_derivative_of_V.Evaluate(answers)

    # print(lie_derivative_of_V)
    return V, DV


# DV()