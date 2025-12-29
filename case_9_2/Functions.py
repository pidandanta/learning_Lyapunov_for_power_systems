# -*- coding: utf-8 -*-
import dreal
from wrapt_timeout_decorator import *
from dreal import *
import torch
import numpy as np
import random
from LyapunovNetwork import LyapunovNet


@timeout(180, use_signals=False)
def CheckLyapunov(x, f, V, ball_lb, ball_ub, config, epsilon):
    # Given a dynamical system dx/dt = f(x,u) and candidate Lyapunov function V
    # Check the Lyapunov conditions within a domain around the origin (ball_lb ≤ sqrt(∑xᵢ²) ≤ ball_ub).
    # If it return unsat, then there is no state violating the conditions.

    ball = Expression(0)
    lie_derivative_of_V = Expression(0)

    for i in range(len(x)):
        ball += x[i] * x[i]
        lie_derivative_of_V += f[i] * V.Differentiate(x[i])
    ball_in_bound = logical_and(ball_lb*ball_lb <= ball, ball <= ball_ub*ball_ub)

    # Constraint: x ∈ Ball → (V(c, x) > 0 ∧ Lie derivative of V <= 0)
    condition = logical_imply(ball_in_bound, lie_derivative_of_V <= epsilon)
    return CheckSatisfiability(logical_not(condition), config)


@timeout(180, use_signals=True)
def CheckLyapunov_v1(x, f, V, ball_lb, ball_ub, config, epsilon):
    # Given a dynamical system dx/dt = f(x,u) and candidate Lyapunov function V
    # Check the Lyapunov conditions within a domain around the origin (ball_lb ≤ sqrt(∑xᵢ²) ≤ ball_ub).
    # If it return unsat, then there is no state violating the conditions.

    ball = Expression(0)
    lie_derivative_of_V = Expression(0)

    for i in range(len(x)):
        ball += x[i] * x[i]
        lie_derivative_of_V += f[i] * V.Differentiate(x[i])
    ball_in_bound = logical_and(ball_lb*ball_lb <= ball, ball <= ball_ub*ball_ub,
                                ball_lb <= x[0] ** 2, x[0] ** 2 <= ball_ub,
                                ball_lb <= x[1] ** 2, x[1] ** 2 <= ball_ub,
                                ball_lb <= x[2] ** 2, x[2] ** 2 <= ball_ub,
                                ball_lb <= x[3] ** 2, x[3] ** 2 <= ball_ub,
                                ball_lb <= x[4] ** 2, x[4] ** 2 <= ball_ub,
                                ball_lb <= x[5] ** 2, x[5] ** 2 <= ball_ub,
                                )

    # Constraint: x ∈ Ball → (V(c, x) > 0 ∧ Lie derivative of V <= 0)
    condition = logical_imply(ball_in_bound, lie_derivative_of_V <= epsilon)
    return CheckSatisfiability(logical_not(condition), config)


def AddCounterexamples(x, CE, N):
    # Adding CE back to sample set
    c = []
    nearby = []
    for i in range(CE.size()):
        c.append(CE[i].mid())
        lb = CE[i].lb()
        ub = CE[i].ub()
        nearby_ = np.linspace(lb, ub, N)
        nearby.append(nearby_)
    for i in range(N):
        n_pt = []
        for j in range(x.shape[1]):
            n_pt.append(nearby[j][i])
        x = torch.cat((x, torch.tensor([n_pt])), 0)
    return x


def dtanh(s):
    # Derivative of activation
    return 1.0 - s ** 2


def Tune(x):
    # Circle function values
    y = []
    for r in range(0, len(x)):
        v = 0.0
        for j in range(x.shape[1]):
            v += x[r][j] ** 2
        # y.append([torch.sqrt(v)])
        y.append(v)
    y = torch.tensor(y)
    return y.unsqueeze(-1)


def Tune_px(x, monomials, basis):
    # Circle function values
    x_dim = x.shape[1]
    p = x.cpu().t().detach().numpy()
    '''
    Q = np.array([1.5716, 1.3473, 0.9505, 1.1358, 0.4810, 0.7907, 0.0629, 1.1477, 0.6566, 1.2936, 0.3352,
                  0.1468, 0.7073, 0.9932, 1.6488, 0.2337, 0.1073, 1.1887, 0.6861, -0.0334, 1.2803])
    '''
    Q = np.array([2.1679, 2.2633, 2.6490, 2.3259, 0.6030, 2.9479, -0.1334, 1.9241, 1.7785, 2.8286, 0.3651,
                  0.4489, 1.5747, 0.1500, 2.7290, 1.2435, 1.1812, 2.0833, 2.6561, 1.0516, 1.3183])

    # Q1 = Q1.to(x.device)
    # out = torch.bmm(torch.matmul(x, Q1).unsqueeze(1), x.unsqueeze(2)).squeeze(2)
    Q = Q.reshape((Q.shape[0], 1))
    ret = np.array(basis(p[0], p[1], p[2], p[3], p[4], p[5])[1+x_dim:])
    ret = np.dot(ret.T, Q)
    y = torch.tensor(ret)
    return y


def symbolic_sys(vars_, model):
    # dReal variables
    x1 = vars_[0]
    x2 = vars_[1]
    x3 = vars_[2]
    x4 = vars_[3]
    x5 = vars_[4]
    x6 = vars_[5]

    # Lyapunov ANN parameters (weight and bias)
    v1 = vars_
    for layer in model.f.net:
        if isinstance(layer, torch.nn.Linear):
            v1 = np.dot(v1, layer.weight.cpu().data.numpy().T) + layer.bias.cpu().data.numpy()  # w/ bias layer 1
        elif isinstance(layer, torch.nn.Tanh):
            va1 = []
            for j in range(0, len(v1)):
                va1.append(tanh(v1[j]))
            v1 = va1

    # Positive definite network: y = x^T * (f_NN(x)^T * f_NN(x)) * x
    va1 = []
    for j in range(0, len(v1)):
        va1.append(vars_[j] ** 2 * v1[j] ** 2)
    V_learn = sum(va1)

    # Computing symbolic dynamics
    f_out_sym = [x2,
                 0.322*x4 - 0.373*x3 - 0.867*x1 - 0.0376*x6 - 0.852*x1*x3 - 0.0312*x1*x4 - 0.373*x1*x6 + 0.388*x3*x4 - 0.0291*x3*x6 +
                 0.305*x4*x6 + 0.0927*x1**2*x3 + 0.197*x1*x4**2 - 0.197*x1**2*x4 + 0.0154*x3*x4**2 + 0.0148*x1**2*x6 + 0.0188*x4**2*x6 +
                 0.0943*x1**2 + 0.144*x1**3 - 0.092*x3**2 + 0.0199*x4**2 - 0.0537*x4**3 - 0.0307*x1*x3*x4 - 0.367*x1*x3*x6 - 0.0296*x1*x4*x6 +
                 0.367*x3*x4*x6,
                 0.0178*x4 - 0.625*x3 - 0.107*x1 + 0.212*x6 + 0.224*x1*x4 - 0.0168*x1*x6 + 0.0168*x4*x6 + 0.00888*x1*x4**2 - 0.00888*x1**2*x4 -
                 0.106*x1**2*x6 - 0.106*x4**2*x6 - 0.23*x1**2 + 0.0178*x1**3 - 0.112*x4**2 - 0.00296*x4**3 + 0.212*x1*x4*x6,
                 x5,
                 0.121*x1 - 0.0567*x3 - 0.486*x4 - 0.32*x6 + 0.119*x1*x3 - 0.0565*x1*x4 + 0.168*x1*x6 - 0.174*x3*x4 - 0.0525*x3*x6 - 0.46*x4*x6 +
                 0.0283*x1**2*x3 - 0.0887*x1*x4**2 + 0.0887*x1**2*x4 + 0.0278*x3*x4**2 + 0.0267*x1**2*x6 + 0.0908*x4**2*x6 + 0.0288*x1**2 - 0.0201*x1**3 +
                 0.096*x4**2 + 0.0811*x4**3 - 0.0656*x6**2 - 0.0555*x1*x3*x4 + 0.165*x1*x3*x6 - 0.0534*x1*x4*x6 - 0.165*x3*x4*x6,
                 0.0442*x1 + 0.137*x3 - 0.144*x4 - 0.519*x6 + 0.0435*x1*x3 + 0.139*x1*x4 - 0.0435*x3*x4 - 0.0683*x1**2*x3 - 0.0221*x1*x4**2 +
                 0.0221*x1**2*x4 - 0.0683*x3*x4**2 - 0.0695*x1**2 - 0.00737*x1**3 - 0.162*x4**2 + 0.0239*x4**3 + 0.137*x1*x3*x4
                 ]

    return V_learn, f_out_sym


def symbolic_sys_v1(vars_, model):
    # dReal variables
    x1 = vars_[0]
    x2 = vars_[1]
    x3 = vars_[2]
    x4 = vars_[3]
    x5 = vars_[4]
    x6 = vars_[5]

    # Lyapunov ANN parameters (weight and bias)
    v1 = vars_
    for layer in model.f.net:
        if isinstance(layer, torch.nn.Linear):
            v1 = np.dot(v1, layer.weight.cpu().data.numpy().T) + layer.bias.cpu().data.numpy()  # w/ bias layer 1
        elif isinstance(layer, torch.nn.Softplus):
            va1 = []
            for j in range(0, len(v1)):
                va1.append(dreal.log(1.0 + dreal.exp(v1[j])))
            v1 = va1

    # Positive definite network: y = x^T * f_NN(x) * x
    va1 = []
    for j in range(0, len(v1)):
        va1.append(vars_[j] ** 2 * v1[j])
    V_learn = sum(va1)

    # Computing symbolic dynamics
    '''
    f_out_sym = [x2,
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
    '''

    f_out_sym = [x2,
                 0.322*x4 - 0.373*x3 - 0.867*x1 - 0.0376*x6 - 0.852*x1*x3 - 0.0312*x1*x4 - 0.373*x1*x6 + 0.388*x3*x4 - 0.0291*x3*x6 +
                 0.305*x4*x6 + 0.0927*x1**2*x3 + 0.197*x1*x4**2 - 0.197*x1**2*x4 + 0.0154*x3*x4**2 + 0.0148*x1**2*x6 + 0.0188*x4**2*x6 +
                 0.0943*x1**2 + 0.144*x1**3 - 0.092*x3**2 + 0.0199*x4**2 - 0.0537*x4**3 - 0.0307*x1*x3*x4 - 0.367*x1*x3*x6 - 0.0296*x1*x4*x6 +
                 0.367*x3*x4*x6,
                 0.0178*x4 - 0.625*x3 - 0.107*x1 + 0.212*x6 + 0.224*x1*x4 - 0.0168*x1*x6 + 0.0168*x4*x6 + 0.00888*x1*x4**2 - 0.00888*x1**2*x4 -
                 0.106*x1**2*x6 - 0.106*x4**2*x6 - 0.23*x1**2 + 0.0178*x1**3 - 0.112*x4**2 - 0.00296*x4**3 + 0.212*x1*x4*x6,
                 x5,
                 0.121*x1 - 0.0567*x3 - 0.486*x4 - 0.32*x6 + 0.119*x1*x3 - 0.0565*x1*x4 + 0.168*x1*x6 - 0.174*x3*x4 - 0.0525*x3*x6 - 0.46*x4*x6 +
                 0.0283*x1**2*x3 - 0.0887*x1*x4**2 + 0.0887*x1**2*x4 + 0.0278*x3*x4**2 + 0.0267*x1**2*x6 + 0.0908*x4**2*x6 + 0.0288*x1**2 - 0.0201*x1**3 +
                 0.096*x4**2 + 0.0811*x4**3 - 0.0656*x6**2 - 0.0555*x1*x3*x4 + 0.165*x1*x3*x6 - 0.0534*x1*x4*x6 - 0.165*x3*x4*x6,
                 0.0442*x1 + 0.137*x3 - 0.144*x4 - 0.519*x6 + 0.0435*x1*x3 + 0.139*x1*x4 - 0.0435*x3*x4 - 0.0683*x1**2*x3 - 0.0221*x1*x4**2 +
                 0.0221*x1**2*x4 - 0.0683*x3*x4**2 - 0.0695*x1**2 - 0.00737*x1**3 - 0.162*x4**2 + 0.0239*x4**3 + 0.137*x1*x3*x4
                 ]
    return V_learn, f_out_sym


'''
x1 = Variable("x1")
x2 = Variable("x2")
x3 = Variable("x3")
x4 = Variable("x4")
x5 = Variable("x5")
x6 = Variable("x6")
vars_ = [x1, x2, x3, x4, x5, x6]

D_in = 6  # input dimension
layer_dims = (D_in, D_in)
model = LyapunovNet(D_in, layer_dims)
model.load_state_dict(torch.load('./model_case9.pt'))

V_learn, f = symbolic_sys(vars_, model)
print(V_learn)
'''
