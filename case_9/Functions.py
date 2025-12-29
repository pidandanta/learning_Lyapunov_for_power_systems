# -*- coding: utf-8 -*-
from dreal import *
import torch
import numpy as np
import random


def CheckLyapunov(x, f, V, ball_lb, ball_ub, config, epsilon):
    # Given a dynamical system dx/dt = f(x,u) and candidate Lyapunov function V
    # Check the Lyapunov conditions within a domain around the origin (ball_lb ≤ sqrt(∑xᵢ²) ≤ ball_ub).
    # If it return unsat, then there is no state violating the conditions.

    ball = Expression(0)
    lie_derivative_of_V = Expression(0)

    for i in range(len(x)):
        ball += x[i] * x[i]
        lie_derivative_of_V += f[i] * V.Differentiate(x[i])
    ball_in_bound = logical_and(ball_lb <= ball, ball <= ball_ub,
                                ball_lb <= x[0], x[0] <= ball_ub,
                                ball_lb <= x[1], x[1] <= ball_ub,
                                ball_lb <= x[2], x[2] <= ball_ub,
                                ball_lb <= x[3], x[3] <= ball_ub,
                                )

    # Constraint: x ∈ Ball → (V(c, x) > 0 ∧ Lie derivative of V <= 0)
    condition = logical_and(logical_imply(ball_in_bound, V >= 0),
                            logical_imply(ball_in_bound, lie_derivative_of_V <= epsilon))
    return CheckSatisfiability(logical_not(condition), config)


def AddCounterexamples(x, CE, N):
    # Adding CE back to sample set
    c = []
    nearby = []
    for i in range(CE.size()):
        c.append(CE[i].mid())
        lb = CE[i].lb()
        ub = CE[i].ub()
        nearby_ = np.random.uniform(lb, ub, N)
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
        v = 0
        for j in range(x.shape[1]):
            v += x[r][j] ** 2
        y.append(v)
    y = torch.tensor(y)
    return y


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
