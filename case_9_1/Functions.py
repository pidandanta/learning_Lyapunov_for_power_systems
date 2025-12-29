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
        v = 0.
        for j in range(x.shape[1]):
            v += x[r][j] ** 2
        y.append(torch.sqrt(v))
    y = torch.tensor(y)
    return y


def Tune_px(x, monomials, basis):
    # Circle function values
    x_dim = x.shape[1]
    p = x.cpu().t().detach().numpy()
    Q = np.array([1.5454, 1.2513, 1.4816, 0.8997, -1.0605, 1.3669, 0.0335, 0.8024, 0.4054, 1.1261, 0.1634,
                  0.5760, 0.7774, 0.3287, 1.8820, 0.2696, 0.7560, -0.0455, 0.9146, 0.6571, 0.8444])

    Q = Q.reshape((Q.shape[0], 1))
    ret = np.ones((len(monomials)-1-x_dim, x.shape[0]))
    ret = np.array(basis(p[0], p[1], p[2], p[3], p[4], p[5])[1+x_dim:])
    ret = np.dot(ret.T, Q)
    y = torch.tensor(ret)
    return y
