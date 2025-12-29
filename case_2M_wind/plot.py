import dreal
import numpy as np
from numpy import *
import random
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import axes3d
from matplotlib import cm
from LyapunovNetwork import PDQuadraticNet, LyapunovNet, LyapunovNet_v1
from mpl_toolkits.mplot3d import Axes3D
import scipy.io as sio


def Plot3D(X, Y, V, r):
    # Plot Lyapunov functions
    fig = plt.figure()
    ax = fig.gca(projection='3d')
    # ax = fig.add_axes(Axes3D(fig))  # 改正后的代码
    # ax = fig.add_subplot(projection='3d')
    ax.plot_surface(X, Y, V, rstride=5, cstride=5, alpha=0.5, cmap=cm.coolwarm)
    ax.contour(X, Y, V, 10, zdir='z', offset=0, cmap=cm.coolwarm)

    # Plot Valid region computed by dReal
    theta = np.linspace(0, 2 * np.pi, 50)
    xc = r * cos(theta)
    yc = r * sin(theta)
    ax.plot(xc[:], yc[:], 'r', linestyle='--', linewidth=2, label='Valid region')
    plt.legend(loc='upper right')
    return ax


def Plotflow(Xd, Yd, t):
    # Plot phase plane
    DX, DY = f([Xd, Yd], t)
    plt.streamplot(Xd, Yd, DX, DY, color='gray', linewidth=0.5,
                   density=0.5, arrowstyle='-|>', arrowsize=1.5)


def levelset(x1, x2, V, r):
    N_level = 1000
    cs = plt.contour(x1, x2, V, N_level)
    for i in range(len(cs.levels)-2):
        elements = cs.allsegs[i+1][0]
        elements_sq = np.sum(elements ** 2, axis=1)
        if r ** 2 - np.max(elements_sq) < 1e-6:
            c = cs.levels[i]
            break
    return c


def f(y, t):
    if isinstance(y[0], np.ndarray):
        cos = np.cos
        sin = np.sin
        atan = np.arctan
    elif isinstance(y[0], torch.Tensor):
        cos = torch.cos
        sin = torch.sin
        atan = torch.arctan
    x_eq = [0.9351, -0.2759, 0.9, 0.3440, 0., 1.0502, 0.7437, 0.7294, 0.7247]
    x1, x3 = y
    x2 = 0
    x4 = 0
    x5 = 0
    x6 = 0
    x7 = 0
    x8 = 0
    x9 = 0
    x1 = x1 + x_eq[0]
    x2 = x2 + x_eq[1]
    x3 = x3 + x_eq[2]
    x4 = x4 + x_eq[3]
    x5 = x5 + x_eq[4]
    x6 = x6 + x_eq[5]
    x7 = x7 + x_eq[6]
    x8 = x8 + x_eq[7]
    x9 = x9 + x_eq[8]

    f = [1.2 * x3 - 0.0596 * (7.13 * x1 ** 2 + 7.13 * x2 ** 2) ** (1 / 2) * (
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
    return [f[0], f[2]]


# %%
# learned dynamics
r = 0.6
X = np.linspace(-r, r, 100)
Y = np.linspace(-r, r, 100)
x1, x3 = np.meshgrid(X, Y)
x = x1
y = x3

x2 = 0. * np.ones_like(x)
x5 = 0. * np.ones_like(x)
x4 = 0. * np.ones_like(x)
x6 = 0. * np.ones_like(x)
x7 = 0. * np.ones_like(x)
x8 = 0. * np.ones_like(x)
x9 = 0. * np.ones_like(x)
# beta = 0.020. * np.ones_like(x)

# result = [x1, x2, x3, x4]
# V, lie_derivative_of_V = compute_DV.DV(result)

D_in = 9  # input dimension
H1 = 32  # hidden dimension
D_out = 64  # output dimension
layer_dims = (2*D_in, 4*D_in)
model = LyapunovNet_v1(D_in, layer_dims)

model.load_state_dict(torch.load('./model_2M.pt', map_location='cuda'))
V = np.zeros_like(x1)
DV = np.zeros_like(x1)

for i in range(x1.shape[0]):
    for j in range(x1.shape[1]):
        result = torch.unsqueeze(torch.tensor([x1[i][j], x2[i][j], x3[i][j], x4[i][j], x5[i][j], x6[i][j],
                                              x7[i][j], x8[i][j], x9[i][j]], dtype=torch.float32), 0)
        V[i][j] = model(result)
        DV[i][j] = model.get_grad_v_continue(result)

c = levelset(x, y, V, r)
print(f"the level of Lyapunov is {c}")

ax = Plot3D(x, y, V, r)
ax.set_xlabel('x1')
ax.set_ylabel('x3')
ax.set_zlabel('V')
plt.title('${\\nabla_{f}V(x_%i,x_%i)}$' %(1,2))
plt.savefig('TSGVIBS_V.png', dpi=600, bbox_inches='tight')
plt.show()

# %%
plt.figure()
ax = plt.gca()
# Vaild Region
C = plt.Circle((0, 0), r, color='r', linewidth=1.5, fill=False, label='ROA')
ax.add_artist(C)

# plot direction field
xd = np.linspace(-r, r, 100)
yd = np.linspace(-r, r, 100)
Xd, Yd = np.meshgrid(xd, yd)
t = np.linspace(0, 1, 100)

Plotflow(Xd, Yd, t)

ax.contour(x, y, V-c, 0, linewidths=2, colors='k')

ax.contour(x, y, V, 8, linewidths=0.4, colors='k')
c1 = ax.contourf(x, y, V, 8, alpha=0.4, cmap=cm.coolwarm)
plt.colorbar(c1)

plt.title('Region of Attraction')
plt.title('TSGVIBS')

plt.legend([plt.Rectangle((0, 0), 1, 2, color='k', fill=False, linewidth=2), C],
           ['NN', 'Valid Region'], loc='upper right')
plt.xlabel('x1')
plt.ylabel('x3')
plt.savefig('TSGVIBS_roa.png', dpi=600, bbox_inches='tight')
plt.show()


# %%

ax = Plot3D(x, y, DV, r)
ax.set_xlabel('x1')
ax.set_ylabel('x3')
ax.set_zlabel('DV')
plt.title('Derivative of Lyapunov Function')
plt.savefig('TSGVIBS_LV.png', dpi=600, bbox_inches='tight')
plt.show()


