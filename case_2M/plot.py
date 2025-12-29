import dreal
import numpy as np
from numpy import *
import random
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import axes3d
from matplotlib import cm
from LyapunovNetwork import PDQuadraticNet, LyapunovNet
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
    x1, x4 = y
    x2 = 0
    x3 = 0
    x5 = 0

    f = [x2,
         0.02 * cos(x1) * cos(x3) - 0.02 * cos(x1) - 0.9998 * sin(x1) - 0.4 * x2 + 0.4996 * cos(x1) * sin(x3) -
         0.4996 * cos(x3) * sin(x1) + 0.02 * sin(x1) * sin(x3),
         x4,
         0.4996 * cos(x3) * sin(x1) - 0.03 * cos(x3) - 0.4991 * sin(x3) - 0.02 * cos(x1) * cos(x3) -
         0.4996 * cos(x1) * sin(x3) - 0.4 * x4 - 0.02 * sin(x1) * sin(x3) + 0.05
         ]
    return [f[1], f[2]]


# %%
# learned dynamics
r = 3.0
X = np.linspace(-r, r, 100)
Y = np.linspace(-r, r, 100)
x1, x3 = np.meshgrid(X, Y)
x = x1
y = x3

x4 = 0. * np.ones_like(x)
x2 = 0. * np.ones_like(x)

# beta = 0.02

# result = [x1, x2, x3, x4]
# V, lie_derivative_of_V = compute_DV.DV(result)

D_in = 4  # input dimension
H1 = 32  # hidden dimension
D_out = 64  # output dimension
layer_dims = (D_in, D_in)
model = LyapunovNet(D_in, layer_dims)

model.load_state_dict(torch.load('./model_2M.pt', map_location='cuda'))
V = np.zeros_like(x1)
DV = np.zeros_like(x1)

for i in range(x1.shape[0]):
    for j in range(x1.shape[1]):
        result = torch.unsqueeze(torch.tensor([x1[i][j], x2[i][j], x3[i][j], x4[i][j]], dtype=torch.float32), 0)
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


# roa for simulation
# 先将matlab中的数据存为matl类型
matfn = './roa.mat'
data = sio.loadmat(matfn)  # 读取mat数据，转化为dict
LM = data['roa']  # 读取字典中的稀疏矩阵，LM在python变量中
ax.plot(LM[:, 0], LM[:, 1], linewidth=1)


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


