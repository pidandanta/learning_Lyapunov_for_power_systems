import dreal
import numpy as np
from numpy import *
import random
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import axes3d
from matplotlib import cm

import compute_DV


# import compute_DV


def Plot3D(X, Y, V, r):
    # Plot Lyapunov functions
    fig = plt.figure()
    ax = fig.gca(projection='3d')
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
    x1, x3 = y
    x2 = 0
    x4 = 0
    f = [x2,
         9.0999 * (x1 ** 3) - 9.3839 * (x1 ** 2) * x3 + 13.661 * (x1 ** 2) +
         9.3839 * x1 * (x3 ** 2) - 3.0254 * x1 * x3 - 54.599 * x1 - 3.1281 *
         (x3 ** 3) + 1.5127 * (x3 ** 2) + 18.768 * x3 - 2 * x2,
         x4,
         -2.0882 * (x1 ** 3) + 6.2643 * (x1 ** 2) * x3 + 0.95442 * (x1 ** 2) -
         6.2643 * x1 * (x3 ** 2) - 1.9088 * x1 * x3 + 12.529 * x1 +
         12.342 * (x3 ** 3) + 19.167 * (x3 ** 2) - 74.054 * x3 - 1.3333 * x2
         ]
    return [f[1], f[3]]


# %%
# learned dynamics
r = 2.0
X = np.linspace(-2.0, 2.0, 100)
Y = np.linspace(-2.0, 2.0, 100)
x1, x3 = np.meshgrid(X, Y)
x2 = np.zeros_like(x1)
x4 = np.zeros_like(x1)
# beta = 0.02

result = [x1, x2, x3, x4]
V, lie_derivative_of_V = compute_DV.DV(result)

c = levelset(x1, x3, V, r)
print(f"the level of Lyapunov is {c}")

ax = Plot3D(x1, x3, V, 2.0)
ax.set_xlabel('x1')
ax.set_ylabel('x3')
ax.set_zlabel('V')
plt.title('Lyapunov Function')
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
t = np.linspace(0, 2, 100)

Plotflow(Xd, Yd, t)

ax.contour(x1, x3, V-c, 0, linewidths=2, colors='k')

ax.contour(x1, x3, V, 8, linewidths=0.4, colors='k')
c1 = ax.contourf(x1, x3, V, 8, alpha=0.4, cmap=cm.coolwarm)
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

ax = Plot3D(x1, x3, lie_derivative_of_V, r)
ax.set_xlabel('x1')
ax.set_ylabel('x3')
ax.set_zlabel('DV')
plt.title('Derivative of Lyapunov Function')
plt.savefig('TSGVIBS_LV.png', dpi=600, bbox_inches='tight')
plt.show()


