import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from LyapunovNetwork import PDQuadraticNet, LyapunovNet
import torch
from Dynamic import rec_system
import seaborn as sns
# sns.set_style("dark")
plt.rcParams['font.family'] = ['Times New Roman']
plt.rcParams['font.size'] = 12


def PlotVFV():
    rlen = 6  # number of plots
    figsize = (3, 4)  # matrix of subplots
    fig = plt.figure(figsize=(figsize[1]*4, figsize[0]*4), dpi=600)
    plots = []
    for f_ind in range(1, 2*rlen+1):
        plots.append(fig.add_subplot(figsize[0], figsize[1], f_ind, projection='3d'))
    fig.subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=0.15, hspace=0.0)

    D_in = 6  # input dimension
    layer_dims = (D_in, D_in)
    model = LyapunovNet(D_in, layer_dims)
    model.load_state_dict(torch.load('./model_2M.pt', map_location='cuda'))
    x_ax = [1, 1, 1, 2, 2, 3]
    y_ax = [2, 3, 4, 3, 4, 4]

    for num in range(0, rlen):
        i = x_ax[num]
        j = y_ax[num]

        if i in [1, 3]:
            r1 = 2.0
        else:
            r1 = 8.0
        if j in [1, 3]:
            r2 = 2.0
        else:
            r2 = 8.0

        X = np.linspace(-r1, r1, 100)
        Y = np.linspace(-r2, r2, 100)
        x1, x2 = np.meshgrid(X, Y)

        V = np.zeros_like(x1)
        DV = np.zeros_like(x1)

        for ii in range(x1.shape[0]):
            for jj in range(x1.shape[1]):
                x = np.zeros((1, D_in))
                x[0, i-1] = x1[ii][jj]
                x[0, j-1] = x2[ii][jj]
                result = rec_system(torch.tensor(x, dtype=torch.float32))
                V[ii][jj] = model(result)/20.0
                DV[ii][jj] = model.get_grad_v_continue(result)/300.0

        # Visualization of Neural Lyapunov functions
        ax = plots[num]
        ax.plot_surface(x1, x2, V, rstride=5, cstride=5, alpha=0.5, cmap=cm.coolwarm)  # 行列跨度，透明度，颜色映射
        ax.contour(x1, x2, V, 10, zdir='z', offset=0, cmap=cm.coolwarm)  # 等高线图，z轴等高线，偏移为0

        theta = np.linspace(0, 2 * np.pi, 50)
        xc = r1 * np.cos(theta)
        yc = r2 * np.sin(theta)
        '''
        ax.plot([-1., -1.], [-1, 1], 'b', linestyle='--', linewidth=2)
        ax.plot([-1., 1], [1, 1], 'b', linestyle='--', linewidth=2)
        ax.plot([1, 1], [1, -1], 'b', linestyle='--', linewidth=2)
        ax.plot([-1., 1], [-1, -1], 'b', linestyle='--', linewidth=2, label='Initial region')
        '''
        ax.plot(xc[:], yc[:], 'r', linestyle='--', linewidth=2, label='Valid region')
        ax.legend(fontsize=10, loc='upper right')
        ax.set_xlabel('${x_%i}$' %i, labelpad=4)
        ax.set_ylabel('${x_%i}$' %j, labelpad=4)
        ax.set_zlabel('${V(x_%i,x_%i)}$' %(i, j), labelpad=0.5)
        if r1 == 8.0:
            ax.set_xticks(np.arange(-r1, r1, 4.0))
        else:
            ax.set_xticks(np.arange(-r1, r1, 1.0))
        if r2 == 8.0:
            ax.set_yticks(np.arange(-r2, r2, 4.0))
        else:
            ax.set_yticks(np.arange(-r2, r2, 1.0))

        # Visualization of Lie derivatives of Neural Lyapunov functions
        ax = plots[num+6]
        ax.plot_surface(x1, x2, DV, rstride=5, cstride=5, alpha=0.5, cmap=cm.coolwarm)  # 行列跨度，透明度，颜色映射
        ax.contour(x1, x2, DV, 10, zdir='z', offset=0, cmap=cm.coolwarm)  # 等高线图，z轴等高线，偏移为0

        theta = np.linspace(0, 2 * np.pi, 50)
        xc = r1 * np.cos(theta)
        yc = r2 * np.sin(theta)
        '''
        ax.plot([-1., -1.], [-1, 1], 'b', linestyle='--', linewidth=2)
        ax.plot([-1., 1], [1, 1], 'b', linestyle='--', linewidth=2)
        ax.plot([1, 1], [1, -1], 'b', linestyle='--', linewidth=2)
        ax.plot([-1., 1], [-1, -1], 'b', linestyle='--', linewidth=2, label='Initial region')
        '''
        ax.plot(xc[:], yc[:], 'r', linestyle='--', linewidth=2, label='Valid region')
        ax.legend(fontsize=10, loc='upper right')
        ax.set_xlabel('${x_%i}$' %i, labelpad=4)
        ax.set_ylabel('${x_%i}$' %j, labelpad=4)
        ax.set_zlabel('${\\nabla_{f}V(x_%i,x_%i)}$' %(i, j), labelpad=0.5)
        if r1 == 8.0:
            ax.set_xticks(np.arange(-r1, r1, 4.0))
        else:
            ax.set_xticks(np.arange(-r1, r1, 1.0))
        if r2 == 8.0:
            ax.set_yticks(np.arange(-r2, r2, 4.0))
        else:
            ax.set_yticks(np.arange(-r2, r2, 1.0))

    plt.savefig('VFV(X).pdf', bbox_inches='tight', pad_inches=0.2)
    plt.savefig('VFV.png', dpi=300, bbox_inches='tight')
    # plt.show()


if __name__ == '__main__':
    PlotVFV()



