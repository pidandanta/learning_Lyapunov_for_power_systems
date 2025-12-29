import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import  ConnectionPatch
import os
plt.rcParams['font.family'] = ['Times New Roman']
plt.rcParams['font.size'] = 14


def loadtxtmethod(filename):
    data = np.loadtxt(filename, dtype=np.str, delimiter=',')
    return data


def zone_and_linked(ax, axins, zone_left, zone_right, x, y, linked='bottom',
                    x_ratio=0.05, y_ratio=0.05):
    """缩放内嵌图形，并且进行连线
    ax:         调用plt.subplots返回的画布。例如： fig,ax = plt.subplots(1,1)
    axins:      内嵌图的画布。 例如 axins = ax.inset_axes((0.4,0.1,0.4,0.3))
    zone_left:  要放大区域的横坐标左端点
    zone_right: 要放大区域的横坐标右端点
    x:          X轴标签
    y:          列表，所有y值
    linked:     进行连线的位置，{'bottom','top','left','right'}
    x_ratio:    X轴缩放比例
    y_ratio:    Y轴缩放比例
    """
    xlim_left = x[zone_left] - (x[zone_right] - x[zone_left]) * x_ratio
    xlim_right = x[zone_right] + (x[zone_right] - x[zone_left]) * x_ratio

    y_data = np.hstack([yi[zone_left:zone_right] for yi in y])
    ylim_bottom = np.min(y_data) - (np.max(y_data) - np.min(y_data)) * y_ratio
    ylim_top = np.max(y_data) + (np.max(y_data) - np.min(y_data)) * y_ratio

    axins.set_xlim(xlim_left, xlim_right)
    axins.set_ylim(ylim_bottom, ylim_top)

    '''
    ax.plot([xlim_left, xlim_right, xlim_right, xlim_left, xlim_left],
            [ylim_bottom, ylim_bottom, ylim_top, ylim_top, ylim_bottom], "black")
    
    if linked == 'bottom':
        xyA_1, xyB_1 = (xlim_left, ylim_top), (xlim_left, ylim_bottom)
        xyA_2, xyB_2 = (xlim_right, ylim_top), (xlim_right, ylim_bottom)
    elif linked == 'top':
        xyA_1, xyB_1 = (xlim_left, ylim_bottom), (xlim_left, ylim_top)
        xyA_2, xyB_2 = (xlim_right, ylim_bottom), (xlim_right, ylim_top)
    elif linked == 'left':
        xyA_1, xyB_1 = (xlim_right, ylim_top), (xlim_left, ylim_top)
        xyA_2, xyB_2 = (xlim_right, ylim_bottom), (xlim_left, ylim_bottom)
    elif linked == 'right':
        xyA_1, xyB_1 = (xlim_left, ylim_top), (xlim_right, ylim_top)
        xyA_2, xyB_2 = (xlim_left, ylim_bottom), (xlim_right, ylim_bottom)

    con = ConnectionPatch(xyA=xyA_1, xyB=xyB_1, coordsA="data",
                          coordsB="data", axesA=axins, axesB=ax)
    axins.add_artist(con)
    con = ConnectionPatch(xyA=xyA_2, xyB=xyB_2, coordsA="data",
                          coordsB="data", axesA=axins, axesB=ax)
    
    axins.add_artist(con)
    '''


data_file = 'case_2M/result.txt'  # 你的数据集.txt文件

with open(data_file, 'r') as in_file:
    txt = in_file.readlines()
    # txt = [txt[i].split() for i in range(len(txt))]

n = 0
num = 35002   #  np.array(txt).shape[0]
# array = np.zeros((np.array(txt).shape[0], 4))
array = np.zeros((num, 4))
for i, line in enumerate(txt):
    data = line.split()
    if i <= 100 or (100 < i <= 500 and i % 10 == 0) or (500 < i < num and i % 100 == 0):
        for j, element in enumerate(data):
            array[n, j] = float(element.rstrip(';'))
        array[n, 3] = n+1
        n += 1

array = np.delete(array, np.s_[n:], 0)
print(f"The iters {n}")

fig, ax = plt.subplots(1, 1, figsize=(4, 3))

# 画图
x = array[:, 3]
y1 = array[:, 1]
y2 = array[:, 2]/4.0
ax.plot(x, y1, '-', color='#ed7d31', alpha=1.0, linewidth=2, label='${L_1}$')  # '
ax.plot(x, y2, '-', color='#1481d6', alpha=1.0, linewidth=2, label='${L_2}$')
# plt.plot(array[:, 3], array[:, 1]+array[:, 2]/18.0, 'r-', alpha=0.5, linewidth=2, label='${L}$')
# plt.plot(x_axis_data, y_axis_data3, 'go--', alpha=0.5, linewidth=1, label='acc')

ax.legend(frameon=False)  # 显示上面的label

plt.xlabel('Iteration')
plt.ylabel('Lyapunov risk')  # accuracy

# plt.grid(linestyle='--')
# plt.ylim(-1,1)#仅设置y轴坐标范围
plt.show()


# 绘制缩放图
axins = ax.inset_axes((0.4, 0.3, 0.4, 0.4))

# 在缩放图中也绘制主图所有内容，然后根据限制横纵坐标来达成局部显示的目的
axins.plot(x, y1, color='#ed7d31', alpha=1.0)
axins.plot(x, y2, color='#1481d6', alpha=1.0)

# 局部显示并且进行连线
zone_and_linked(ax, axins, 200, n-1, x, [y1, y2], 'bottom')


plt.show()
plt.savefig('loss.svg', dpi=600, bbox_inches='tight')

