import scipy.io as sio

# 先将matlab中的数据存为matl类型
matfn = './roa.mat'
data = sio.loadmat(matfn)  # 读取mat数据，转化为dict
LM = data['roa']  # 读取字典中的稀疏矩阵，LM在python变量中
print('hello')

