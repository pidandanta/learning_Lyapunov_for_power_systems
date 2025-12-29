from torch import nn
import torch
import torch.nn.functional as F
import numpy as np
import utils


t = torch.randn(5, 3)
t.requires_grad = True
print(t)

arr = utils.tensor_shuffle(t)
# idx = torch.randperm(t.shape[0])
# arr = t[idx, :].view(t.size())
print(arr)
