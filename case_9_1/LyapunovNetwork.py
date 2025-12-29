import torch
import torch.nn as nn
import numpy as np
from Dynamic import test_system
import utils


class FullConnectedLayer(nn.Module):
    """Lipschitz continuous for every layer."""

    def __init__(self, input_dim: int, output_dim: int, eps=1e-6):
        super(FullConnectedLayer, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.eps = eps
        # For convenience in gpu calculations
        self.register_buffer('matrix_I', torch.eye(self.input_dim))
        # For identification of parameters nicely
        self.layer_partitions = False

        self.hidden_dim = np.ceil((self.input_dim + 1) / 2).astype(int)
        self.register_parameter('W1_params', nn.Parameter(torch.rand(self.hidden_dim, self.input_dim)))
        nn.init.xavier_uniform_(self.W1_params)

        dim_diff = self.output_dim - self.input_dim
        if dim_diff > 0:
            self.layer_partitions = True
            self.register_parameter('W2_params', nn.Parameter(torch.rand(dim_diff, self.input_dim)))
            nn.init.xavier_uniform_(self.W2_params)

    def kernel(self):
        kernel = torch.matmul(self.W1_params.t(), self.W1_params) \
                 + self.eps * self.matrix_I
        if self.layer_partitions:
            kernel = torch.cat((kernel, self.W2_params), dim=0)

        return kernel

    def forward(self, x):
        kernel = self.kernel()
        return torch.mm(x, kernel.t())


class LyapunovNet(torch.nn.Module):
    """A positive-definite neural network."""

    def __init__(self, layer_dims, name='lyapunov_network'):
        super(LyapunovNet, self).__init__()
        self.num_layers = len(layer_dims)
        self.activation = torch.nn.Tanh()
        self.eps = 1e-6
        self.layers = nn.ModuleList([None]*(self.num_layers - 1))

        if np.all(np.diff(layer_dims) >= 0):
            self.layers_dims = layer_dims
        else:
            raise ValueError('Each layer must maintain or increase the dimension of its input!')

        for i in range(self.num_layers - 1):
            self.layers[i] = FullConnectedLayer(self.layers_dims[i], self.layers_dims[i+1], self.eps)

    def forward(self, x):
        activation = self.activation
        for i in range(self.num_layers - 1):
            x = activation(self.layers[i](x))

        # dim=0 for horizontal zip, dim=1 for vertical zip, and keep the dimensionality before zip
        out = torch.sum(torch.square(x), dim=1, keepdim=True)
        # out = activation(out)
        return out

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.008
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = self.forward(next_x) - self.forward(x)

        return grad_v

    def get_grad_v_continue(self, x):
        eye = torch.eye(x.shape[1]).type_as(x)
        jacobian = eye.repeat(x.shape[0], 1, 1)
        y_f = x

        for layer in range(self.num_layers - 1):
            y_f = self.layers[layer](y_f)
            y_f = self.activation(y_f)
            jacobian = torch.matmul(self.layers[layer].kernel(), jacobian)
            jacobian = torch.matmul(torch.diag_embed(1 - y_f ** 2), jacobian)

        # add last layer in f
        jacobian = 2. * torch.bmm(y_f.unsqueeze(1), jacobian)
        '''
        y_f = torch.sum(torch.square(y_f), dim=1, keepdim=True)
        y_f = self.activation(y_f)
        jacobian = torch.bmm((1 - y_f ** 2).unsqueeze(-1), jacobian)
        '''
        grad_v = torch.bmm(jacobian, test_system(x).unsqueeze(-1).to(x.device)).squeeze(1)

        return grad_v.to(x.device)

    def get_grad_v_continue_1(self, x):
        grad_v = torch.zeros(x.shape[0], 1)
        for i in range(len(x)):
            z = x[i, :]
            grad_layer = torch.eye(x.shape[1]).to(x.device)
            # grad_layer = torch.tensor(1.)
            for layer in range(self.num_layers - 1):
                z = torch.matmul(z, self.layers[layer].kernel().t())
                z = self.activation(z)
                grad_layer = torch.matmul(torch.diag(self.dtanh(z)), self.layers[layer].kernel()) @ grad_layer
            grad_v[i, :] = 2.0 * z @ grad_layer @ test_system(torch.unsqueeze(x[i, :], 0)).t().to(x.device)

        return grad_v.to(x.device)

    @staticmethod
    def dtanh(x):
        return 1.0 - x ** 2


'''
r = 2.
samples_num = int(5)  # sample size
D_in = 6  # input dimension
H1 = 10  # hidden dimension
D_out = 10  # output dimension
layer_dims = [D_in, H1, D_out]
hidden_activation = nn.Tanh()
model = LyapunovNet(layer_dims)

x = torch.Tensor(samples_num, D_in).uniform_(-r, r)
y = model(x)

grad_con = model.get_grad_v_continue(x)
# grad_con_1 = model.get_grad_v_continue_1(x)
print(grad_con)
# print(grad_con_1)
'''

