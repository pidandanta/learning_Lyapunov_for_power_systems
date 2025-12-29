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
        self.input_dim = layer_dims[0]
        self.activation = torch.nn.Tanh()
        self.eps = 1e-6
        self.Q = nn.Parameter(torch.eye(self.input_dim) + 0.1 * torch.ones((self.input_dim, self.input_dim)))
        nn.init.xavier_uniform_(self.Q)

        self.layers = nn.ModuleList([None] * (self.num_layers - 1))

        if np.all(np.diff(layer_dims) >= 0):
            self.layers_dims = layer_dims
        else:
            raise ValueError('Each layer must maintain or increase the dimension of its input!')

        for i in range(self.num_layers - 1):
            self.layers[i] = FullConnectedLayer(self.layers_dims[i], self.layers_dims[i + 1], self.eps)

    def quadratic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(torch.matmul(x, self.quadratic_matrix).unsqueeze(1), x.unsqueeze(2)).squeeze(2)

    @property
    def quadratic_matrix(self) -> torch.Tensor:
        return torch.matmul(self.Q.t(), self.Q)

    def forward(self, x):
        activation = self.activation
        # out = torch.bmm(torch.matmul(x, self.Q).unsqueeze(1), x.unsqueeze(2)).squeeze(2)
        out = self.quadratic(x)
        for i in range(self.num_layers - 1):
            x = activation(self.layers[i](x))
        # dim=0 for horizontal zip, dim=1 for vertical zip, and keep the dimensionality before zip
        out += torch.sum(torch.square(x), dim=1, keepdim=True)
        return out

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.008
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = self.forward(next_x) - self.forward(x)

        return grad_v

    def get_grad_v_continue(self, x):
        grad_v = torch.zeros(x.shape[0], 1)
        Q = torch.diag(torch.tensor([1., 1., 1., 1., 1., 1.])).to(x.device)
        for i in range(len(x)):
            z = x[i, :]
            grad_layer = torch.eye(x.shape[1]).to(x.device)
            # grad_layer = torch.tensor(1.)
            for layer in range(self.num_layers - 1):
                z = torch.matmul(z, self.layers[layer].kernel().t())
                z = self.activation(z)
                grad_layer = torch.matmul(torch.diag(self.dtanh(z)), self.layers[layer].kernel()) @ grad_layer
            '''
            grad_v[i, :] = 2.0 * z @ torch.matmul(grad_layer,
                                                  test_system(torch.unsqueeze(x[i, :], 0)).t().to(x.device))
            '''
            grad_v[i, :] = 2. * (torch.matmul(z, grad_layer) + torch.matmul(x[i, :], self.quadratic_matrix)) @ \
                           test_system(torch.unsqueeze(x[i, :], 0)).t().to(x.device)

        return grad_v.to(x.device)

    @staticmethod
    def dtanh(x):
        return 1.0 - x ** 2


'''
class LyapunovNet(torch.nn.Module):
    """A positive-definite neural network."""

    def __init__(self, layer_dims, name='lyapunov_network'):
        super(LyapunovNet, self).__init__()
        self.num_layers = len(layer_dims)
        self.activation = torch.nn.Tanh()
        self.eps = 1e-6
        self.register_buffer('Q', torch.tensor([[26.5932,   -0.5000,    6.8742,  -15.0286,   -1.3404,   -0.8093],
                                                [-0.5000,   29.7599,   -5.3925,    1.3404,  -11.8064,    1.3615],
                                                [6.8742,   -5.3925,   4.6520,   -1.3075,   -1.1527,    2.4140],
                                                [-15.0286,    1.3404,   -1.3075,   22.9219,   -0.5000,    7.9954],
                                                [-1.3404,  -11.8064,   -1.1527,   -0.5000,   42.3599,  -10.3279],
                                                [-0.8093,    1.3615,    2.4140,    7.9954,  -10.3279,    8.2187]])/9.52)
        self.layers = nn.ModuleList([None]*(self.num_layers - 1))

        if np.all(np.diff(layer_dims) >= 0):
            self.layers_dims = layer_dims
        else:
            raise ValueError('Each layer must maintain or increase the dimension of its input!')

        for i in range(self.num_layers - 1):
            self.layers[i] = FullConnectedLayer(self.layers_dims[i], self.layers_dims[i+1], self.eps)

    def forward(self, x):
        activation = self.activation
        out = torch.bmm(torch.matmul(x, self.Q).unsqueeze(1), x.unsqueeze(2)).squeeze(2)
        for i in range(self.num_layers - 1):
            x = activation(self.layers[i](x))
        # dim=0 for horizontal zip, dim=1 for vertical zip, and keep the dimensionality before zip
        out += torch.sum(torch.square(x), dim=1, keepdim=True)
        return out

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.008
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = self.forward(next_x) - self.forward(x)

        return grad_v

    def get_grad_v_continue(self, x):
        grad_v = torch.zeros(x.shape[0], 1)
        Q = torch.diag(torch.tensor([1., 1., 1., 1., 1., 1.])).to(x.device)
        for i in range(len(x)):
            z = x[i, :]
            grad_layer = torch.eye(x.shape[1]).to(x.device)
            # grad_layer = torch.tensor(1.)
            for layer in range(self.num_layers - 1):
                z = torch.matmul(z, self.layers[layer].kernel().t())
                z = self.activation(z)
                grad_layer = torch.matmul(torch.diag(self.dtanh(z)), self.layers[layer].kernel()) @ grad_layer
            
                grad_v[i, :] = 2.0 * z @ torch.matmul(grad_layer,
                                                      test_system(torch.unsqueeze(x[i, :], 0)).t().to(x.device))
                                                      
            grad_v[i, :] = 2.0 * (z @ grad_layer + x[i, :] @ self.Q) @ test_system(torch.unsqueeze(x[i, :], 0)).t().to(x.device)

        return grad_v.to(x.device)
    
    @staticmethod
    def dtanh(x):
        return 1.0 - x ** 2
    '''
