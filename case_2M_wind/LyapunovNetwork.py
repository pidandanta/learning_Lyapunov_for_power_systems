import torch
import torch.nn as nn

from typing import Tuple
from mlp import *
from Dynamic import test_system


class PDQuadraticNet(nn.Module):
    """
    Positive definite network: y = x^T * Q * x + 0.5 * f_NN(x)^T * f_NN(x) + g_NN(x).
    Note that output dim is 1, and the output activation of g_NN(x) is ReLU().
    Q and NNs are trainable.
    """

    def __init__(
            self,
            in_dim: int,
            hidden_layers: tuple,
            hidden_activation: nn.Module = nn.Tanh(),
            init: bool = True, gain: float = 1.
    ):
        super(PDQuadraticNet, self).__init__()
        self.f = MLP(
            in_dim, in_dim, hidden_layers, hidden_activation, None, init, gain, limit_lip=True, limit_bias=False
        )
        self.Q = nn.Parameter(torch.eye(in_dim) + 0.1 * torch.ones((in_dim, in_dim)))

        self.g = MLP(
            in_dim, 1, hidden_layers, hidden_activation, nn.ReLU(), init, gain, limit_lip=True, limit_bias=True
        )

    def quadratic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(torch.matmul(x, self.quadratic_matrix).unsqueeze(1), x.unsqueeze(2)).squeeze(2)

    @property
    def quadratic_matrix(self) -> torch.Tensor:
        return torch.matmul(self.Q.t(), self.Q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quadratic(x) + 0.5 * (self.f(x)**2).sum(dim=1, keepdim=True)

    def forward_jacobian(self, x: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(x.shape[1]).type_as(x)
        jacobian_f = eye.repeat(x.shape[0], 1, 1)
        jacobian_g = eye.repeat(x.shape[0], 1, 1)
        y_f = x
        y_g = x

        # compute layer by layer in f
        for layer in self.f.net:
            y_f = layer(y_f)

            if isinstance(layer, nn.Linear):
                jacobian_f = torch.matmul(layer.weight, jacobian_f)
            elif isinstance(layer, nn.Tanh):
                jacobian_f = torch.matmul(torch.diag_embed(1 - y_f ** 2), jacobian_f)
            elif isinstance(layer, nn.ReLU):
                jacobian_f = torch.matmul(torch.diag_embed(torch.sign(y_f)), jacobian_f)

        # add last layer in f
        jacobian_f = torch.bmm(y_f.unsqueeze(1), jacobian_f)
        y_f = 0.5 * (y_f * y_f).sum(dim=1, keepdim=True)

        # compute layer by layer in g
        for layer in self.g.net:
            y_g = layer(y_g)

            if isinstance(layer, nn.Linear):
                jacobian_g = torch.matmul(layer.weight, jacobian_g)
            elif isinstance(layer, nn.Tanh):
                jacobian_g = torch.matmul(torch.diag_embed(1 - y_g ** 2), jacobian_g)
            elif isinstance(layer, nn.ReLU):
                jacobian_g = torch.matmul(torch.diag_embed(torch.sign(y_g)), jacobian_g)

        # add the quadratic part
        jacobian = torch.bmm(jacobian_f + jacobian_g + 2 * torch.matmul(x, self.quadratic_matrix).unsqueeze(1),
                             test_system(x).unsqueeze(-1).to(x.device)).squeeze(1)

        return jacobian.to(x.device)

    def disable_grad(self):
        for i in self.parameters():
            i.requires_grad = False


class LyapunovNet_v1(nn.Module):
    """
    Positive definite network: y = x^T * Q * x + 0.5 * f_NN(x)^T * f_NN(x) + g_NN(x).
    Note that output dim is 1, and the output activation of g_NN(x) is ReLU().
    Q and NNs are trainable.
    """

    def __init__(
            self,
            in_dim: int,
            hidden_layers: tuple,
            hidden_activation: nn.Module = nn.Tanh(),
            init: bool = True, gain: float = 1.
    ):
        super(LyapunovNet_v1, self).__init__()
        self.f = MLP(
            in_dim, in_dim, hidden_layers, hidden_activation, None, init, gain, limit_lip=True, limit_bias=False
        )
        self.Q = nn.Parameter(torch.eye(in_dim) + 0.1 * torch.ones((in_dim, in_dim)))

    def quadratic(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(torch.matmul(x, self.quadratic_matrix).unsqueeze(1), x.unsqueeze(2)).squeeze(2)

    @property
    def quadratic_matrix(self) -> torch.Tensor:
        return torch.matmul(self.Q.t(), self.Q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quadratic(x) + 0.5 * (self.f(x)**2).sum(dim=1, keepdim=True)

    def get_grad_v_continue(self, x: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(x.shape[1]).type_as(x)
        jacobian_f = eye.repeat(x.shape[0], 1, 1)
        y_f = x

        # compute layer by layer in f
        for layer in self.f.net:
            y_f = layer(y_f)

            if isinstance(layer, nn.Linear):
                jacobian_f = torch.matmul(layer.weight, jacobian_f)
            elif isinstance(layer, nn.Tanh):
                jacobian_f = torch.matmul(torch.diag_embed(1 - y_f ** 2), jacobian_f)
            elif isinstance(layer, nn.ReLU):
                jacobian_f = torch.matmul(torch.diag_embed(torch.sign(y_f)), jacobian_f)

        # add last layer in f
        jacobian_f = torch.bmm(y_f.unsqueeze(1), jacobian_f)
        y_f = 0.5 * (y_f * y_f).sum(dim=1, keepdim=True)

        # add the quadratic part
        jacobian = torch.bmm(jacobian_f + 2 * torch.matmul(x, self.quadratic_matrix).unsqueeze(1),
                             test_system(x).unsqueeze(-1).to(x.device)).squeeze(1)

        return jacobian.to(x.device)

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.0001
        k1 = test_system(x)
        k2 = test_system(x.cpu() + k1 * dt / 2.)
        k3 = test_system(x.cpu() + dt * k2 / 2.)
        k4 = test_system(x.cpu() + dt * k3)
        next_x = (x.cpu() + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6.).to(x.device)
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        '''
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        '''
        return grad_v


class LyapunovNet(nn.Module):
    """
    Positive definite network: y = x^T * (f_NN(x)^T * f_NN(x)) * x
    Note that output dim is 1.
    """
    def __init__(
            self,
            in_dim: int,
            hidden_layers: tuple,
            hidden_activation: nn.Module = nn.Tanh(),
            init: bool = True, gain: float = 1.):
        super(LyapunovNet, self).__init__()
        self.f = MLP(in_dim, in_dim, hidden_layers, hidden_activation, None, init, gain,
                     limit_lip=True, limit_bias=True)
        self.register_buffer('linear_matrix', 0.05 * torch.eye(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = torch.diag_embed(self.f(x)**2)
        out = torch.diag_embed(self.f(x)**2) + self.linear_matrix
        out = torch.bmm(x.unsqueeze(1), out)
        out = torch.bmm(out, x.unsqueeze(-1))
        return out.squeeze(-1)

    def get_grad_v_continue(self, x):
        eye = torch.eye(x.shape[1]).type_as(x)
        jacobian_f = eye.repeat(x.shape[0], 1, 1)
        y_f = x

        # compute layer by layer in f
        for layer in self.f.net:
            y_f = layer(y_f)

            if isinstance(layer, nn.Linear):
                jacobian_f = torch.matmul(layer.weight, jacobian_f)
            elif isinstance(layer, nn.Tanh):
                jacobian_f = torch.matmul(torch.diag_embed(1 - y_f ** 2), jacobian_f)
            elif isinstance(layer, nn.ReLU):
                jacobian_f = torch.matmul(torch.diag_embed(torch.sign(y_f)), jacobian_f)

        # add last layer in f
        jacobian_f = 2. * torch.bmm(torch.diag_embed(y_f), jacobian_f)

        grad_v = 2. * torch.bmm(x.unsqueeze(1), torch.diag_embed(y_f ** 2) + self.linear_matrix) + \
                      torch.bmm(torch.diag_embed(x**2), jacobian_f).sum(dim=1).unsqueeze(1)
        # torch.bmm(x.unsqueeze(1), jacobian_f)

        return torch.bmm(grad_v, test_system(x).unsqueeze(-1).to(x.device)).squeeze(1)

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.0001
        k1 = test_system(x)
        k2 = test_system(x.cpu() + k1 * dt / 2.)
        k3 = test_system(x.cpu() + dt * k2 / 2.)
        k4 = test_system(x.cpu() + dt * k3)
        next_x = (x.cpu() + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6.).to(x.device)
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        '''
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        '''
        return grad_v


'''
class LyapunovNet_v1(nn.Module):
    """
    Positive definite network: y = x^T * (f_NN(x)^T * f_NN(x)) * x
    Note that output dim is 1.
    """
    def __init__(
            self,
            in_dim: int,
            hidden_layers: tuple,
            hidden_activation: nn.Module = nn.Softplus(),
            init: bool = True, gain: float = 1.):
        super(LyapunovNet_v1, self).__init__()
        self.f = MLP_v1(in_dim, in_dim, hidden_layers, hidden_activation, hidden_activation, init, gain,
                        limit_lip=True, limit_bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.diag_embed(self.f(x))
        out = torch.bmm(x.unsqueeze(1), out)
        out = torch.bmm(out, x.unsqueeze(-1))
        return out.squeeze(-1)

    def get_grad_v_continue(self, x):
        eye = torch.eye(x.shape[1]).type_as(x)
        jacobian_f = eye.repeat(x.shape[0], 1, 1)
        y_f = x

        # compute layer by layer in f
        for layer in self.f.net:
            y_f_forward = y_f
            y_f = layer(y_f)

            if isinstance(layer, nn.Linear):
                jacobian_f = torch.matmul(layer.weight, jacobian_f)
            elif isinstance(layer, nn.Tanh):
                jacobian_f = torch.matmul(torch.diag_embed(1 - y_f ** 2), jacobian_f)
            elif isinstance(layer, nn.ReLU):
                jacobian_f = torch.matmul(torch.diag_embed(torch.sign(y_f)), jacobian_f)
            elif isinstance(layer, nn.Softplus):
                jacobian_f = torch.matmul(torch.diag_embed(torch.exp(y_f_forward)/(1 + torch.exp(y_f_forward))), jacobian_f)

        # add last layer in f
        jacobian_f = 2. * torch.bmm(torch.diag_embed(y_f), jacobian_f)

        grad_v = 2. * torch.bmm(x.unsqueeze(1), torch.diag_embed(y_f ** 2)) + \
                      torch.bmm(torch.diag_embed(x**2), jacobian_f).sum(dim=1).unsqueeze(1)
        # torch.bmm(x.unsqueeze(1), jacobian_f)

        return torch.bmm(grad_v, test_system(x).unsqueeze(-1).to(x.device)).squeeze(1)

    def get_grad_v_discrete(self, x):
        # Gradients of Lyapunov networks
        dt = 0.0001
        k1 = test_system(x)
        k2 = test_system(x.cpu() + k1 * dt / 2.)
        k3 = test_system(x.cpu() + dt * k2 / 2.)
        k4 = test_system(x.cpu() + dt * k3)
        next_x = (x.cpu() + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6.).to(x.device)
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        print(grad_v)
        f = test_system(x).to(x.device)
        next_x = x + f * dt
        grad_v = (self.forward(next_x) - self.forward(x)) / dt
        print(grad_v)

        return grad_v
'''


'''
r = 1.
samples_num = int(5)  # sample size
D_in = 6  # input dimension
H1 = 10  # hidden dimension
D_out = 6  # output dimension
layer_dims = (D_in, D_in)
model = LyapunovNet_v1(D_in, layer_dims)

x = torch.Tensor(samples_num, 6).uniform_(-r, r)
y = model(x)
print(y)

grad_con = model.forward_jacobian(x)
print(grad_con)
grad_con_1 = model.get_grad_v_discrete(x)
print(grad_con_1)
'''
