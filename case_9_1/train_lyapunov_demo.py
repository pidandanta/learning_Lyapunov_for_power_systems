from dreal import *
from Functions import *
import torch
import torch.nn.functional as F
import numpy as np
from sympy.polys.orderings import monomial_key
from sympy.polys.monomials import itermonomials
import sympy as sp
import timeit
from Dynamic import test_system
from LyapunovNetwork import LyapunovNet
import utils


# %%
'''
For learning 
'''
device = utils.get_default_device()
print(f"The code is running in {device}.")
dtype = torch.float64

samples_num = int(1E5)  # sample size
D_in = 6  # input dimension
H1 = 32  # hidden dimension
D_out = 64  # output dimension
# torch.manual_seed(10)


x_up = torch.tensor([2., 2., 2., 2., 2., 2.]) * 0.75
x_lo = - x_up

x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
x_samples.requires_grad = True

# generate monomials
y1, y2, y3, y4, y5, y6 = sp.symbols('y1 y2 y3 y4 y5 y6', real=True)
monomials = sorted(itermonomials([y1, y2, y3, y4, y5, y6], 2), key=monomial_key('grlex', [y6, y5, y4, y3, y2, y1]))
basis = sp.lambdify((y1, y2, y3, y4, y5, y6), monomials, "numpy")

'''
For verifying 
'''
x1 = Variable("x1")
x2 = Variable("x2")
x3 = Variable("x3")
x4 = Variable("x4")
x5 = Variable("x5")
x6 = Variable("x6")
vars_ = [x1, x2, x3, x4, x5, x6]

config = Config()
config.use_polytope_in_forall = True
config.use_local_optimization = True
config.precision = 1e-2
epsilon = 0.02
# Checking candidate V within a ball around the origin (ball_lb ≤ sqrt(∑xᵢ²) ≤ ball_ub)
ball_lb = 0.2
ball_ub = 1.0

# %%

out_iters = 0
valid = False

while not valid:
    start = timeit.default_timer()

    layer_dims = [D_in, H1, D_out]
    model = LyapunovNet(layer_dims)
    # model.load_state_dict(torch.load('./model_case9.pt', map_location=device))
    utils.to_device(model, device)

    L = []
    iter = 0
    t = 0

    max_iters = 2000
    learning_rate = 0.01
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    num_x_epoch = int(200)
    x_epoch = torch.split(x_samples, num_x_epoch, dim=0)
    num_epoch = len(x_epoch)

    while iter < max_iters and not valid:

        for epoch in range(num_epoch):
            x = x_epoch[epoch]
            x = x.to(device)

            V_candidate = model(x)
            # Circle_Tuning = Tune_px(x, monomials, basis).to(device)
            Circle_Tuning = Tune(x).to(device)
            # Compute lie derivative of V : L_V = ∑∂V/∂xᵢ*fᵢ
            L_V = model.get_grad_v_continue(x)

            # With tuning term
            # loss_DV_negative = F.relu(L_V + 0.1).mean()
            loss_DV_negative = F.relu(L_V).mean()
            loss_inf = 0.  # torch.norm(F.relu(L_V + 0.5 * V_candidate), p=np.inf)
            loss_attraction = (Circle_Tuning - 1. * V_candidate).pow(2).mean()

            Lyapunov_risk = 10. * loss_DV_negative + 0.1 * loss_attraction + 0.5 * loss_inf

            if epoch % 10 == 0:
                print(f"the {epoch} epoch in {iter}, Lyapunov Risk={Lyapunov_risk.item()}" +
                      f": {loss_DV_negative}, {loss_attraction}, {loss_inf}")

            L.append(Lyapunov_risk.item())
            if Lyapunov_risk - min(L) <= 0:
                torch.save(model.state_dict(), './model_case9.pt')

            optimizer.zero_grad()
            Lyapunov_risk.backward()
            optimizer.step()

        if iter % 20 == 0:
            x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
            for p in optimizer.param_groups:
                p['lr'] *= 0.98

        # save the weights and biases
        iter += 1






