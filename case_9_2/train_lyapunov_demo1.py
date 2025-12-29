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
from LyapunovNetwork_demo import LyapunovNet_v1
import utils


# %%
'''
For learning 
'''
device = utils.get_default_device()
print(f"The code is running in {device}.")
dtype = torch.float64

falsifier_params = {
    'zeta_SMT': 100,  # how many points are added to the dataset after a CE box
    # is found
    'use_disc_falsifier': True,  # use both SMT and Discrete Falsifier
    'grid_points': 50,  # sampling size grid
    'zeta_D': 50,  # how many points are added at each DF callback
}

samples_num = int(1E3)  # sample size
D_in = 6  # input dimension
H1 = 12  # hidden dimension
D_out = 12  # output dimension
# torch.manual_seed(10)


x_up = torch.tensor([2.0, 2., 2.0, 2.0, 2., 2.0])*0.5
x_lo = - x_up

'''
x_samples = utils.uniform_sample_in_box(x_lo, x_up, samples_num)
x_samples_projector = utils.uniform_sample_in_projector(x_lo, x_up, samples_num)
x_samples = torch.cat((x_samples_projector, x_samples), 0)
x_samples.requires_grad = True
'''

x_samples = torch.Tensor(samples_num, D_in).uniform_(-1.0, 1.0)
x_samples.requires_grad = True

'''
# generate monomials
y1, y2, y3, y4, y5, y6 = sp.symbols('y1 y2 y3 y4 y5 y6', real=True)
monomials = sorted(itermonomials([y1, y2, y3, y4, y5, y6], 2), key=monomial_key('grlex', [y6, y5, y4, y3, y2, y1]))
basis = sp.lambdify((y1, y2, y3, y4, y5, y6), monomials, "numpy")
'''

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
config.precision = 0.001
epsilon = -0.001
# Checking candidate V within a ball around the origin (ball_lb ≤ sqrt(∑xᵢ²) ≤ ball_ub)
ball_lb = 0.01
ball_ub = 1.0

# %%

out_iters = 0
valid = False

while not valid:

    layer_dims = (D_in, D_in)
    model = LyapunovNet_v1(D_in, layer_dims)
    # model.load_state_dict(torch.load('./model_case9_1.pt', map_location=device))
    utils.to_device(model, device)

    L = []
    iter = 0
    t = 0

    max_iters = 2000
    learning_rate = 0.01
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    num_x_epoch = int(500)
    x_epoch = torch.split(x_samples, num_x_epoch, dim=0)
    num_epoch = len(x_epoch)

    while iter < max_iters and not valid:

        for epoch in range(num_epoch):
            x = x_epoch[epoch]
            x = x.to(device)

            V_candidate = model.forward(x)
            # f = test_system(x)

            # similar the shape function in sos.
            # it affects the size of the domain of attraction in a certain way.
            Circle_Tuning_x = Tune(x).to(device)
            # Circle_Tuning = Tune_px(x, monomials, basis).to(device)
            loss_attraction = (Circle_Tuning_x - 1.0 * V_candidate).pow(2).mean()

            # Compute lie derivative of V : L_V = ∑∂V/∂xᵢ*fᵢ
            L_V = model.get_grad_v_continue(x)

            # the negative definite condition with tuning term
            loss_DV_negative = F.relu(L_V).mean()

            # The maximum number of paradigms that violate the negative definite condition
            # seems to have some effect on convergence
            loss_inf = 0.  # torch.norm(F.relu(L_V + 0.5), p=np.inf)

            Lyapunov_risk = 100. * loss_DV_negative + 1. * loss_attraction + 0.1 * loss_inf
            # SGD step
            optimizer.zero_grad()
            Lyapunov_risk.backward()
            optimizer.step()

            if epoch % 100 == 0:
                print(f"the {epoch} epoch in {iter}, Lyapunov Risk={Lyapunov_risk.item()}" +
                      f": {loss_DV_negative}, {loss_attraction}, {loss_inf}")

                # Saving computed cost function values
                L.append(Lyapunov_risk.item())
            if Lyapunov_risk - sum(L) / len(L) <= 0:
                # Saving model (for postprocessing)
                torch.save(model.state_dict(), './model_case9_1.pt')
        '''
        if iter % 10 == 0:
            # x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
            # x_samples = torch.cat((x_samples_projector, x_samples), 0)
            x_samples = torch.Tensor(samples_num, D_in).uniform_(-1.0, 1.0)

            for p in optimizer.param_groups:
                p['lr'] *= 1.0
        '''

        if iter >= 500 and iter % 10 == 0:
            # Computing the system symbolic dynamics
            V_learn, f_out_sym = symbolic_sys_v1(vars_, model)

            # Augmented falsifier
            print('\n=========== SMT Falsifier ==========')
            try:
                start_ = timeit.default_timer()

                CE_SMT = CheckLyapunov_v1(vars_, f_out_sym, V_learn,
                                          ball_lb, ball_ub, config, epsilon)

            except TimeoutError:
                print("SMT Falsifier Timed Out")
                stop_ = timeit.default_timer()
                fals_to_check = stop_ - start_
                break

            if CE_SMT:
                # if a counterexample is found
                print("SMT found a CE: ")
                print(CE_SMT)

                # Adding midpoint of the CE_SMT to the history
                x = AddCounterexamples(x_samples, CE_SMT, falsifier_params['zeta_SMT'])

            else:
                # no CE_SMT is returned hence V_learn is a valid Lyapunov
                # function
                valid = True
                print("NO CE_SMT found.")
                print("\n Lyapunov Function satisfying conditions!")
                print(V_learn, " is a Lyapunov function.")
                break

        iter += 1

