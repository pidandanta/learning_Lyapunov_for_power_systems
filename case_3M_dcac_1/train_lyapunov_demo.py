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
from LyapunovNetwork import PDQuadraticNet, LyapunovNet
import utils


# %%
'''
For learning 
'''
device = utils.get_default_device()
print(f"The code is running in {device}.")
dtype = torch.float32

falsifier_params = {
    'zeta_SMT': 100,  # how many points are added to the dataset after a CE box
    # is found
    'use_disc_falsifier': True,  # use both SMT and Discrete Falsifier
    'grid_points': 50,  # sampling size grid
    'zeta_D': 50,  # how many points are added at each DF callback
}

samples_num = int(1E5)  # sample size
D_in = 10  # input dimension
H1 = 10  # hidden dimension
D_out = 10  # output dimension
# torch.manual_seed(10)


# x_up = torch.tensor([0.6, 0.06, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.5]) * 1.0
x_up = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) * 0.5
x_lo = - x_up


x_samples = utils.uniform_sample_in_box(x_lo, x_up, samples_num)
x_samples_plantx13 = utils.uniform_sample_in_projector(x_lo, x_up, samples_num)
x_samples = torch.cat((x_samples, x_samples_plantx13), dim=0)
# x_samples_projector = utils.uniform_sample_in_projector(x_lo, x_up, samples_num)
# x_samples = torch.cat((x_samples_projector, x_samples), 0)
x_samples.requires_grad = True

'''
x_samples = torch.Tensor(samples_num, D_in).uniform_(x_lo, x_up)
x_samples.requires_grad = True
'''


# generate monomials
y1, y2, y3, y4, y5, y6, y7, y8, y9, y10 = sp.symbols('y1 y2 y3 y4 y5 y6 y7 y8 y9 y10', real=True)
y = [y1, y2, y3, y4, y5, y6, y7, y8, y9, y10]
# monomials = sorted(itermonomials([y1, y2, y3, y4, y5, y6, y7, y8, y9, y10], 2),
#                    key=monomial_key('grlex', [y10, y9, y8, y7, y6, y5, y4, y3, y2, y1]))
monomials = sorted(itermonomials(y, 2), key=monomial_key('grevlex', [y10, y9, y8, y7, y6, y5, y4, y3, y2, y1]))
# monomials = [x*y for x, y in zip(y, y)]
basis = sp.lambdify((y1, y2, y3, y4, y5, y6, y7, y8, y9, y10), monomials, "numpy")


'''
For verifying 
'''
x1 = Variable("x1")
x2 = Variable("x2")
x3 = Variable("x3")
x4 = Variable("x4")
x5 = Variable("x5")
x6 = Variable("x6")
x7 = Variable("x7")
x8 = Variable("x8")
x9 = Variable("x9")
x10 = Variable("x10")


vars_ = [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10]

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

    layer_dims = (D_in, D_in)
    model = LyapunovNet(D_in, layer_dims)
    model.load_state_dict(torch.load('./model_case9.pt', map_location=device))
    model.linear_matrix = 0.0 * torch.eye(D_in)
    utils.to_device(model, device)

    L = []
    iter = 0
    t = 0

    max_iters = 2000
    learning_rate = 0.005
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    x_samples = x_samples.to(device)
    x_samples = utils.tensor_shuffle(x_samples)
    x_samples_plantx13 = x_samples_plantx13.to(device)

    while iter < max_iters and not valid:

        num_x_epoch = int(200)
        x_epoch = torch.split(x_samples, num_x_epoch, dim=0)
        num_epoch = len(x_epoch)
        x_Counterexamples = torch.zeros(1, D_in).to(device)
        x_Counterexamples.requires_grad = True

        for epoch in range(num_epoch):
            x = x_epoch[epoch]

            V_candidate = model.forward(x)
            # f = test_system(x)

            # similar the shape function in sos.
            # it affects the size of the domain of attraction in a certain way.
            # Circle_Tuning_x = Tune_px(x, monomials, basis).to(device)
            Circle_Tuning_x = Tune(x).to(device)
            # loss_attraction = (V_candidate - 1.0 * Circle_Tuning_x).pow(2).mean()
            loss_attraction_up = F.relu((-V_candidate + 0.5 * Circle_Tuning_x)).pow(2).mean()
            loss_attraction_low = F.relu((V_candidate - 10. * Circle_Tuning_x)).pow(2).mean()
            loss_attraction = loss_attraction_up + loss_attraction_low

            # Compute lie derivative of V : L_V = ∑∂V/∂xᵢ*fᵢ
            L_V = model.get_grad_v_continue(x)

            # the negative definite condition with tuning term
            loss_DV_negative = F.relu(L_V).mean()

            # The maximum number of paradigms that violate the negative definite condition
            # seems to have some effect on convergence
            loss_inf = 0.  # torch.norm(F.relu(L_V + 0.5), p=np.inf)

            Lyapunov_risk = 100. * loss_DV_negative + 10.0 * loss_attraction + 0.1 * loss_inf
            # SGD step
            optimizer.zero_grad()
            Lyapunov_risk.backward()
            optimizer.step()

            # del the satisfied points
            x_samples_falsifier = utils.del_tensor_ele_n(x, L_V)
            x_Counterexamples = torch.cat((x_Counterexamples, x_samples_falsifier), 0)

            if epoch % 100 == 0:
                print(f"the {epoch} epoch in {iter}, Lyapunov Risk={Lyapunov_risk.item()}" +
                      f": {loss_DV_negative}, {loss_attraction}, {loss_inf}")

                # Saving computed cost function values
                L.append(Lyapunov_risk.item())
            if Lyapunov_risk - sum(L) / len(L) <= 0:
                # Saving model (for postprocessing)
                torch.save(model.state_dict(), './model_case9.pt')

        for p in optimizer.param_groups:
            if p['lr'] >= 0.0005:
                p['lr'] *= 0.92

        if iter >= 0 and iter % 2 == 0:
            # x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
            # x_samples = torch.cat((x_samples_projector, x_samples), 0)
            # L_V = model.get_grad_v_continue(x_samples)

            # x_samples_falsifier = utils.del_tensor_ele_n(x_samples, L_V)
            x_samples = utils.uniform_sample_in_box(x_lo, x_up, samples_num).to(device)
            x_samples = torch.cat((x_samples, x_Counterexamples), 0)
            x_samples = torch.cat((x_samples, x_samples_plantx13), dim=0)
            x_samples = utils.tensor_shuffle(x_samples)
            print(f"the number of dissatisfied points: {len(x_Counterexamples)}")

        if iter >= 100 and iter % 10 == 0:
            # Computing the system symbolic dynamics
            V_learn, f_out_sym = symbolic_sys(vars_, model)

            # Augmented falsifier
            print('\n=========== SMT Falsifier ==========')
            try:
                start_ = timeit.default_timer()

                CE_SMT = CheckLyapunov(vars_, f_out_sym, V_learn,
                                       ball_lb, ball_ub, config, epsilon)

            except TimeoutError:
                print("SMT Falsifier Timed Out")
                to_fals = True
                stop_ = timeit.default_timer()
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
                print("NO CE_SMT found.")
                print("\n Lyapunov Function satisfying conditions!")
                print(V_learn, " is a Lyapunov function.")

        iter += 1

