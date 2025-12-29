from dreal import *
from Functions import *
import torch
import torch.nn.functional as F
import numpy as np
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

samples_num = int(5E3)  # sample size
D_in = 6  # input dimension
H1 = 12  # hidden dimension
D_out = 15  # output dimension
# torch.manual_seed(10)


x_up = torch.tensor([2.0, 1.5, 2.0, 2.0, 1.5, 2.0])
x_lo = - x_up

x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
x_samples.requires_grad = True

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
    model.load_state_dict(torch.load('./model_case9.pt', map_location=device))
    utils.to_device(model, device)

    L = []
    iter = 0
    t = 0

    max_iters = 2000
    learning_rate = 0.01
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    num_x_epoch = int(1000)
    x_epoch = torch.split(x_samples, num_x_epoch, dim=0)
    num_epoch = len(x_epoch)

    while iter < max_iters and not valid:

        for epoch in range(num_epoch):
            x = x_epoch[epoch]
            x = x.to(device)

            V_candidate = model(x)
            f = test_system(x)
            Circle_Tuning = Tune(x).to(device)

            # Compute lie derivative of V : L_V = ∑∂V/∂xᵢ*fᵢ
            L_V = model.get_grad_v_continue(x)

            # With tuning term
            loss_DV_negative = F.relu(L_V + 0.1).mean()
            loss_inf = torch.norm(F.relu(L_V + 0.1), p=np.inf)
            loss_attraction = (10.0 * Circle_Tuning - V_candidate).pow(2).mean()

            Lyapunov_risk = 1.0 * loss_DV_negative + 1.0E-2 * loss_attraction + 1.0 * loss_inf

            if epoch % 10 == 0:
                print(f"the {epoch} epoch in {iter}, Lyapunov Risk={Lyapunov_risk.item()}" +
                      f": {loss_DV_negative}, {loss_attraction}, {loss_inf}")

            L.append(Lyapunov_risk.item())
            optimizer.zero_grad()
            Lyapunov_risk.backward()
            optimizer.step()
        if iter % 10 == 0:
            x_samples = utils.uniform_sample_in_region(x_lo, x_up, samples_num)
            for p in optimizer.param_groups:
                p['lr'] *= 0.9
        # save the weights and biases
        w1 = model.layers[0].kernel().data.cpu().numpy()
        w2 = model.layers[1].kernel().data.cpu().numpy()
        # w3 = model.layers[2].kernel().data.cpu().numpy()
        torch.save(model.state_dict(), './model_case9.pt')

        if iter % 10 == 0:
            z1 = np.dot(vars_, w1.T)
            a1 = []
            for j in range(0, len(z1)):
                a1.append(tanh(z1[j]))
            z2 = np.dot(a1, w2.T)
            a1 = []
            for j in range(0, len(z2)):
                a1.append(tanh(z2[j]))
            '''
            z3 = np.dot(a1, w3.T)
            a1 = []
            for j in range(0, len(z2)):
                a1.append(tanh(z2[j]))
            '''
            V_learn = np.array(a1)
            V_learn = sum(np.square(V_learn))
            print(f"  {V_learn}")
        # Falsification with SMT solver
        if iter >= 200 and iter % 10 == 0:

            f = [x2,
                 0.1967 - 0.0312 * cos(x1 - x4) - 0.395 * sin(x1 - x4) - 0.157 * cos(x1) - 0.0085 * cos(
                     x4) - 0.472 * sin(x1) - 0.0722 * sin(x4)
                 - 0.0307 * x3 * cos(x1 - x4) - 0.0296 * x6 * cos(x1 - x4) - 0.388 * x3 * sin(
                     x1 - x4) - 0.373 * x6 * sin(x1 - x4) - 0.155 * x3 * cos(x1)
                 - 0.00805 * x6 * cos(x4) - 0.464 * x3 * sin(x1) - 0.0684 * x6 * sin(
                     x4) - 0.092 * x3 ** 2 - 0.0291 * x3 * x6 * cos(x1 - x4) - 0.367 * x3 * x6 * sin(x1 - x4)
                 - 0.187 * x3,
                 0.224 * cos(x1 - x4) - 0.625 * x3 - 0.0178 * sin(x1 - x4) + 0.252 * cos(x1 + 0.36) + 0.212 * x6 * cos(
                     x1 - x4)
                 - 0.0168 * x6 * sin(x1 - x4) - 0.4598,
                 x5,
                 0.177 * sin(x1 - x4) - 0.0565 * cos(x1 - x4) - 0.139 * x6 - 0.00117 * cos(x1) - 0.135 * cos(
                     x4) - 0.0565 * sin(x1) - 0.309 * sin(x4) - 0.0555 * x3 * cos(x1 - x4) - 0.0534 * x6 * cos(
                     x1 - x4) + 0.174 * x3 * sin(x1 - x4) + 0.168 * x6 * sin(x1 - x4) - 0.00115 * x3 * cos(
                     x1) - 0.128 * x6 * cos(x4) - 0.0556 * x3 * sin(x1) - 0.292 * x6 * sin(
                     x4) - 0.0656 * x6 ** 2 - 0.0525 * x3 * x6 * cos(x1 - x4) +
                 0.165 * x3 * x6 * sin(x1 - x4) + 0.1927,
                 0.139 * cos(x1 - x4) - 0.519 * x6 + 0.0442 * sin(x1 - x4) + 0.21 * cos(x4 + 0.492) + 0.137 * x3 * cos(
                     x1 - x4) + 0.0435 * x3 * sin(x1 - x4) - 0.3241
                 ]
            # Candidate V
            z1 = np.dot(vars_, w1.T)

            a1 = []
            for j in range(0, len(z1)):
                a1.append(tanh(z1[j]))
            z2 = np.dot(a1, w2.T)
            a1 = []
            for j in range(0, len(z2)):
                a1.append(tanh(z2[j]))
            V_learn = np.array(a1)
            V_learn = sum(np.square(V_learn))
            print('===========Verifying==========')
            print(V_learn)
            start_ = timeit.default_timer()
            result = CheckLyapunov(vars_, f, V_learn, ball_lb, ball_ub, config, epsilon)  # SMT solver
            stop_ = timeit.default_timer()

            if result:
                print("Not a Lyapunov function. Found counterexample: ")
                print(result)
                x_samples = AddCounterexamples(x_samples, result, 10)
            else:
                valid = True
                print("Satisfy conditions!!")
                print(V_learn)
            t += (stop_ - start_)
            print('==============================')

        iter += 1






