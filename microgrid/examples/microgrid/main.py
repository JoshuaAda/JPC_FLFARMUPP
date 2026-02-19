#
#   This file is part of do-mpc
#
#   do-mpc: An environment for the easy, modular and efficient implementation of
#        robust nonlinear model predictive control
#
#   Copyright (c) 2014-2019 Sergio Lucia, Alexandru Tatulea-Codrean
#                        TU Dortmund. All rights reserved
#
#   do-mpc is free software: you can redistribute it and/or modify
#   it under the terms of the GNU Lesser General Public License as
#   published by the Free Software Foundation, either version 3
#   of the License, or (at your option) any later version.
#
#   do-mpc is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU Lesser General Public License for more details.
#
#   You should have received a copy of the GNU General Public License
#   along with do-mpc.  If not, see <http://www.gnu.org/licenses/>.

# imports
from casadi.tools import *
import sys
import os
rel_do_mpc_path = os.path.join("..", "..")
sys.path.append(rel_do_mpc_path)
import do_mpc
from do_mpc.tools import Timer
import matplotlib.pyplot as plt
import matplotlib
from do_mpc.approximateMPC import AMPCSampler
from do_mpc.approximateMPC import ApproxMPC, Trainer
import time
# local imports
from template_model import template_model
from template_mpc import template_mpc
from template_simulator import template_simulator
import torch
import json
import pickle as pkl
from pathlib import Path
import pandas as pd
import copy
import numpy as np
from openfhe import *


# user settings
train_fed=True
generate_all=True
train_new= True
show_animation = False
store_results = True
matplotlib.use("TkAgg")

# setting up the model
model = template_model()

# setting up a mpc controller, given the model
mpc = template_mpc(model, silence_solver=False)

# setting up a simulator, given the model
simulator = template_simulator(model)

# setting up an estimator, given the model
estimator = do_mpc.estimator.StateFeedback(model)

# Set the initial state of mpc and simulator:
SOC_bat=0.6
m_h2=0.4
x0 = np.array([SOC_bat,m_h2]).reshape(-1, 1)
u0 = np.array([0,200,200]).reshape(-1, 1)
z0= np.array([-15,10,10]).reshape(-1,1)
# pushing initial condition to mpc and the simulator
mpc.u0=u0
mpc.x0 = x0
simulator.x0 = x0
simulator.z0=z0

# setting up initial guesses
mpc.set_initial_guess()
simulator.set_initial_guess() 

# approximate mpc initialization
N_part=15
ld=np.array(np.array([[[k*5000,m*5000-10000] for k in range(3)] for m in range(5)]).reshape((15,2)).tolist())
ud=np.array(np.array([[[(k+1)*5000,(m+1)*5000-10000] for k in range(3)] for m in range(5)]).reshape((15,2)).tolist())

# initializing sampler for the approximate mpc
if train_new:
    for m in range(N_part):
        approx_mpc = ApproxMPC(mpc)

        # configuring approximate mpc settings
        approx_mpc.settings.n_hidden_layers = 4
        approx_mpc.settings.n_neurons = 100
        approx_mpc.settings.lbx = torch.tensor([0.2, 0.2, ld[m][0], ld[m][1]]).reshape((-1, 1))
        approx_mpc.settings.ubx = torch.tensor([0.8, 0.8, ud[m][0], ud[m][1]]).reshape((-1, 1))
        # approximate mpc setup
        approx_mpc.setup()
        sampler = AMPCSampler(mpc)

        dataset_name = f'dataset_new_2_{m}'
        # configuring sampler settings
        n_samples = 20
        sampler.settings.closed_loop_flag = True
        sampler.settings.trajectory_length = 20
        sampler.settings.n_samples = n_samples
        sampler.settings.dataset_name = dataset_name
        sampler.settings.lbp=np.array([0.35,0.8e-3,0.9,900,0.9e-1])
        sampler.settings.ubp=np.array([0.45,1.2e-3,1.0,1000,1e-1])
        sampler.settings.ld = np.array([[ld[m][0]],[ld[m][1]]])
        sampler.settings.ud = np.array([[ud[m][0]],[ud[m][1]]])
        # sampler setup
        sampler.setup()

        # generating the samples
        np.random.seed(42)  # for reproducibility

        sampler.default_sampling()

        # initializing trainer for the approximate mpc
        trainer = Trainer(approx_mpc)

        # configuring trainer settings
        trainer.settings.dataset_name = dataset_name
        trainer.settings.n_epochs = 2000
        trainer.settings.learning_rate=1e-2
        trainer.settings.show_fig =False
        trainer.settings.save_fig = True
        trainer.settings.save_history = True
        trainer.settings.batch_size=100

        trainer.settings.scheduler_flag = True
        trainer.scheduler_settings.cooldown = 0
        trainer.scheduler_settings.patience = 50

        trainer.settings.lbx=np.array([0.2, 0.2, ld[m][0],ld[m][1]])
        trainer.settings.ubx=np.array([0.8, 0.8, ud[m][0], ud[m][0]])
        # trainer setup
        trainer.setup()


        # training the approximate mpc with the sampled data
        torch.manual_seed(42)  # for reproducibility
        trainer.default_training()
if generate_all:
    data=[]
    data=[]
    for m in range(N_part):
        data_dir=f"sampling"
        dataset_name=f"dataset_new_2_{m}"
        data_dir = Path(data_dir)
        data_dir = data_dir.joinpath(dataset_name)
        data_dir = data_dir.joinpath("data_" + dataset_name + "_opt.pkl")

        print(f"Path from trainer to sampled files\n {data_dir}")
        with open(data_dir, "rb") as f:
            dataset = pkl.load(f)
        data.append(dataset)
    data=pd.concat(data,ignore_index=True)
    dataset_name=f"dataset_new_2_{N_part}"
    data_dir = f"sampling"
    data_dir = Path(data_dir)
    data_dir = data_dir.joinpath(dataset_name)
    data_dir.mkdir(parents=True, exist_ok=True)
    data_dir = data_dir.joinpath("data_" + dataset_name + "_opt.pkl")
    data.to_pickle(data_dir)
    m=N_part
    approx_mpc = ApproxMPC(mpc)

    # configuring approximate mpc settings
    approx_mpc.settings.n_hidden_layers = 4
    approx_mpc.settings.n_neurons = 100
    approx_mpc.settings.lbx = torch.tensor([0.2, 0.2, ld[m][0], ld[m][1]]).reshape((-1, 1))
    approx_mpc.settings.ubx = torch.tensor([0.8, 0.8, ud[m][0], ud[m][1]]).reshape((-1, 1))
    # approximate mpc setup
    approx_mpc.setup()
    trainer = Trainer(approx_mpc)

    # configuring trainer settings
    trainer.settings.dataset_name = dataset_name
    trainer.settings.n_epochs = 5000
    trainer.settings.learning_rate = 1e-3
    trainer.settings.show_fig = False
    trainer.settings.save_fig = True
    trainer.settings.save_history = True
    trainer.settings.batch_size = 100

    # configuring scheduler settings
    trainer.settings.scheduler_flag = True
    trainer.scheduler_settings.cooldown = 0
    trainer.scheduler_settings.patience = 50

    trainer.settings.lbx = np.array([0.2, 0.2, ld[m][0], ld[m][1]])
    trainer.settings.ubx = np.array([0.8, 0.8, ud[m][0], ud[m][0]])
    # trainer setup
    trainer.setup()

    # training the approximate mpc with the sampled data
    torch.manual_seed(42)  # for reproducibility
    trainer.default_training()
if train_fed:

    mult_depth = 1
    scale_mod_size = 50
    batch_size = 65536
    parameters = CCParamsCKKSRNS()
    parameters.SetMultiplicativeDepth(mult_depth)
    parameters.SetScalingModSize(scale_mod_size)
    parameters.SetBatchSize(batch_size)
    parameters.SetRingDim(131072)
    parameters.SetSecurityLevel(HEStd_NotSet)

    cc = GenCryptoContext(parameters)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    approx_mpc_real = ApproxMPC(mpc)

    # configuring approximate mpc settings
    approx_mpc_real.settings.n_hidden_layers = 4
    approx_mpc_real.settings.n_neurons = 100
    approx_mpc_real.settings.device = "cpu"
    approx_mpc_real.settings.lbx = torch.tensor([0.2, 0.2, ld[-1][0], ld[-1][1]]).reshape((-1, 1))
    approx_mpc_real.settings.ubx = torch.tensor([0.8, 0.8, ud[-1][0], ud[-1][1]]).reshape((-1, 1))
    # approximate mpc setup
    approx_mpc_real.setup()
    init = copy.deepcopy(approx_mpc_real.net)
    train_real = Trainer(approx_mpc=approx_mpc_real)
    train_real.settings.dataset_name = f"dataset_new_2_{N_part}"
    train_real.settings.n_epochs = 2000
    train_real.settings.batch_size = 100
    train_real.setup()
    _, val_loader, _ = train_real.load_data()

    approx_mpc_list=[]

    for m in range(N_part):
        approx_mpc = ApproxMPC(mpc)

        # configuring approximate mpc settings
        approx_mpc.settings.n_hidden_layers = 4
        approx_mpc.settings.n_neurons = 100
        approx_mpc.settings.device = "cpu"
        approx_mpc.settings.lbx = torch.tensor([0.2, 0.2, ld[-1][0], ld[-1][1]]).reshape((-1, 1))
        approx_mpc.settings.ubx = torch.tensor([0.8, 0.8, ud[-1][0], ud[-1][1]]).reshape((-1, 1))
        # approximate mpc setup

        approx_mpc.setup()
        approx_mpc.net.load_state_dict(init.state_dict())
        approx_mpc_list.append(approx_mpc)
    train_list = [Trainer(approx_mpc=approx_mpc_list[k]) for k in range(len(approx_mpc_list))]

    histories = list()
    N_epochs=400
    lrs=[1e-2,1e-3,1e-4,1e-5]

    verbose=True
    device="cpu"
    train_loader_list=[]
    optim_list=[]
    val_loader_list=[]
    val_loss=0
    for k in range(N_part):
        train_list[k].settings.dataset_name=f"dataset_new_2_{k}"
        train_list[k].settings.learning_rate=lrs[0]
        train_list[k].settings.n_epochs=400
        train_list[k].settings.batch_size=100

        train_list[k].setup()
        train_loader, test_loader, optimizer = train_list[k].load_data()
        train_loader_list.append(train_loader)
        optim_list.append(optimizer)

    for k in range(N_part):
        histories.append({"epochs": [], "train_loss": [], "val_loss": []})
    history_real = {"epochs": [], "train_loss": [], "val_loss": []}
    for lr in lrs:
        train_list = [Trainer(approx_mpc=approx_mpc_list[k]) for k in range(len(approx_mpc_list))]
        train_loader_list = []
        optim_list = []
        val_loader_list = []
        for k in range(N_part):
            train_list[k].settings.dataset_name = f"dataset_new_2_{k}"
            train_list[k].settings.learning_rate = lr
            train_list[k].settings.n_epochs = 100
            train_list[k].settings.batch_size = 100

            train_list[k].setup()
            train_loader, test_loader, optimizer = train_list[k].load_data()
            train_loader_list.append(train_loader)
            optim_list.append(optimizer)
        for epoch in range(N_epochs):
            gradients = list()
            for k in range(N_part):
                history = histories[k]
                # Training
                backup = copy.deepcopy(approx_mpc_list[k].net)
                train_loss = train_list[k].train_epoch(optim_list[k], train_loader_list[k])

                gradient = train_list[k].compute_grad_update(old_model=backup, new_model=approx_mpc_list[k].net,
                                                             device=device)
                gradients.append(gradient)

                approx_mpc_list[k].net.load_state_dict(backup.state_dict())
                history["epochs"].append(epoch)
                history["train_loss"].append(train_loss)
                if verbose:
                    print("Epoch: ", history["epochs"][-1])
                    print("Train loss: ", history["train_loss"][-1])
                    print("Learning Rate: ", optim_list[-1].param_groups[0]["lr"])
            aggregated_gradient_real = [torch.zeros(param.shape).to(device) for param in approx_mpc_list[0].net.parameters()]
            history_real["epochs"].append(epoch)
            history_real["train_loss"].append(train_loss)
            # aggregate and update server model for comparison

            weights = (1 / N_part) * torch.ones(N_part,
                                                device=device)

            for weight, gradient in zip(weights, gradients):
                train_list[0].add_gradient_updates(aggregated_gradient_real, gradient, weight=weight)

            # Encrypted aggregation

            len_grad_parts = batch_size
            len_grad = len(train_list[0].flatten(gradients[0]))
            N_grad_parts = int(np.ceil(len_grad / len_grad_parts))

            encrypted_gradients = []
            pt_weights = []
            start_ges = time.time()
            for k in range(N_part):
                start = time.time()

                encrypted_part = []
                flattened_gradient_padded = torch.zeros(len_grad_parts * N_grad_parts, device=device)
                flattened_gradient_padded[:len_grad] = train_list[k].flatten(gradients[k])
                for m in range(N_grad_parts):
                    x = flattened_gradient_padded[
                        m * len_grad_parts:(m + 1) * len_grad_parts].detach().cpu().numpy().tolist()
                    pt = cc.MakeCKKSPackedPlaintext(x)
                    start_in = time.time()
                    ci = cc.Encrypt(keys.publicKey, pt)
                    print(time.time() - start_in)

                    encrypted_part.append(ci)

                encrypted_gradients.append(encrypted_part)
                stop = time.time()
                print(f'Encryption participant: {stop - start}')
            start = time.time()
            for k in range(N_part):
                for m in range(N_grad_parts):
                    encrypted_gradients[k][m] = cc.EvalMult(encrypted_gradients[k][m], 1 / N_part)

            encrypted_aggregated_gradient_padded = encrypted_gradients[0]

            for k in range(N_part - 1):
                for m in range(N_grad_parts):
                    encrypted_aggregated_gradient_padded[m] = cc.EvalAdd(encrypted_aggregated_gradient_padded[m],
                                                                         encrypted_gradients[k + 1][m])
            stop = time.time()
            print(f'Calculation: {stop - start}')
            start = time.time()
            aggregated_gradient_padded = torch.zeros(len_grad_parts * N_grad_parts, device=device)
            for m in range(N_grad_parts):
                aggregated_gradient_padded[m * len_grad_parts:(m + 1) * len_grad_parts] = torch.tensor(
                    cc.Decrypt(encrypted_aggregated_gradient_padded[m], keys.secretKey).GetRealPackedValue()[
                    :len_grad_parts])

            aggregated_gradient = train_list[0].unflatten(aggregated_gradient_padded[:len_grad], gradients[0])
            stop = time.time()
            print(f'Decryption: {stop - start}')
            print(f'Overall: {stop - start_ges}')

            for k in range(N_part):
                train_list[k].add_update_to_model(approx_mpc_list[k].net, aggregated_gradient)
                # Validation
                if val_loader_list is not None:
                    val_loss = train_real.validation_epoch(val_loader)
                    histories[k]["val_loss"].append(val_loss)
                    if verbose:
                        print("Val loss: ", histories[k]["val_loss"][-1])
            train_real.add_update_to_model(approx_mpc_real.net, aggregated_gradient_real)
            if val_loader_list is not None:
                val_loss = train_real.validation_epoch(val_loader)
            history_real["val_loss"].append(val_loss)
    result_path = "results/"
    result_name = f"result_fed_training_new_2"
    with open(result_path + result_name + '.json', 'w') as f:
        json.dump(histories, f, indent=4)
    approx_mpc_list[0].save_to_state_dict("training/approx_mpc_new_2.pth")

for eval in range(N_part+3):

    approx_mpc = ApproxMPC(mpc)

    # configuring approximate mpc settings
    approx_mpc.settings.n_hidden_layers = 4
    approx_mpc.settings.n_neurons = 100
    approx_mpc.settings.device="cpu"

    if eval < N_part+1:
        approx_mpc.settings.lbx = torch.tensor([0.2, 0.2, ld[eval][0], ld[eval][1]]).reshape((-1, 1))
        approx_mpc.settings.ubx = torch.tensor([0.8, 0.8, ud[eval][0], ud[eval][1]]).reshape((-1, 1))
    elif eval > N_part+1:
        approx_mpc.settings.lbx = torch.tensor([0.2, 0.2, ld[eval-2][0], ld[eval-2][1]]).reshape((-1, 1))
        approx_mpc.settings.ubx = torch.tensor([0.8, 0.8, ud[eval-2][0], ud[eval-2][1]]).reshape((-1, 1))
    approx_mpc.u0 = u0
    # approximate mpc setup
    approx_mpc.setup()
    if eval < N_part+1:
        approx_mpc.load_from_state_dict(f"training/results_dataset_new_2_{eval}/approx_mpc.pth")
        # pushing initial condition to approx_mpc

    if eval>N_part+1:
        approx_mpc.load_from_state_dict("training/approx_mpc_new_2.pth")
    # Initialize graphic:
    graphics_0 = do_mpc.graphics.Graphics(simulator.data)
    fig_0, ax_0 = plt.subplots(6, sharex=True)
    graphics_1 = do_mpc.graphics.Graphics(simulator.data)
    fig_1, ax_1 = plt.subplots(6, sharex=True)

    # Configure plot:
    # adding each lines in th plot
    graphics_0.add_line(var_type="_x", var_name="SOC_bat", axis=ax_0[0])
    graphics_0.add_line(var_type="_x", var_name="m_h", axis=ax_0[1])
    graphics_0.add_line(var_type="_aux", var_name="P_grid", axis=ax_0[2])
    graphics_1.add_line(var_type="_u", var_name="P_bat", axis=ax_1[0])
    graphics_1.add_line(var_type="_u", var_name="P_elect", axis=ax_1[1])
    graphics_1.add_line(var_type="_u", var_name="P_fuel", axis=ax_1[2])

    # modifying the labels for the plot
    ax_0[0].set_ylabel(r"SOC $[\%]$")
    ax_0[1].set_ylabel(r"$m_h$ $[\%]$")
    ax_0[2].set_ylabel(r"$P_{\text{grid}}$ [W]")
    ax_0[3].set_ylabel(r"$U_{\text{bat}}$ [V]")
    ax_0[4].set_ylabel(r"$U_{\text{elect}}$ [V]")
    ax_0[5].set_ylabel(r"$U_{\text{fuel}}$ [V]")
    ax_1[0].set_ylabel(r"$P_{\text{bat}}$ [W]")
    ax_1[1].set_ylabel(r"$P_{\text{elect}}$ [W]")
    ax_1[2].set_ylabel(r"$P_{\text{fuel}}$ [W]")
    ax_1[3].set_ylabel(r"$I_{\text{bat}}$ [A]")
    ax_1[4].set_ylabel(r"$I_{\text{elect}}$ [A]")
    ax_1[5].set_ylabel(r"$I_{\text{fuel}}$ [A]")
    ax_0[5].set_xlabel("time [s]")
    ax_1[5].set_xlabel("time [s]")

    # Update properties for all prediction lines:
    for line_i in graphics_0.pred_lines.full:
        line_i.set_linewidth(1)
    for line_i in gfraphics_1.pred_lines.full:
        line_i.set_linewidth(1)


    fig_0.align_ylabels()
    fig_0.tight_layout()
    fig_1.align_ylabels()
    fig_1.tight_layout()
    plt.ion()

    timer = Timer()
    results=dict()
    results["stage_cost"]=[]
    results["time"]=[]
    results["state_cons_viol"]=[]
    results["input_cons_viol"]=[]
    results["states"]=[]
    results["inputs"]=[]
    results["P_grid"] = []
    lbx = np.array([[0.2], [0.2]])
    ubx = np.array([[0.8], [0.8]])
    lbu = np.array([[-5000], [5000],[0]])
    ubu = np.array([[5000], [20000],[20000]])
    lbp= np.array([[0],[-10000]])
    ubp= np.array([[15000],[15000]])
    rand_lp=np.array([[0.35],[0.8e-3],[0.9],[900],[0.9e-1]])
    rand_up=np.array([[0.45],[1.2e-3],[1.0],[1000],[1e-1]])
    num_traj=100
    # simulation of the plant
    sim_time=20
    np.random.seed(42)
    viol_list=[]
    for m in range(num_traj):
        x0=np.random.uniform(lbx,ubx)
        results["states"].append(x0.tolist())

        u_prev=np.random.uniform(lbu,ubu)

        p=np.random.uniform(lbp,ubp)
        rand=np.random.uniform(rand_lp,rand_up)
        mpc.reset_history()
        simulator.reset_history()
        u0=u_prev
        mpc.u0=u0
        simulator.u0=u0
        mpc.x0=x0
        approx_mpc.u0=u0
        simulator.x0=x0
        simulator.z0=np.array([[0],[50],[100]])
        simulator.set_initial_guess()
        tvp_num = mpc.get_tvp_template()
        for r in range(mpc.settings.n_horizon):
            tvp_num["_tvp", :] =  p
        def tvp_fun(t_now):
            return tvp_num
        mpc.set_tvp_fun(tvp_fun)

        tvp_sim_num = simulator.get_tvp_template()

        tvp_sim_num["P_solar"] = p[0]
        tvp_sim_num["P_req"] = p[1]

        def tvp_sim_fun(t_now):
            return tvp_sim_num

        simulator.set_tvp_fun(tvp_sim_fun)

        p_sim_num = simulator.get_p_template()

        p_sim_num["kappa_elect"] = rand[0]
        p_sim_num["R_fuel"] = rand[1]
        p_sim_num["eta_bat"] = rand[2]
        p_sim_num["Q_bat"] = rand[3]
        p_sim_num["m_hmax"] = rand[4]


        def p_sim_fun(t_now):
            return p_sim_num

        simulator.set_p_fun(p_sim_fun)
        mpc.set_initial_guess()
        simulator.set_initial_guess()
        for k in range(sim_time):
            timer.tic()
            u_prev=u0
            x=np.concatenate((x0,p))
            t1=time.time()
            if eval<N_part+1 or eval>N_part+1:
                u0 = approx_mpc.make_step(x,clip_to_bounds=True)
            else:
                u0=mpc.make_step(x0)
            t2 = time.time()
            results["time"].append(t2-t1)
            simulator.z0 = np.array([[0], [50], [100]])
            simulator.set_initial_guess()



            timer.toc()

            try:
                y_next = simulator.make_step(u0)
            except:
                viol_list.append(num_traj-k)
                break
            # for the current state y_next, computes the next state x0
            x0 = estimator.make_step(y_next)
            results["stage_cost"].append((10*(x0[0][0] - 0.5) ** 2+10*(x[1][0] - 0.5) ** 2+(simulator.sim_p_num['_tvp'][1].full()/1000-(simulator.sim_p_num['_tvp'][0].full()-u0[0][0]-u0[1][0]+u0[2][0])/1000)**2+(u0[0][0]/10000-u_prev[0][0]/10000)**2+(u0[1][0]/10000-u_prev[1][0]/10000)**2+(u0[2][0]/10000-u_prev[2][0]/10000)**2)[0][0])#(10000*(x0[0][0] - 0.5) ** 2+10000*(x[1][0] - 0.5) ** 2+(simulator.sim_p_num['_tvp'][1].full()-(simulator.sim_p_num['_tvp'][0].full()-u0[0][0]-u0[1][0]+u0[2][0]))**2+1000*(u0[0][0]/10000-u_prev[0][0]/10000)**2+1000*(u0[1][0]/10000-u_prev[1][0]/10000)**2+1000*(u0[2][0]/10000-u_prev[2][0]/10000)**2)[0][0])#-(simulator.sim_p_num['_tvp'][1].full())*(simulator.sim_p_num['_tvp'][0].full()-u0[0][0]-u0[1][0]+u0[2][0])
            if x0[0][0]>ubx[0][0]:
                results["state_cons_viol"].append((x0[0][0]-ubx[0][0])/(ubx[0][0]-lbx[0][0]))
            elif x0[0][0]<lbx[0][0]:
                results["state_cons_viol"].append((lbx[0][0]-x0[0][0]) / (ubx[0][0] - lbx[0][0]))
            elif x0[1][0]>ubx[1][0]:
                results["state_cons_viol"].append((x0[1][0] - ubx[1][0]) / (ubx[1][0] - lbx[1][0]))
            elif x0[1][0]<lbx[1][0]:
                results["state_cons_viol"].append((lbx[1][0] - x0[1][0]) / (ubx[1][0] - lbx[1][0]))
            results["states"].append(x0.tolist())
            results["inputs"].append(u0.tolist())
            results["P_grid"].append(simulator.sim_p_num['_tvp'][1].full()[0][0]-(simulator.sim_p_num['_tvp'][0].full()-u0[0][0]-u0[1][0]+u0[2][0])[0][0])
            # update the graphics
            if show_animation:
                graphics_0.plot_results(t_ind=k)
                #graphics_0.plot_predictions(t_ind=k)
                graphics_0.reset_axes()
                graphics_1.plot_results(t_ind=k)
                #graphics_1.plot_predictions(t_ind=k)
                graphics_1.reset_axes()
                plt.show()
                plt.pause(0.01)
    print(len(results["state_cons_viol"]))
    print(sum(results["stage_cost"]).full()/len(results["stage_cost"]))
    results["mean_time"]=sum(results["time"]).full()[0][0]/len(results["time"])
    results["mean_cost"]=sum(results["stage_cost"]).full()[0][0]/len(results["stage_cost"])
    results["num_cons"]=len(results["state_cons_viol"])+sum(viol_list).full()[0][0]
    result_path="results/"
    result_name=f"result_new_2_traj_{eval}"
    if store_results:
        with open(result_path+result_name+'.json', 'w') as f:
            json.dump(results, f,indent=4)
# print the results
timer.info()

input("Press any key to exit.")