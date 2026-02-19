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

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from casadi import *
from casadi.tools import *
import pdb
import sys
import os

import scienceplots
plt.style.use('science')
import config_mpl_2


# from examples.CSTR_approx_MPC.main_2 import cons_val_u_list

rel_do_mpc_path = os.path.join('..', '..')
sys.path.append(rel_do_mpc_path)
import do_mpc
from do_mpc.tools import Timer
from pathlib import Path
import matplotlib.pyplot as plt
import pickle
import time
import matplotlib
import torch

from do_mpc.approximateMPC_2.sampling import Sampler
from do_mpc.approximateMPC_2.approx_MPC import ApproxMPC, Trainer, FeedforwardNN

from template_model import template_model
from template_mpc import template_mpc
from template_simulator import template_simulator

""" User settings: """
show_animation = True
store_results = True
# matplotlib.use('TkAgg')

model = template_model()
mpc = template_mpc(model, silence_solver=True)
simulator = template_simulator(model)
estimator = do_mpc.estimator.StateFeedback(model)

# # Set the initial state of mpc and simulator:
# C_a_0 = 0.8 # This is the initial concentration inside the tank [mol/l]
# C_b_0 = 0.5 # This is the controlled variable [mol/l]
# T_R_0 = 134.14 #[C]
# T_K_0 = 130.0 #[C]
# x0 = np.array([C_a_0, C_b_0, T_R_0, T_K_0]).reshape(-1,1)
# u0=np.array([[5],[-8500]])
# p0=np.array([[125]])
# mpc.x0 = x0
# simulator.x0 = x0
# mpc.u0=u0
# mpc.set_initial_guess()
lbx = np.array([[0.1], [0.1], [50], [50]])
ubx = np.array([[2], [2], [140], [140]])
lbu = np.array([[5], [-8500]])
ubu = np.array([[100], [0]])
lbp = np.array([[125]])
ubp = np.array([[135]])
lb = np.concatenate((lbx, lbu, lbp), axis=0)
ub = np.concatenate((ubx, ubu, ubp), axis=0)
n_samples = 1001

n_layers = 3
n_neurons = 100
n_in = 7
n_out = 2
net = FeedforwardNN(n_in=n_in, n_out=n_out, n_neurons=n_neurons)
# net=FeedforwardNN(n_in=mpc.model.n_x+mpc.model.n_u+model.n_tvp,n_out=mpc.model.n_u,n_neurons=100,n_hidden_layers=2)
approx_mpc = ApproxMPC(net,device='cpu')
sampler = Sampler()
approx_mpc.shift_from_box(lbu.T, ubu.T, lb.T, ub.T)
approx_mpc.ub_u = torch.tensor(ubu.T)
approx_mpc.lb_u = torch.tensor(lbu.T)
trainer = Trainer(approx_mpc)
# for k in range(6):
#     lbp = np.array([[125+2*(k)]])
#     ubp = np.array([[125+2*(k)]])
#     data_dir = './sampling_'+str(k)
#     sampler.default_sampling(mpc,simulator,estimator,n_samples,lbx,ubx,lbu,ubu,data_dir,parametric=True,lbp=lbp,ubp=ubp)
#     trainer.scale_data(data_dir,n_samples)
# #n_opt=7180
# n_epochs=1000
# trainer.default_training(data_dir,n_samples,n_epochs)
# approx_mpc.save_to_state_dict('approx_mpc.pth')
# Initialize graphic:
graphics = do_mpc.graphics.Graphics(simulator.data)

fig, ax = plt.subplots(4, sharex=True)
# Configure plot:
graphics.add_line(var_type='_x', var_name='C_a', axis=ax[0])
graphics.add_line(var_type='_x', var_name='C_b', axis=ax[1])
# graphics.add_line(var_type='_x', var_name='T_R', axis=ax[1])
# graphics.add_line(var_type='_x', var_name='T_K', axis=ax[1])
# graphics.add_line(var_type='_aux', var_name='T_dif', axis=ax[2])
graphics.add_line(var_type='_u', var_name='Q_dot', axis=ax[2])
graphics.add_line(var_type='_u', var_name='F', axis=ax[3])
ax[0].set_ylabel('c_A [mol/l]')
ax[1].set_ylabel('C_B [mol/l]')
# ax[2].set_ylabel('$\Delta$ T [K]')
ax[2].set_ylabel('Q [kW]')
ax[3].set_ylabel('Flow [l/h]')
ax[3].set_xlabel('time [h]')
# Update properties for all prediction lines:
for line_i in graphics.pred_lines.full:
    line_i.set_linewidth(1)

# label_lines = graphics.result_lines['_x', 'C_a']+graphics.result_lines['_x', 'C_b']
# ax[0].legend(label_lines, ['C_a', 'C_b'])
# label_lines = graphics.result_lines['_x', 'T_R']+graphics.result_lines['_x', 'T_K']
# ax[1].legend(label_lines, ['T_R', 'T_K'])

fig.align_ylabels()
fig.tight_layout()
plt.ion()
lbp = np.array([[125]])
ubp = np.array([[135]])
timer = Timer()
nn_stage_cost_list = []
mpc_stage_cost_list = []
nn_cons_val_x_list = []
mpc_cons_val_x_list = []
nn_cons_val_u_list = []
mpc_cons_val_u_list = []
nn_time_iter_list = []
mpc_time_iter_list = []
nn_time_mean_list = []
mpc_time_mean_list = []
nn_c_A_list = []
mpc_c_A_list = []
nn_c_B_list = []
mpc_c_B_list = []
nn_T_R_list = []
mpc_T_R_list = []
nn_T_K_list = []
mpc_T_K_list = []
nn_F_list = []
mpc_F_list = []
nn_Q_dot_list = []
mpc_Q_dot_list = []
nn_time_list = []
mpc_time_list = []
mse_x_list=[]
mse_u_list=[]
mpc_x_list=[]
mpc_u_list=[]
nn_x_list=[]
nn_u_list=[]


confs=['local','local','local','local','local','local','local','fedsgd_he','fedsgd_sec','fedsgd_thresh']
runs=[201,201,201,201,201,201,201,203,12,10]
parts=[0,0,1,2,3,4,5,0,0,0]
for exper in range(len(confs)):
    conf = confs[exper]
    run = runs[exper]
    part = parts[exper]

    approx_mpc.load_from_state_dict('./approx_mpc_models_' + conf + f'/run_{run}/approx_MPC_state_dict_{part}')
    approx_mpc.net.to('cpu')


    np.random.seed(42)
    n_runs = 1000
    mpc_infeasible = np.zeros(n_runs)
    x0_list = [np.random.uniform(lbx, ubx).reshape(-1, 1) for _ in range(n_runs)]
    p0_list = [np.array([125]).reshape(-1,1),np.array([127]).reshape(-1,1),np.array([129]).reshape(-1,1),np.array([131]).reshape(-1,1),np.array([133]).reshape(-1,1),np.array([135]).reshape(-1,1),3]#[np.random.uniform(lbp, ubp).reshape(-1, 1) for _ in range(n_runs)]
    u0_list = [np.random.uniform(lbu, ubu).reshape(-1, 1) for _ in range(n_runs)]
    alpha_list=[np.random.uniform(0.95, 1.05) for _ in range(n_runs)]
    beta_list=[np.random.uniform(0.9, 1.1) for _ in range(n_runs)]
    C_a_0 = 0.8  # This is the initial concentration inside the tank [mol/l]
    C_b_0 = 0.5  # This is the controlled variable [mol/l]
    T_R_0 = 134.0  # [C]
    T_K_0 = 130.0  # [C]
    x00 = np.array([C_a_0, C_b_0, T_R_0, T_K_0]).reshape(-1, 1)
    start = time.time()
    n_act=1

    for r in range(5,n_runs):
        print(f'Experiment: {exper}/Run: {r}/Feasible runs: {r-np.sum(mpc_infeasible)}/Tin: {p0_list[r%6]}/alpha: {alpha_list[r]}/beta: {beta_list[r]}')
        if np.sum(mpc_infeasible)==r-n_act-5:
            break

        u00 = np.array([[5], [-8500]])#u0_list[r]  # ##
        p0 = p0_list[r%6]#np.array([[135]])  # p0_list[r]
        template = simulator.get_p_template()
        template['alpha'] = alpha_list[r]#np.random.uniform(0.95, 1.05)
        template['beta'] = beta_list[r]#np.random.uniform(0.9, 1.1)


        def p_fun(t_curr):
            return template


        # Run with MPC
        x0 = x00#x0_list[r]  # Reset to same x0
        mpc.x0 = x0
        simulator.x0 = x0
        mpc.u0 = u00
        mpc.set_initial_guess()
        simulator.set_p_fun(p_fun)
        simulator.reset_history()
        estimator = do_mpc.estimator.StateFeedback(model)
        stage_cost = 0
        time_iter = []
        cons_val_x_list = []
        cons_val_u_list = []
        u0 = u00
        u0_old = u00
        for k in range(40):
            t1 = time.time()
            u0 = mpc.make_step(x0)
            t2 = time.time()
            time_iter.append(t2 - t1)

            template_tvp = simulator.get_tvp_template()


            def tvp_fun_sim(t_curr):
                for kk in range(21):
                    template_tvp['T_in'] = p0
                return template_tvp


            simulator.set_tvp_fun(tvp_fun_sim)
            y_next = simulator.make_step(u0)
            x0 = estimator.make_step(y_next)
            for s in range(len(x0)):
                if x0[s] > ubx[s]:
                    mpc_infeasible[r] = 1
                    continue
                    cons_val_x_list.append((x0[s] - ubx[s]) / (ubx[s] - lbx[s]))
                if x0[s] < lbx[s]:
                    mpc_infeasible[r] = 1
                    continue
                    cons_val_x_list.append(-(x0[s] - lbx[s]) / (ubx[s] - lbx[s]))
            for s in range(len(u0)):
                if u0[s] > ubu[s]:
                    cons_val_u_list.append((u0[s] - ubu[s]) / (ubu[s] - lbu[s]))
                if u0[s] < lbu[s]:
                    cons_val_u_list.append(-(u0[s] - lbu[s]) / (ubu[s] - lbu[s]))
            # if k == 0:
            #    stage_cost += (x0[0][0] - 0.7) ** 2 + (x0[1][0] - 0.6) ** 2
            # else:
            stage_cost += (x0[0][0] - 0.7) ** 2 + (x0[1][0] - 0.6) ** 2 + 0.1 * (u0[0][0]/100 - u0_old[0][0]/100) ** 2 + (
                1e-3) * (u0[1][0]/2000 - u0_old[1][0]/2000) ** 2
            u0_old = u0
            if mpc_infeasible[r]:
                continue
            if show_animation:
                graphics.plot_results(t_ind=k)
                graphics.reset_axes()
                plt.show()
                plt.pause(0.01)
        if not mpc_infeasible[r] and r==5:
            mpc_stage_cost_list.append(stage_cost)
            mpc_time_iter_list.append(time_iter)
            mpc_time_mean_list.append(np.mean(np.array(time_iter)))
            mpc_c_A_list.append(simulator.data['_x'][:, 0])
            mpc_c_B_list.append(simulator.data['_x'][:, 1])
            mpc_T_K_list.append(simulator.data['_x'][:, 2])
            mpc_T_R_list.append(simulator.data['_x'][:, 3])
            mpc_F_list.append(simulator.data['_u'][:, 0])
            mpc_Q_dot_list.append(simulator.data['_u'][:, 1])
            mpc_time_list.append(simulator.data['_time'])
            mpc_cons_val_x_list.extend(cons_val_x_list)
            mpc_cons_val_u_list.extend(cons_val_u_list)
            mpc_x_list.append(simulator.data['_x'])
            mpc_u_list.append(simulator.data['_u'])

            #     cons_val_u_list.append(cons_val_u)
            #     cons_val_x_list.append(cons_val_x)

            # Run with NN
            x0 = x00#x0_list[r]
            mpc.x0 = x0
            simulator.x0 = x0
            mpc.u0 = u00
            mpc.set_initial_guess()
            template_mpc = mpc.get_tvp_template()


            def tvp_fun(t_curr):
                for k in range(mpc.settings.n_horizon + 1):
                    template_mpc['_tvp', k, 'T_in'] = p0
                return template_mpc


            mpc.set_tvp_fun(tvp_fun)
            simulator.set_p_fun(p_fun)
            simulator.reset_history()
            estimator = do_mpc.estimator.StateFeedback(model)
            stage_cost = 0
            time_iter = []
            cons_val_x_list = []
            cons_val_u_list = []
            u0_old = u00
            u0 = u00
            for k in range(40):
                t1 = time.time()
                x = np.concatenate((x0, u0, p0), axis=0).squeeze()

                u0 = approx_mpc.make_step(x, clip_to_bounds=True)
                t2 = time.time()
                time_iter.append(t2 - t1)

                template_tvp = simulator.get_tvp_template()


                def tvp_fun_sim(t_curr):
                    for kk in range(21):
                        template_tvp['T_in'] = p0
                    return template_tvp


                simulator.set_tvp_fun(tvp_fun_sim)
                y_next = simulator.make_step(u0)
                x0 = estimator.make_step(y_next)
                for s in range(len(x0)):
                    if x0[s] > ubx[s]:
                        cons_val_x_list.append((x0[s] - ubx[s]) / (ubx[s] - lbx[s]))
                    if x0[s] < lbx[s]:
                        cons_val_x_list.append(-(x0[s] - lbx[s]) / (ubx[s] - lbx[s]))
                for s in range(len(u0)):
                    if u0[s] > ubu[s]:
                        cons_val_u_list.append((u0[s] - ubu[s]) / (ubu[s] - lbu[s]))
                    if u0[s] < lbu[s]:
                        cons_val_u_list.append(-(u0[s] - lbu[s]) / (ubu[s] - lbu[s]))
                # if k==0:
                #     stage_cost += (x0[0][0] - 0.7) ** 2 + (x0[1][0] - 0.6) ** 2
                # else:
                stage_cost += (x0[0][0] - 0.7) ** 2 + (x0[1][0] - 0.6) ** 2 + 0.1 * (u0[0][0]/100 - u0_old[0][0]/100) ** 2 + (
                    1e-3) * (u0[1][0]/2000 - u0_old[1][0]/2000) ** 2
                u0_old = u0
                if show_animation:
                    graphics.plot_results(t_ind=k)
                    graphics.reset_axes()
                    plt.show()
                    plt.pause(0.01)
            nn_stage_cost_list.append(stage_cost)
            nn_time_iter_list.append(time_iter)
            nn_time_mean_list.append(np.mean(np.array(time_iter)))
            nn_c_A_list.append(simulator.data['_x'][:, 0])
            nn_c_B_list.append(simulator.data['_x'][:, 1])
            nn_T_K_list.append(simulator.data['_x'][:, 2])
            nn_T_R_list.append(simulator.data['_x'][:, 3])
            nn_F_list.append(simulator.data['_u'][:, 0])
            nn_Q_dot_list.append(simulator.data['_u'][:, 1])
            nn_time_list.append(simulator.data['_time'])
            nn_cons_val_x_list.extend(cons_val_x_list)
            nn_cons_val_u_list.extend(cons_val_u_list)
            nn_x_list.append(simulator.data['_x'])
            nn_u_list.append(simulator.data['_u'])
            mse_x_list.append(np.sum((nn_x_list[-1]-mpc_x_list[-1])**2))
            mse_u_list.append(np.sum((nn_u_list[-1] - mpc_u_list[-1]) ** 2))

print(config_mpl_2.textwidth)
print(config_mpl_2.textwidth / config_mpl_2.golden_ratio)
fig, ax = plt.subplots(2,3,figsize=(2*config_mpl_2.textwidth, config_mpl_2.textwidth /(config_mpl_2.golden_ratio)),sharex="col")
ax[0][0].plot(nn_time_list[1], nn_c_A_list[1], label='Local $T_{\mathrm{in},1}$', linestyle='dashed')
ax[0][0].plot(nn_time_list[6], nn_c_A_list[6], label='Local $T_{\mathrm{in},6}$', linestyle='dashed')
ax[0][0].plot(nn_time_list[8], nn_c_A_list[8], label='FL SESH (proposed)')
ax[0][0].plot(mpc_time_list[1], mpc_c_A_list[1], label='MPC',color='black',alpha=0.5)
ax[0][0].set_ylim([0.6, 1.0])
ax[0][0].set_ylabel('$c_A$ [mol/l]')
#ax[0].legend(loc=1)

ax[1][0].plot(nn_time_list[1], nn_c_B_list[1], linestyle='dashed')
ax[1][0].plot(nn_time_list[6], nn_c_B_list[6], linestyle='dashed')
ax[1][0].plot(nn_time_list[8], nn_c_B_list[8], label='FL HE')
ax[1][0].plot(mpc_time_list[1], mpc_c_B_list[1], label='MPC',color='black',alpha=0.5)
ax[1][0].set_ylabel('$c_B$ [mol/l]')
ax[1][0].set_ylim([0.5, 0.8])
ax[1][0].set_xlabel('time [h]')
#ax[1].legend(loc=1)

ax[0][1].plot(nn_time_list[1], nn_T_R_list[1], label='Local 125', linestyle='dashed')
ax[0][1].plot(nn_time_list[6], nn_T_R_list[6], label='Local 135', linestyle='dashed')
ax[0][1].plot(nn_time_list[8], nn_T_R_list[8], label='FL HE')
ax[0][1].plot(mpc_time_list[1], mpc_T_R_list[1], label='MPC',color='black',alpha=0.5)
rect = patches.Rectangle((-0.01, 140), 0.22, 10, linewidth=1, edgecolor='gray', facecolor='gray',alpha=0.5)
ax[0][1].add_patch(rect)
#ax[2].plot(mpc_time_list[1], 140*np.ones(len(mpc_time_list[1])),color='red',linestyle='dotted')
ax[0][1].set_ylim([110, 150])
ax[0][1].set_ylabel('$T_R$ [°C]')
#ax[2].legend()

ax[1][1].plot(nn_time_list[1], nn_T_K_list[1], label='Local 125', linestyle='dashed')
ax[1][1].plot(nn_time_list[6], nn_T_K_list[6], label='Local 135', linestyle='dashed')
ax[1][1].plot(nn_time_list[8], nn_T_K_list[8], label='FL HE')
ax[1][1].plot(mpc_time_list[1], mpc_T_K_list[1], label='MPC',color='black',alpha=0.5)
rect = patches.Rectangle((-0.01, 140), 0.22, 10, linewidth=1, edgecolor='gray', facecolor='gray',alpha=0.5)
ax[1][1].add_patch(rect)
#ax[3].plot(mpc_time_list[1], 140*np.ones(len(mpc_time_list[1])),color='red',linestyle='dotted')
ax[1][1].set_ylabel('$T_K$ [°C]')
ax[1][1].set_ylim([110, 150])
ax[1][1].set_xlabel('time [h]')
# ax[1].legend()


ax[0][2].plot(nn_time_list[1], nn_F_list[1], label='Local 125', linestyle='dashed')
ax[0][2].plot(nn_time_list[6], nn_F_list[6], label='Local 135', linestyle='dashed')
ax[0][2].plot(nn_time_list[8], nn_F_list[8], label='FL HE')
ax[0][2].plot(mpc_time_list[1], mpc_F_list[1], label='MPC',color='black',alpha=0.5)
ax[0][2].set_ylabel('$F$ [l/h]')
#ax[0][2].set_xlabel('time [h]')
ax[0][2].set_ylim([0, 20])
# ax[2].legend()

ax[1][2].plot(nn_time_list[1], nn_Q_dot_list[1], label='Local 125', linestyle='dashed')
ax[1][2].plot(nn_time_list[6], nn_Q_dot_list[6], label='Local 135', linestyle='dashed')
ax[1][2].plot(nn_time_list[8], nn_Q_dot_list[8], label='FL HE')
ax[1][2].plot(mpc_time_list[1], mpc_Q_dot_list[1], label='MPC',color='black',alpha=0.5)
#ax[5].plot(mpc_time_list[1], 0*np.ones(len(mpc_time_list[1])),color='red',linestyle='dotted')
rect = patches.Rectangle((-0.01, 0), 0.22, 1000, linewidth=1, edgecolor='gray', facecolor='gray',alpha=0.5)
ax[1][2].add_patch(rect)
ax[1][2].set_ylabel('$\dot{Q}$ [kW]')
ax[1][2].set_xlabel('time [h]')
ax[1][2].set_ylim([-8500, 1000])

fig.align_ylabels()
# Exported figures has no useless margins
fig.tight_layout()
handles, labels = ax[0][0].get_legend_handles_labels()
order = [3,2,0,1]#
order_2=[2,3]
fig.legend(
        [handles[idx] for idx in order],
        [labels[idx] for idx in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=4,
        frameon=True
    )
#plt.legend([handles[idx] for idx in order], [labels[idx] for idx in order])
#ax[0][0].legend([handles[idx] for idx in order], [labels[idx] for idx in order],loc="lower right",frameon=True, bbox_to_anchor=(1,1),ncol=2)
#ax[0][1].legend([handles[idx] for idx in order_2], [labels[idx] for idx in order_2],loc="lower right",frameon=True, bbox_to_anchor=(1,1),ncol=2)
#ax[0].legend([handles[idx] for idx in order_2], [labels[idx] for idx in order_2], loc="lower right", frameon=True,
 #                  bbox_to_anchor=(1, 1))
fig.show()
# ax[3].legend()
# timer.info()
# timer.hist()
import pickle

# ax[0].hlines(lbx[0],0,0.2,colors='r',linestyles='dashed')
# ax[0].hlines(ubx[0],0,0.2,colors='r',linestyles='dashed')
# ax[1].hlines(lbx[2],0,0.2,colors='r',linestyles='dashed')
# ax[1].hlines(ubx[2],0,0.2,colors='r',linestyles='dashed')
# ax[2].hlines(lbu[0],0,0.2,colors='r',linestyles='dashed')
# ax[2].hlines(ubu[0],0,0.2,colors='r',linestyles='dashed')
# ax[3].hlines(lbu[1],0,0.2,colors='r',linestyles='dashed')
# ax[3].hlines(ubu[1],0,0.2,colors='r',linestyles='dashed')

save_folder = 'figures'
fig.savefig(save_folder + '/Overview_one_col_T1_clip.png')
fig.savefig(save_folder + '/Overview_one_col_T1_clip.pdf')
'''
# Save to a pickle file
'''

# res_nn = np.zeros(7)
# res_nn[0] = np.mean(np.array(nn_stage_cost_list))
# res_nn[1] = len(nn_cons_val_x_list) / (n_act * 40 * 4)
# res_nn[2] = np.mean(np.array(nn_cons_val_x_list))
# res_nn[3] = len(nn_cons_val_u_list) / (n_act * 40 * 2)
# res_nn[4] = np.mean(np.array(nn_cons_val_u_list))
# res_nn[5] = np.sum(np.array(mse_x_list))/(n_act* 40* 4)
# res_nn[6] = np.sum(np.array(mse_u_list))/(n_act* 40* 2)
# #np.savetxt(save_folder + f'/Closed_Loop_Results_NN_{part}.txt', res_nn)
# print(f'NN stage cost: {np.mean(np.array(nn_stage_cost_list))}')
# print(f'NN x viol: {len(nn_cons_val_x_list) / (n_act * 40 * 4)}')
# print(f'NN x viol dist: {np.mean(np.array(nn_cons_val_x_list))}')
# print(f'NN u viol: {len(nn_cons_val_u_list) / (n_act * 40 * 2)}')
# print(f'NN u viol dist: {np.mean(np.array(nn_cons_val_u_list))}')
# print(f'NN x mse: {np.sum(np.array(mse_x_list))/(n_act* 40* 4)}')
# print(f'NN u mse: {np.sum(np.array(mse_u_list))/(n_act* 40* 2)}')
# res_mpc = np.zeros(5)
# res_mpc[0] = np.mean(np.array(mpc_stage_cost_list))
# res_mpc[1] = len(mpc_cons_val_x_list) / (n_act * 40 * 4)
# res_mpc[2] = np.mean(np.array(mpc_cons_val_x_list))
# res_mpc[3] = len(mpc_cons_val_u_list) / (n_act * 40 * 2)
# res_mpc[4] = np.mean(np.array(mpc_cons_val_u_list))
# #np.savetxt(save_folder + f'/Closed_Loop_Results_MPC_{part}.txt', res_mpc)
# print(f'MPC stage cost: {np.mean(np.array(mpc_stage_cost_list))}')
# print(f'MPC x viol: {len(mpc_cons_val_x_list) / (n_act * 40 * 4)}')
# print(f'MPC x viol dist: {np.mean(np.array(mpc_cons_val_x_list))}')
# print(f'MPC u viol: {len(mpc_cons_val_u_list) / (n_act * 40 * 2)}')
# print(f'MPC u viol dist: {np.mean(np.array(mpc_cons_val_u_list))}')

# with open(save_folder + f'/nn_stage_cost_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_stage_cost_list, file)
# with open(save_folder + f'/nn_time_iter_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_time_iter_list, file)
# with open(save_folder + f'/nn_time_mean_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_time_mean_list, file)
# with open(save_folder + f'/nn_cons_val_x_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_cons_val_x_list, file)
# with open(save_folder + f'/nn_cons_val_u_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_cons_val_u_list, file)
# with open(save_folder + f'/nn_c_A_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_c_A_list, file)
# with open(save_folder + f'/nn_c_B_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_c_B_list, file)
# with open(save_folder + f'/nn_T_K_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_K_list, file)
# with open(save_folder + f'/nn_T_R_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_R_list, file)
# with open(save_folder + f'/nn_Q_dot_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_K_list, file)
# with open(save_folder + f'/nn_F_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_R_list, file)
#
#
# with open(save_folder + f'/mpc_stage_cost_list_{part}.pkl', 'wb') as file:
#     pickle.dump(mpc_stage_cost_list, file)
# with open(save_folder + f'/mpc_time_iter_list_{part}.pkl', 'wb') as file:
#     pickle.dump(mpc_time_iter_list, file)
# with open(save_folder + f'/mpc_time_mean_list_{part}.pkl', 'wb') as file:
#     pickle.dump(mpc_time_mean_list, file)
# with open(save_folder + f'/mpc_cons_val_x_list_{part}.pkl', 'wb') as file:
#     pickle.dump(mpc_cons_val_x_list, file)
# with open(save_folder + f'/mpc_cons_val_u_list_{part}.pkl', 'wb') as file:
#     pickle.dump(mpc_cons_val_u_list, file)
#
# with open(save_folder + f'/mpc_c_A_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_c_A_list, file)
# with open(save_folder + f'/mpc_c_B_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_c_B_list, file)
# with open(save_folder + f'/mpc_T_K_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_K_list, file)
# with open(save_folder + f'/mpc_T_R_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_R_list, file)
# with open(save_folder + f'/mpc_Q_dot_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_K_list, file)
# with open(save_folder + f'/mpc_F_list_{part}.pkl', 'wb') as file:
#     pickle.dump(nn_T_R_list, file)
# # print(stage_cost)
# # input('Press any key to exit.')
# print(np.sum(1 - mpc_infeasible))
# print(time.time() - start)
#
# # Store results:
# if store_results:
#     do_mpc.data.save_results([mpc, simulator], 'CSTR_MPC')