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

from casadi import *
from casadi.tools import *
import sys
import os

rel_do_mpc_path = os.path.join("..", "..")
sys.path.append(rel_do_mpc_path)
import do_mpc


def template_mpc(model, silence_solver=False):
    """
    --------------------------------------------------------------------------
    template_mpc: tuning parameters
    --------------------------------------------------------------------------
    """
    mpc = do_mpc.controller.MPC(model)

    # Set settings of MPC:
    mpc.settings.n_horizon = 10
    mpc.settings.n_robust = 0
    mpc.settings.open_loop = 0
    mpc.settings.t_step = 1
    mpc.settings.state_discretization = "collocation"
    mpc.settings.collocation_type = "radau"
    mpc.settings.collocation_deg = 2
    mpc.settings.collocation_ni = 1
    mpc.settings.store_full_solution = True

    # suppress solver output
    if silence_solver:
        mpc.settings.supress_ipopt_output()

    # setting up the scaling of the variables
    #mpc.scaling["_x", "T_R"] = 100
    #mpc.scaling["_x", "T_K"] = 100
    mpc.scaling["_u", "P_fuel"] = 10000
    mpc.scaling["_u", "P_elect"] = 10000
    mpc.scaling["_u", "P_bat"] = 10000
    #mpc.scaling["_z", "I_bat"] = 100
    #mpc.scaling["_z", "I_fuel"] = 1000
    #mpc.scaling["_z", "I_elect"] = 1000

    # setting up the cost function
    mterm = 10*(model.x["m_h"] - 0.5) ** 2+10*(model.x["SOC_bat"] - 0.5) ** 2#10000*(model.x["m_h"] - 0.5) ** 2+10000*(model.x["SOC_bat"] - 0.5) ** 2#-model.p['price']*model.p['delta_f']*model.z['P_grid']#(model.x["m_h"] - 0.5) ** 2+(model.x["SOC_bat"] - 0.5) ** 2 #+ (model.x["C_a"] - 0.7) ** 2
    lterm = (model.aux["P_grid"]/1000-model.tvp["P_req"]/1000)**2+(model.x["m_h"] - 0.5) ** 2+(model.x["SOC_bat"] - 0.5) ** 2#(model.aux["P_grid"]-model.tvp["P_req"])**2+10000*(model.x["m_h"] - 0.5) ** 2+10000*(model.x["SOC_bat"] - 0.5) ** 2#-(model.tvp['delta_f'])*model.aux['P_grid']#model.p['delta_f_uncert']#-model.p['price']*model.p['delta_f']*model.z['P_grid']#model.z['P_grid']##+ (model.x["C_a"] - 0.7) ** 2
    mpc.set_objective(mterm=mterm, lterm=lterm)

    # setting up the scaling factor for teh inputs
    mpc.set_rterm(P_elect=100, P_fuel=100,P_bat=100)#P_elect=1000, P_fuel=1000,P_bat=1000)

    # setting up lower boundaries for the states
    mpc.bounds["lower", "_x", "SOC_bat"] = 0.2
    mpc.bounds["lower", "_x", "m_h"] = 0.2


    # setting up upper boundaries for the states
    mpc.bounds["upper", "_x", "SOC_bat"] = 0.8
    mpc.bounds["upper", "_x", "m_h"] = 0.8
    #mpc.bounds["upper", "_x", "T_K"] = 140
    #mpc.bounds["upper", "_x", "T_R"] = 140

    # setting up lower boundaries for the inputs
    mpc.bounds["lower", "_u", "P_bat"] = -5000
    mpc.bounds["lower", "_u", "P_elect"] = 5000
    mpc.bounds["lower", "_z", "I_fuel"] = 50#45
    mpc.bounds["lower", "_u", "P_fuel"] = 0

    # setting up upper boundaries for the inputs
    mpc.bounds["upper", "_u", "P_bat"] = 5000
    mpc.bounds["upper", "_u", "P_elect"] = 20000
    mpc.bounds["upper", "_z", "I_fuel"] = 200
    #mpc.bounds["upper", "_z", "I_elect"] = 450
    mpc.bounds["upper", "_u", "P_fuel"] = 20000
    tvp_num = mpc.get_tvp_template()
    for k in range(mpc.settings.n_horizon):
        tvp_num["_tvp",:]=np.array([50000,0.1])

    def tvp_fun(t_now):
        return tvp_num

    mpc.set_tvp_fun(tvp_fun)
    mpc.set_uncertainty_values(R_fuel=np.array([1e-3,0.8e-3,1.2e-3]),kappa_elect=np.array([0.4,0.35,0.45]),eta_bat=np.array([0.95,0.9,1.0]),Q_bat=np.array([950,900,1000]),m_hmax=np.array([0.95e-1,0.9e-1,1e-1])) # P_solar_uncert=np.array([-2000,0,2000]),delta_f_uncert=np.array([-0.01,0,0.01])
    # completing the setup of the mpc
    mpc.setup()

    # end of function
    return mpc
