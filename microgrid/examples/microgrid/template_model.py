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


def template_model(symvar_type="SX"):
    """
    --------------------------------------------------------------------------
    template_model: Variables / RHS / AUX
    --------------------------------------------------------------------------
    """
    model_type = "continuous"  # either 'discrete' or 'continuous'
    model = do_mpc.model.Model(model_type, symvar_type)

    # Certain parameters
    eta_elect=0.95
    eta_fuel=0.95
    R_fuel=1e-3#0.5
    U_ocvfuel=0.86#52.5
    N_fuel=100
    N_elect=50
    N_bat=100 #100
    eta_bat=0.95
    F=96485
    M=1
    U_electmax=2
    kappa_elect=0.4
    tau_elect=156.42
    Q_bat=1000
    m_hmax=1e-1
    a = [3.3, 3.3, 1.76]
    b = [1.14, 1.14, 2.72]
    c = [0.14, 0.14, 2.11]


    # States struct (optimization variables):
    SOC_bat = model.set_variable(var_type="_x", var_name="SOC_bat", shape=(1, 1))
    m_h = model.set_variable(var_type="_x", var_name="m_h", shape=(1, 1))

    I_bat = model.set_variable(var_type="_z", var_name="I_bat", shape=(1, 1))
    I_elect = model.set_variable(var_type="_z", var_name="I_elect", shape=(1, 1))
    I_fuel = model.set_variable(var_type="_z", var_name="I_fuel", shape=(1, 1))
    #P_grid = model.set_variable(var_type="_z", var_name="P_grid", shape=(1, 1))


    # Input struct (optimization variables):
    P_bat = model.set_variable(var_type="_u", var_name="P_bat")
    P_elect = model.set_variable(var_type="_u", var_name="P_elect")
    P_fuel = model.set_variable(var_type="_u", var_name="P_fuel")
    #P_grid = model.set_variable(var_type="_u", var_name="P_grid")


    # Set expression. These can be used in the cost function, as non-linear constraints
    # or just to monitor another output.

    P_solar=model.set_variable(var_type="_tvp", var_name="P_solar")
    #delta_f=model.set_variable(var_type='_tvp',var_name="delta_f")
    P_req=model.set_variable(var_type="_tvp", var_name="P_req")

    #P_solar_uncert = model.set_variable(var_type="_p", var_name="P_solar_uncert")
    #delta_f_uncert = model.set_variable(var_type='_p', var_name="delta_f_uncert")
    #price=model.set_variable(var_type='_p',var_name="price")
    kappa_elect=model.set_variable(var_type='_p',var_name="kappa_elect")
    R_fuel=model.set_variable(var_type='_p', var_name="R_fuel")
    eta_bat=model.set_variable(var_type='_p', var_name="eta_bat")
    Q_bat = model.set_variable(var_type='_p', var_name="Q_bat")
    m_hmax=model.set_variable(var_type='_p', var_name="m_hmax")
    #P_demand = model.set_variable(var_type="_p", var_name="P_solar")
    # Expressions can also be formed without beeing explicitly added to the model.
    # The main difference is that they will not be monitored and can only be used within the current file.
    #K_1 = beta * K0_ab * exp((-E_A_ab) / (T_R + 273.15))
    #K_2 = K0_bc * exp((-E_A_bc) / (T_R + 273.15))
    #K_3 = K0_ad * exp((-alpha * E_A_ad) / (T_R + 273.15))

    # Differential equations

    P_grid = (P_solar) - P_bat - P_elect + P_fuel#+P_solar_uncert
    m_hin=M/(2*F)*I_elect
    U_elect=N_elect*U_electmax*(1-kappa_elect*exp(-I_elect/tau_elect))
    m_hout=M/(2*F)*I_fuel
    U_fuel=N_fuel*U_ocvfuel-N_fuel*R_fuel*I_fuel
    U_ocv=a[0]*sin(b[0]*SOC_bat+c[0]) + a[1]*sin(b[1]*SOC_bat+c[1]) + a[2]*sin(b[2]*SOC_bat+c[2])
    R_bat=(-22.44*SOC_bat**5+80.927*SOC_bat**4-94.913*SOC_bat**3+74.716*SOC_bat**2-14.544*SOC_bat+38.067)*0.001
    U_bat=N_bat*U_ocv+N_bat*R_bat*I_bat
    model.set_rhs("m_h", (eta_elect*m_hin-eta_fuel*m_hout)/m_hmax)
    model.set_rhs("SOC_bat", eta_bat*I_bat/Q_bat)
    model.set_alg('I_elect',P_elect-U_elect*I_elect)
    model.set_alg('I_fuel',P_fuel-U_fuel*I_fuel)
    model.set_alg('I_bat',P_bat-U_bat*I_bat)
    #model.set_alg('P_grid',P_grid-P_solar+P_bat+P_elect-P_fuel)
    model.set_expression('P_grid',P_grid)
    model.set_expression('U_bat',U_bat)
    model.set_expression('U_elect',U_elect)
    model.set_expression('U_fuel',U_fuel)
    model.set_expression('m_hin',m_hin)
    model.set_expression('m_hout',m_hout)
    #model.set_expression('real_delta_f',delta_f+delta_f_uncert)
    #model.set_expression('real_power',P_solar+P_solar_uncert)
    model.setup()


    # end of function
    return model
