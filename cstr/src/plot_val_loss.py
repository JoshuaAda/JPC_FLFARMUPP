import scienceplots
import sys
import matplotlib.pyplot as plt
plt.style.use('science')

sys.path.append('./Figures')
import config_mpl


import scipy.io as sio

he=sio.loadmat('approx_mpc_models_fedsgd_he/run_203/store_history_0.mat')
thresh=sio.loadmat('approx_mpc_models_fedsgd_thresh/run_10/store_history_0.mat')
sec=sio.loadmat('approx_mpc_models_fedsgd_sec/run_12/store_history_0.mat')
local0=sio.loadmat('approx_mpc_models_local/run_201/store_history_0.mat')
local1=sio.loadmat('approx_mpc_models_local/run_201/store_history_1.mat')


plt.semilogy(he['total_epochs'][0],he['val_loss'][0],label='FL HE')
plt.semilogy(thresh['total_epochs'][0],thresh['val_loss'][0],label='FL THE')
plt.semilogy(sec['total_epochs'][0],sec['val_loss'][0],label='FL SESH')
plt.semilogy(local0['total_epochs'][0],local0['val_loss'][0],label='Local Min')
plt.semilogy(local1['total_epochs'][0],local1['val_loss'][0],label='Local Max')
plt.xlabel('Epoch')
plt.ylabel('Test Loss')
plt.legend(fontsize=6,loc=(0.7,0.07))


plt.savefig('Val_Loss_19_02.png')
plt.savefig('Val_Loss_19_02.pdf')
plt.show()