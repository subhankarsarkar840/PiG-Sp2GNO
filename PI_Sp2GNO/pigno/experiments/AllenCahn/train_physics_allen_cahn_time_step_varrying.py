import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.Allen_Cahn.Sp2GNO_frigate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Allen_Cahn.AllenCahn_dataset_time_step_varrying import AllenCahnDataset
from utils.Allen_Cahn import  gradfree_fun
from utils.logging_utils import *
from utils.utilities import *
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

def Darcy_imshow(Data, vertexCoords, axes, cmap='viridis', vmin=None, vmax=None, title=None):
    x = vertexCoords[:, 0]
    y = vertexCoords[:, 1]
    z = Data.flatten()  # Flatten the 2D array to a 1D array
    im = axes.tripcolor(x, y, z, cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')
    return im

def model_predict(model_ , batch, T_out=10, device= 'cuda:0'):

    xx = batch['x'].squeeze(-1).to(device)
    batch.x = xx
    yy = batch['y'].to(device)   

    for t in range(0, T_out, step):
        y = yy[..., t:t + step]
        im = model_(batch)
        if t == 0:
            pred = im
        else:
            pred = torch.cat((pred, im), -1)

        xx = torch.cat((xx[..., step:], im), dim=-1)

        batch.x = xx
    return pred

torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('AllenCahn')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

# data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-WNO/Allen_Cahn/Allen_Cahn_pde_65_65_1000(5).mat'
# data_path = '../../../../raw_data/PI-WNO/Allen_Cahn/Allen_Cahn_pde_65_65_1000_chatgpt_params(1).mat'
data_path = '../../../../raw_data/PI-WNO/Allen_Cahn/data/Allen_Cahn_T=1_N=50_Dt=0.0200_eps=0.01_S=850.mat'
# data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-WNO/Allen_Cahn/Allen_Cahn_pde_65_65_1000_chatgpt_params(1).mat'

ntrain = 800
ntest = 50

batch_size = 12
learning_rate = 0.0001
epochs = 1000



h = 65
s = h
r = 1
T_in = 10

T = 10
T_test = 20
T_out = T_test
step = 1
S = 65

k = 18
normalized = False


dataset = AllenCahnDataset(data_path, ntrain, ntest, k, 'AllenCahn', normalized = normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)
S = 65

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

lb = np.array([0, 0])
ub = np.array([1, 1])
N_f = S
xt1=lb[0] + (ub[0]-lb[0])*np.linspace(0,1,N_f)
yt1=lb[1] + (ub[1]-lb[1])*np.linspace(0,1,N_f)
Xt1, Yt1 = np.meshgrid(xt1,yt1)
X_f_train = np.hstack([Xt1.reshape(N_f*N_f,1),Yt1.reshape(N_f*N_f,1)])
x_f_train = torch.tensor(X_f_train,dtype=torch.float).to(device)

gf = gradfree_fun.gradientfree(x_f_train).cuda()



#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 32 # 32
num_of_frequency_to_learn = 32 # 32
step_size = 100
gamma = 0.65
# B = 6
#===================================================================

N = s**2



logging.info("================training started ===================")

logging.info(f"dataset_name : Allen Cahn")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# optimizer = Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
lowest_test_loss = float('inf')

#======================================Tunable hyperparameter====================================================
T_ep_list = [10]*25+[20]*25+[30]*(epochs-50)
#================================================================================================================

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    # train_l2 = 0
    # train_dl = 0
    # train_pl = 0

    train_mse = 0.0
    batch_loss = 0.0
    T_ep = T_ep_list[ep]
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        physics_loss = 0
        data_loss = 0

        xx = batch['x'].squeeze(-1).to(device)
        yy = batch['y'].to(device)
        batch.x = xx
         
        for t in range(0, T_ep, step):

            y = yy[..., t:t + step]  # t:t+step, retains the third dimension, butt only t don't,
            im = model(batch)
            # data_loss += F.mse_loss(im, y, reduction = 'sum') 
            
            if t == 0: 
                pred = im
            else:
                pred = torch.cat((pred, im), -1)


            xx = torch.cat((xx[..., step:], im), dim=-1)

            batch.x = xx
            
            curr_batch_size = im.shape[0]
            y_pred_batch = im.view(curr_batch_size, s, s)
            y_dash_batch = y.view(curr_batch_size, s, s)

            tp_u = y_pred_batch[:, 0, :].unsqueeze(-1)
            bt_u = y_pred_batch[:, -1, :].unsqueeze(-1)
            lt_u = y_pred_batch[:, :, 0].unsqueeze(-1)
            rt_u = y_pred_batch[:, :, -1].unsqueeze(-1)
            all_u_train = torch.cat([tp_u, bt_u, lt_u, rt_u], dim=1)

            tp_usol = y_dash_batch[:, 0, :].unsqueeze(-1)
            bt_usol = y_dash_batch[:, -1, :].unsqueeze(-1)
            lt_usol = y_dash_batch[:, :, 0].unsqueeze(-1)
            rt_usol = y_dash_batch[:, :, -1].unsqueeze(-1)
            all_u_sol = torch.cat([tp_usol, bt_usol, lt_usol, rt_usol], dim=1)

            y_pf = im.reshape(curr_batch_size, N, 1)
            x_pf = xx.view(curr_batch_size, s, s, T_in)[:, :, :, -2].reshape(curr_batch_size, N, 1)

            physics_loss += gf.loss(all_u_train, all_u_sol, x_pf, x_f_train, y_pf)

        l2 = physics_loss
        batch_loss += l2
        
        batch_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        batch_loss = 0.0

        train_mse += l2.item()
        
    scheduler.step()
    model.eval()
    test_l2_step = 0
    test_l2_full = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = Data(**batch)
            batch = batch.to(device)

            xx = batch['x'].squeeze(-1).to(device)
            yy = batch['y'].to(device)   
            batch.x = xx
        
            for t in range(0, T_ep, step):
                y = yy[..., t:t + step]
                im = model(batch)
        
                if t == 0:
                    pred = im
                else:
                    pred = torch.cat((pred, im), -1)
        
                xx = torch.cat((xx[..., step:], im), dim=-1)

                batch.x = xx
                
            # test_l2_step += loss.item()

            test_l2_full += (torch.norm(pred - yy[..., :T_ep].flatten(1, 2), p=2) / torch.norm(yy[..., :T_ep].flatten(1, 2), p=2)).item()
            
            
    # train_l2 /= (ntrain*T)
    # train_dl /= (ntrain*T)
    # train_pl /= (ntrain*T)
    
    # test_l2_step /= (ntest*T)
    # test_l2_full /= (ntest*T)
    # train_loss[ep] = train_l2

    current_test_loss = test_loss[ep]
    model_save_path = os.path.join(log_folder, "model.pt")
    torch.save(model.state_dict(), model_save_path)
    print(f'model saved...at epoch {ep}')


    # test_loss[ep] = test_l2_full / len(test_loader)

    # # Save model if test loss improves
    # current_test_loss = test_loss[ep]

    # if current_test_loss < lowest_test_loss:
    #     print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
    #     lowest_test_loss = current_test_loss
    #     model_save_path = os.path.join(log_folder, "model.pt")
    #     torch.save(model.state_dict(), model_save_path)
    # else:
    #     print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")
    
    t2 = default_timer()
    # print('Epoch %d - Time %0.4f - Train %0.4f - PDE %0.4f - data %0.4f - Test %0.4f' 
    #       % (ep, t2-t1, train_l2, train_pl, train_dl, test_l2_step))  

    logging.info(f'{ep} time: {t2-t1} train_mse: {train_mse / len(train_loader)} test_mse: {test_l2_full / len(test_loader)}')
    
    
    if ep%1==0:
        
        # xx ,  yy  = test_loader.dataset[0]
        batch = test_loader.dataset[0]
        batch = Data(**batch).to(device)


        for key in batch.keys():
            value = getattr(batch, key)
            if isinstance(value, torch.Tensor):
                setattr(batch, key, value.unsqueeze(0).to(device))
            else:
                # setattr(batch, key, value[None, ...] if hasattr(value, "__getitem__") else [value])
                setattr(batch, key, torch.tensor(value).unsqueeze(0).to(device))


        # breakpoint()
        xx = batch['x'].squeeze(0).squeeze(-1)
        yy = batch['y']
        xx = xx.detach().cpu()
        truth = yy.detach().flatten(1,2).cpu()
        # breakpoint()
        approx = model_predict(model , batch, T_ep).reshape(-1, T_ep).detach().cpu()
        print("truth.shape", truth.shape)
        print("approx.shape", approx.shape)

        mesh_coordinates = dataset.pos
        _min = torch.min(truth)
        _max = torch.max(truth)

        # Number of columns including the new scatter plot for the initial condition
        num_t_plot = len(range(0, T_ep, 2))
        fig, ax = plt.subplots(3, num_t_plot + 1, figsize=(6 * (num_t_plot + 1), 15))

        row_titles = ["Ground Truth", "Prediction", "Error"]
        column_titles = ["Initial Condition"]+[f"Time Step: {t+1}" for t in range(0, T_ep, 2)]
        

        # Plot the initial condition as a scatter plot

        mesh_coordinates = dataset.pos
        
        sc_init_cond_1 = ax[0, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], c=xx[..., 0], cmap='viridis', s= 15)
        # ax[0, 0].set_ylabel("Initial Condition", fontsize=30, fontname='serif')
        fig.colorbar(sc_init_cond_1, ax=ax[0, 0], fraction=0.046, pad=0.04)

        # Plot the initial condition heatmap in the second column
        sc_init_cond_2 = ax[1, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], c=xx[..., 0], cmap='viridis', s=15)

        # ax[1, 0].set_ylabel("Initial Condition", fontsize=30, fontname='serif')
        fig.colorbar(sc_init_cond_2, ax=ax[1, 0], fraction=0.046, pad=0.04)

        # Loop over each time step for ground truth, prediction, and error
        for i, t in enumerate(range(0, T_ep, 2)):
            # Ground Truth
            im_train_truth = Darcy_imshow(truth[..., t], dataset.pos, ax[0, i + 1], 
                                        cmap='viridis', vmin=_min, vmax=_max, title=f'Ground Truth at Time: {t+1}')
            cbar1 = fig.colorbar(im_train_truth, ax=ax[0, i + 1], fraction=0.046, pad=0.04)
            cbar1.ax.tick_params(labelsize=20)
            
            # Prediction
            im_train_approx = Darcy_imshow(approx[..., t], dataset.pos, ax[1, i + 1], 
                                        cmap='viridis', vmin=_min, vmax=_max, title=f'Prediction at Time: {t+1}')
            cbar2 = fig.colorbar(im_train_approx, ax=ax[1, i + 1], fraction=0.046, pad=0.04)
            cbar2.ax.tick_params(labelsize=20)
            
            # Error
            im_train_error = Darcy_imshow((approx[..., t] - truth[..., t]) ** 2, mesh_coordinates, ax[2, i + 1],
                                        cmap='viridis', title=f"Error at Time: {t+1}")
            cbar3 = fig.colorbar(im_train_error, ax=ax[2, i + 1], fraction=0.046, pad=0.04)
            cbar3.ax.tick_params(labelsize=20)
            
            for axes in ax[:, i]:
                axes.set_xticks([])  # Remove x-axis ticks
                axes.set_yticks([])  # Remove y-axis ticks
                axes.spines['top'].set_visible(False)
                axes.spines['right'].set_visible(False)
                axes.spines['bottom'].set_visible(False)
                axes.spines['left'].set_visible(False)
                
            for axes in ax[:, 5]:    
                axes.set_xticks([])  # Remove x-axis ticks
                axes.set_yticks([])  # Remove y-axis ticks
                axes.spines['top'].set_visible(False)
                axes.spines['right'].set_visible(False)
                axes.spines['bottom'].set_visible(False)
                axes.spines['left'].set_visible(False)

        # Set row titles
        for i, ax_row in enumerate(ax[:, 1]):
            ax_row.set_ylabel(row_titles[i], fontsize=30, fontname='serif')

        # Set column titles
        for i, ax_col in enumerate(ax[0, :]):
            ax_col.set_title(column_titles[i], fontsize=30, fontname='serif')

        # Adjust layout to avoid overlapping
        plt.tight_layout(rect=[0, 0, 1, 1])

        plt.savefig(path_image_test61 + f"navier_stokes_test_loss_{test_l2_full/ntest}.pdf")
        plt.close()
    


""" For saving the trained model and prediction data """

# torch.save(model, 'model/model_phy_cwno_poissons1')
scipy.io.savemat('pred/prediction_pinn_wno_poissons1.mat', mdict={'pred': pred.cpu().numpy()})

scipy.io.savemat('epoch_loss/train_loss_poissons1.mat', mdict={'train_loss': train_loss.cpu().numpy()})
scipy.io.savemat('epoch_loss/pred_loss_poissons1.mat', mdict= {'test_loss': test_loss.cpu().numpy()})

