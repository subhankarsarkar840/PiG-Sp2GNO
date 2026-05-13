import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.plate_gano.Sp2GNO_frigate_variable_nodes_interpolate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.plate_GANO import gradfree_fun_final as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.plate_GANO.plate_gano_dataset_interpolate import PlateGANODataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Plate_GANO_interpolate')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat'


ntrain = 450
ntest = 50

batch_size = 1
learning_rate = 0.001
epochs = 2000


width = 64

# r = 3
# h = 65
# s = h

k = 20 #[15,20, 25]



dataset = PlateGANODataset(data_path, ntrain, ntest, k, 'Plate_GANO_interpolate')
          #( data_path, ntrain, ntest, k, dataset_name )

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

#====================== data preparation ======================

# coors = dataset.coor          # (M , 2)
# flag_BCxy =  dataset.flag_BC_xy # (M, 1)
# flag_BCy =   dataset.flag_BC_y # (M, 1)
# flag_BC_load =  dataset.flag_BC_load # (M, 1)
params = [dataset.young, dataset.nu]


# x_f_train = coors.float().cuda()
# flag_BCxy_new, flag_BCy_new, flag_BC_load_new , flag_x_f = torch.tensor(flag_BCxy) , torch.tensor(flag_BCy), \
#                                                     torch.tensor(flag_BC_load), torch.ones(coors.shape[0],1)

# x_f_train, flag_BCxy_new, flag_BCy_new, flag_BC_load_new , flag_x_f = extract_sampled_bc_flags(
#     coors, flag_BCxy, flag_BCy, flag_BC_load, sample_step=1, device=device
# )

# plt.figure()
# plt.scatter(coors[np.where(flag_x_f== 1)[0],0].cpu(), coors[np.where(flag_x_f==1)[0],1].cpu(), c='r', s=1)
# plt.savefig(path_image_test61 + 'interior_points_direct.png')
# plt.figure()
# plt.scatter(x_f_train[:,0].cpu(),
#             x_f_train[:,1].cpu(), c='r', s=1)
# plt.savefig(path_image_test61 + 'interior_points_x_f_train.png')

# BC_flags = dataset.BC_flags
# BC_coors = coors[np.where(BC_flags==1)[0],:].float().to(device)

# x_f_train = coors[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:].to(device)

# x_f_interior_all = coors[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:]
# x_f_interior_sampled = x_f_interior_all[::4,:]
# x_f_BC = coors[np.where(flag_BCxy+flag_BCy + flag_BC_load==1)[0],:]

# x_f_train = torch.cat([x_f_interior_sampled, x_f_BC], dim=0).to(device).to(device)

# plt.figure()
# plt.scatter(x_f_BC[:,0].cpu().numpy(), x_f_BC[:,1].cpu().numpy(), c='r', s=1)
# plt.scatter(x_f_interior_sampled[:,0].cpu().numpy(), x_f_interior_sampled[:,1].cpu().numpy(), c='b', s=1)
# plt.savefig(path_image_test61 + 'interior_points.png')
# breakpoint()
# x_f_train = coors #****************************************************

# N_pde= x_f_train.shape[0]

gf = gradfree_fun.gradientfree().cuda()
# p_index = gf.neighbour_index(x_f_train)
# invp_index = gf.inverse_index(x_f_train)


#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 64
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
B = 4
#===================================================================

N = dataset.N



logging.info("================training started ===================")

logging.info(f"dataset_name : Plate GANO")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# optimizer = Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs, ))
lowest_test_loss = float('inf')
# y_normalizer.cuda()

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        physics_loss = 0
        
        optimizer.zero_grad()
        out = model(batch).unsqueeze(0)
        # breakpoint()
        # breakpoint()

        for kk in range(out.shape[0]):

            y_pred = out[kk,...]
            y_dash = batch.y.view(batch_size, -1,2)[kk,...]
            
            y_pred = y_pred.reshape(-1,2) # predited solution for for PDE loss
            y_dash = y_dash.reshape(-1,2) # coordinates for PDE loss

            f_BC = batch.f_bc
            coor = batch.pos

            flag_BCxy = batch.flag_BC_xy
            flag_BCy = batch.flag_BC_y
            flag_BCload = batch.flag_BC_load

            
            # all_u_train =  y_pred[np.where(BC_flags==1)[0], :]   #FOR bc loss predicted*************************
            # all_u_sol =  y_dash[np.where(BC_flags==1)[0], :]     #For BC loss ground truth **********************
            
            # y_pf = y_pred[np.where(BC_flags==0)[0], :].reshape(N_pde,1) # predited solution for for PDE loss
            # x_pf = batch.x[:,np.where(BC_flags==0)[0], :][kk,:].reshape(N_pde,-1) # coordinates for PDE loss
            
            
            physics_loss += gf.loss(y_pred.float(), y_dash.float(), params , coor.squeeze(0).float(), flag_BCxy.cpu(), flag_BCload.cpu(), flag_BCy.cpu())
        
                                                           # (pred, gt, params, coor, flag_BCxy, flag_BC_load, flag_BCy)
 
        batch_loss +=  physics_loss
        
        # for name, param in model.named_parameters():
        #     if param.dtype != torch.float32:
        #         print(f"Parameter {name} has dtype {param.dtype}")

        # for name, tensor in batch.items():  # If using a dictionary of tensors
        #     if tensor.dtype != torch.float32:
        #         print(f"Tensor {name} has dtype {tensor.dtype}")
        
        # break


        
        if (i+1)%B==0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += batch_loss
        
    scheduler.step()
    t2 = default_timer()

    
    ttrain[ep] = train_mse / len(train_loader)
    test_l2_61 = 0.0
    plot_data = []
    if ep % 1 == 0:
        with torch.no_grad():
            for batch in test_loader:
                data={}
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                data['pos'] = batch.pos
                data['flag_BC_xy']= batch.flag_BC_xy.cpu()
                data['flag_BC_y']= batch.flag_BC_y.cpu()
                data['flag_load']= batch.flag_BC_load.cpu()
                # data['BC_flags'] = batch.BC_flags
                data['f_BC'] = batch.f_bc
                plot_data.append(data)

                test_l2_61 += myloss(out.view(batch_size, -1),
                                    batch.y.view(batch_size, -1)).item()
                
        
        
        test_loss[ep] = test_l2_61 / len(test_loader)

        # Save model if test loss improves
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")

        logging.info(f'{ep} time: {t2-t1} train_mse: {train_mse / len(train_loader)} test_mse: {test_l2_61 / len(test_loader)}')
    
    
    if ep % 20 == 0:
        
        indices = random.sample(range(ntest), 4)

        for component_idx, component_name in enumerate(['u', 'v']):
            fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))  # Separate figure for u and v

            for col, ind in enumerate(indices):
                pos = plot_data[ind]['pos'].squeeze(0).cpu()
                X = pos[:, 0].numpy()
                Y = pos[:, 1].numpy()
                out = plot_data[ind]['out'][..., component_idx]
                pred = out.squeeze(0).detach().cpu().numpy()
                truth = plot_data[ind]['y'][..., component_idx].squeeze().detach().cpu().numpy()
                flag_BC_load = plot_data[ind]['flag_load'].numpy()
                error = (truth - pred) ** 2

                # Extract values at BC load points
                u_v_BC_load = truth[np.where(flag_BC_load.flatten() == 1)[0]]
      
                x_BC_load = pos[np.where(flag_BC_load.flatten() == 1)[0], :].numpy()

                # Row 0: Input Load (scatter of positions + load values at BC points)
                ax[0, col].scatter(X, Y, s=0.5, c='grey')
                pic0 = ax[0, col].scatter(x_BC_load[:, 0], x_BC_load[:, 1], c=u_v_BC_load, s=5, cmap='RdBu_r')
                fig.colorbar(pic0, ax=ax[0, col]).ax.tick_params(labelsize=30)
                # ax[0, col].set_title(f"Sample {ind} - Input Load", fontsize=20)
                ax[0, col].set_xticks([])
                ax[0, col].set_yticks([])

                # Row 1: Truth
                pic1 = ax[1, col].scatter(X, Y, c=truth, cmap='RdBu_r')
                fig.colorbar(pic1, ax=ax[1, col]).ax.tick_params(labelsize=30)
                # ax[1, col].set_title("Truth", fontsize=20)
                ax[1, col].set_xticks([])
                ax[1, col].set_yticks([])

                # Row 2: Prediction
                pic2 = ax[2, col].scatter(X, Y, c=pred, cmap='RdBu_r')
                fig.colorbar(pic2, ax=ax[2, col]).ax.tick_params(labelsize=30)
                # ax[2, col].set_title("Prediction", fontsize=20)
                ax[2, col].set_xticks([])
                ax[2, col].set_yticks([])

                # Row 3: Error
                pic3 = ax[3, col].scatter(X, Y, c=error, cmap='RdBu_r')
                fig.colorbar(pic3, ax=ax[3, col]).ax.tick_params(labelsize=30)
                # ax[3, col].set_title("Error", fontsize=20)
                ax[3, col].set_xticks([])
                ax[3, col].set_yticks([])

            row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
            for row, title in enumerate(row_titles):
                ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)
                    
            testloss = test_l2_61 / len(test_loader)

            # Save figure for u or v component
            plt.tight_layout()
            plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}_{component_name}.pdf', dpi=300)
            plt.close()

    


""" For saving the trained model and prediction data """
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
# torch.save(model, 'model/model_phy_cwno_poissons1')
scipy.io.savemat(os.path.join(path_predictions,'prediction_pinn_wno_poissons1.mat'), mdict={'pred': pred})

scipy.io.savemat(os.path.join(path_predictions, 'train_loss_poissons1.mat'), mdict={'train_loss': train_loss})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_poissons1.mat'), mdict= {'test_loss': test_loss})

