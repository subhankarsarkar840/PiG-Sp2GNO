import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.darcy_pentagon.Sp2GNO_frigate_variable_nodes_interpolate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Darcy_pentagon import gradfree_fun_final as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.Darcy_pentagon.darcy_penta_dataset_non_padded_interpolate import DarcyPentagonDataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Darcy_pentagon')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Darcy/Darcy_DG.mat'

# ntrain = 800
# ntest = 200

ntrain = 450
ntest = 50

batch_size = 1
learning_rate = 0.001
epochs = 1200


# width = 64

# r = 3
# h = 65
# s = h

k = 15



dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, 'Darcy_pentagon')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

#====================== data preparation ======================


# BC_flags = dataset.BC_flags
# BC_coors = coors[np.where(BC_flags==1)[0],:].float().to(device)

# x_f_train = coors[np.where(BC_flags==0)[0],:].to(device)  #****************************************************
# N_pde= x_f_train.shape[0]
# coors = dataset.coor
# x_f_train = coors.float().cuda()
# N_pde= x_f_train.shape[0]
gf = gradfree_fun.gradientfree().cuda()
# p_index = gf.neighbour_index(x_f_train)
# invp_index = gf.inverse_index(x_f_train)


#====================== optimizable parameters======================
num_wavelet_layers = 4
width = 64
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65
B = 16
#===================================================================

N = dataset.N



logging.info("================training started ===================")

logging.info(f"dataset_name : Darcy Pentagon Interpolate")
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
        # breakpoint()

        batch = Data(**batch)
        batch = batch.to(device)
        physics_loss = 0
        
        optimizer.zero_grad()
        out = model(batch).unsqueeze(0)
        
        # BC_flags = batch.BC_flags.cpu().numpy()

        for kk in range(out.shape[0]):
            

            y_pred = out[kk,...]
            # pde_idx = batch.pde_idx_orig 
            # bc_idx = batch.bc_idx_orig
            BC_flags = batch.BC_flags[kk, ...].cpu().numpy()
            max_num_nodes = dataset.max_num_nodes
            # num_pde = pde_idx.size(1)
            # num_bc = bc_idx.size(1)
            # max_bc_nodes = dataset.max_bc_nodes
            # max_pde_nodes = dataset.max_pde_nodes
            x_f_train = batch.pos[kk,...].float()




            y_dash = batch.y.view(batch_size, -1,1)[kk,...]
            # breakpoint()
            # y_pred = torch.cat((
            #     y_pred[pde_idx,:].squeeze(0), 
            #     torch.zeros((max_pde_nodes - num_pde, 1), device=y_pred.device), 
            #     y_pred[bc_idx,:].squeeze(0), 
            #     torch.zeros(( max_bc_nodes - num_bc , 1), device=y_pred.device)
            # ), dim=0)
            
            # x_f_train = batch.x[kk,...]
            # # breakpoint()

            # x_f_train = torch.cat((
            #     x_f_train[pde_idx,:].squeeze(0), 
            #     torch.zeros((max_pde_nodes - num_pde, 2), device=x_f_train.device), 
            #     x_f_train[bc_idx,:].squeeze(0), 
            #     torch.zeros(( max_bc_nodes - num_bc , 2), device=x_f_train.device)
            # ), dim=0)
            
            # breakpoint()

            
            # all_u_train =  y_pred[np.where(BC_flags==1)[0], :]   #FOR bc loss predicted*************************
            # all_u_sol =  y_dash[np.where(BC_flags==1)[0], :]     #For BC loss ground truth **********************
            
            # y_pf = y_pred[np.where(BC_flags==0)[0], :].reshape(N_pde,1) # predited solution for for PDE loss
            # x_pf = batch.x[:,np.where(BC_flags==0)[0], :][kk,:].reshape(N_pde,-1) # coordinates for PDE loss
            
            physics_loss += gf.loss(y_pred.float(),y_dash.float(),x_f_train.float(), BC_flags)
        
        
        l2 = physics_loss
        batch_loss += l2
        
        if (i+1)%B==0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

        train_mse += l2.item()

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
                #==============padding==========
                # pde_idx = batch.pde_idx_orig 
                # bc_idx = batch.bc_idx_orig
                # num_pde = pde_idx.size(1)
                # num_bc = bc_idx.size(1)
                # out = torch.cat((
                # out[pde_idx,:].squeeze(0), 
                # torch.zeros((max_pde_nodes - num_pde, 1), device=out.device), 
                # out[bc_idx,:].squeeze(0), 
                # torch.zeros(( max_bc_nodes - num_bc , 1), device= out.device)
                # ), dim=0)
                #=======padding====================
                data['pos'] = batch.pos
                data['y'] = batch.y
                data['out'] = out
                data['BC_flags'] = batch.BC_flags
                data['f_bc'] = batch.f_bc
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
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))



        for col, ind in enumerate(indices):

            coors = plot_data[ind]['pos'].cpu().squeeze(0)
            # max_num_nodes = BC_flags.shape[0]
            # coors = F.pad(coors, (0, 0, 0, max_num_nodes- coors.shape[0]))
            X, Y = coors[:, 0].detach().cpu().numpy(), coors[:, 1].detach().cpu().numpy()
            
            # Get the prediction and ground truth data
            
            out = plot_data[ind]['out']
            # BC_flags = plot_data[ind]['BC_flags'].cpu().numpy()
            f_bc = plot_data[ind]['f_bc'][...,2].cpu().numpy()
            BC_flags = plot_data[ind]['BC_flags'][0].cpu().numpy()

            
            x_BC = coors[np.where(BC_flags==1)[0],:].float().cpu().numpy()
            len_BC = x_BC.shape[0]

            pred = out.view(batch_size, -1).squeeze(0).detach().cpu().numpy()
            truth = plot_data[ind]['y'].squeeze().detach().cpu().numpy()
            error = (truth - pred) ** 2
            
            # input = plot_data[ind]['x'].detach().cpu().numpy()


            # Determine color limits based on the truth data
            vmin, vmax = truth.min(), truth.max()
            
            # plot input coords
            pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')

            pic01=ax[0, col].scatter(x_BC[:,0],x_BC[:,1], c= f_bc[:,:len_BC], s=2,cmap='RdBu_r')
            cbar0 = fig.colorbar(pic01, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=30)
            

            # Plot prediction
            triang = matplotlib.tri.Triangulation(X, Y)
            

            # Mask 1: Remove bad triangles (flat ones)
                    
            flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()

            # Mask 2: Remove triangles inside the circular hole
            
            # center_x, center_y = np.mean(X), np.mean(Y)  # Approximate center
            # radius = 1.01  # Adjust this based on your shape
            # circle_mask = np.array([
            #     np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
            #     for tri in triang.triangles
            # ])

            # Combine masks using logical OR (union)
            # final_mask = flat_mask | circle_mask
            final_mask = flat_mask
            


            triang.set_mask(final_mask)

            # Plot truth using triangulation
            pic1 = ax[1, col].tripcolor(triang, truth, cmap='RdBu_r', shading='gouraud')
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=30)

            # Plot prediction using triangulation
            pic2 = ax[2, col].tripcolor(triang, pred, cmap='RdBu_r', shading='gouraud')
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=30)

            # Plot error using triangulation
            pic3 = ax[3, col].tripcolor(triang, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=30)
            # cbar2.set_label('Prediction Error', fontsize=14, fontweight='bold')
            # ax[2, col].set_title('Prediction Error', fontsize=14, fontweight='bold')
            ax[0, col].set_xticks([])
            ax[0, col].set_yticks([])
            ax[1, col].set_xticks([])
            ax[1, col].set_yticks([])
            ax[2, col].set_xticks([])
            ax[2, col].set_yticks([])
            ax[3, col].set_xticks([])
            ax[3, col].set_yticks([])

        # Set column-wise titles
        for col, ind in enumerate(indices):
            pass
            # ax[0, col].set_title(f'Test Example: {col}', fontsize=20, fontweight='bold')

        # Set row-wise titles
        row_titles = ['Input', 'Ground Truth', 'Prediction' , 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        # Set overall title
        # plt.suptitle(f'Darcy Flow Predictions at Epoch {ep}', fontsize=16, fontweight='bold')

        # Adjust layout and save the figure
        plt.tight_layout()
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
    


""" For saving the trained model and prediction data """


path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
# torch.save(model, 'model/model_phy_cwno_poissons1')
scipy.io.savemat(os.path.join(path_predictions,'prediction_pinn_wno_poissons1.mat'), mdict={'pred': pred})

scipy.io.savemat(os.path.join(path_predictions, 'train_loss_poissons1.mat'), mdict={'train_loss': train_loss})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_poissons1.mat'), mdict= {'test_loss': test_loss})

