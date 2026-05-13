import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.plate_pidcon.Sp2GNO_frigate_batched_encoder import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.plate_pidcon import gradfree_fun_final as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.plate_pidcon.plate_dataset import PlateDataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Plate_pidcon_batched')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-DCON/plate_dis_high/plane_dis_high.mat'

ntrain = 800
ntest = 200

batch_size = 16
learning_rate = 0.001
epochs = 1200


width = 64

# r = 3
# h = 65
# s = h

k = 20



dataset = PlateDataset(data_path, ntrain, ntest, k, 'Plate_pidcon')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

#====================== data preparation ======================

coors = dataset.coors          # (M , 2)
flag_BCxy =  dataset.flag_BCxy # (M, 1)
flag_BCy =   dataset.flag_BCy # (M, 1)
flag_BC_load =  dataset.flag_load # (M, 1)
params = [dataset.youngs, dataset.nu]


x_f_train = coors.float().cuda()
flag_BCxy, flag_BCy, flag_BC_load , flag_x_f = torch.tensor(flag_BCxy) , torch.tensor(flag_BCy), \
                                                    torch.tensor(flag_BC_load), torch.ones(coors.shape[0],1)


N_pde= x_f_train.shape[0]

# Initialize gradient-free loss function (batched version)
gf = gradfree_fun.gradientfree(x_f_train)


#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
#===================================================================

N = dataset.N



logging.info("================training started ===================")

logging.info(f"dataset_name : Plate_pidcon_batched")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs, ))
lowest_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0

    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass - batched model output
        out = model(batch)
        
        # Get predictions and ground truth (batched)
        y_pred = out
        y_dash = batch.y
        
        # Compute batched physics loss (no for loop needed)
        physics_loss = gf.loss(y_pred.float(), y_dash.float(), params, x_f_train.float(), 
                               flag_BCxy, flag_BC_load, flag_BCy)
        
        # Backward pass and optimization
        physics_loss.backward()
        optimizer.step()

        train_mse += physics_loss.item()
        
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
                data['f_BC'] = batch.f_BC
                plot_data.append(data)

                test_l2_61 += myloss(out.view(1, -1),
                                    batch.y.view(1, -1)).item()
                
        
        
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
        X, Y = dataset.coors[:, 0].detach().cpu().numpy(), dataset.coors[:, 1].detach().cpu().numpy()


        for col, ind in enumerate(indices):
            
            # Get the prediction and ground truth data
            
            out = plot_data[ind]['out']
            f_bc = plot_data[ind]['f_BC'].cpu().numpy()


            pred = out.squeeze(0).detach().cpu().numpy()

            truth = plot_data[ind]['y'].squeeze().detach().cpu().numpy()
            
            x_BC = coors[np.where(flag_BCxy+flag_BCy + flag_BC_load==1)[0],:].float().cpu().numpy()
            u_v_BC =  truth[np.where(flag_BCxy+ flag_BCy + flag_BC_load==1)[0],:]
            error = (truth - pred) ** 2
            
            input = plot_data[ind]['x'].detach().cpu().numpy()


            # Determine color limits based on the truth data
            vmin, vmax = truth.min(), truth.max()
            
            # plot input coords
            pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')
            pic01=ax[0, col].scatter(x_BC[:,0],x_BC[:,1], c = u_v_BC[...,0], s=5,cmap='RdBu_r')
            cbar0 = fig.colorbar(pic01, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=20)
            

            # Plot prediction
            triang = matplotlib.tri.Triangulation(X, Y)
            

            # Mask 1: Remove bad triangles (flat ones)
                    
            flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()

            # Mask 2: Remove triangles inside the circular hole
            
            center_x, center_y = np.mean(X), np.mean(Y)  # Approximate center
            radius = 3.02  # Adjust this based on your shape
            circle_mask = np.array([
                np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
                for tri in triang.triangles
            ])

            # Combine masks using logical OR (union)
            final_mask = flat_mask | circle_mask
            


            triang.set_mask(final_mask)

            # Plot truth using triangulation
            pic1 = ax[1, col].tripcolor(triang, truth[...,0], cmap='RdBu_r', shading='gouraud')
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=30)

            # Plot prediction using triangulation
            pic2 = ax[2, col].tripcolor(triang, pred[...,0], cmap='RdBu_r', shading='gouraud')
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=30)

            # Plot error using triangulation
            pic3 = ax[3, col].tripcolor(triang, error[...,0], cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=30)

            ax[1, col].set_xticks([])
            ax[1, col].set_yticks([])
            ax[2, col].set_xticks([])
            ax[2, col].set_yticks([])
            ax[3, col].set_xticks([])
            ax[3, col].set_yticks([])

        # Set row-wise titles
        row_titles = ['Input', 'Ground Truth', 'Prediction' , 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        # Adjust layout and save the figure
        plt.tight_layout()
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
    


""" For saving the trained model and prediction data """
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions,'prediction_plate_batched.mat'), mdict={'pred': pred})

scipy.io.savemat(os.path.join(path_predictions, 'train_loss_plate_batched.mat'), mdict={'train_loss': train_loss})
scipy.io.savemat(os.path.join(path_predictions, 'test_loss_plate_batched.mat'), mdict= {'test_loss': test_loss})
