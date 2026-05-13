"""
Batched physics-informed training script for Plate GANO with interpolation.
Uses:
- PlateGANODatasetInterpolateBatched (batched dataset with interpolation)
- GraphFNOInterpolateBatched (batched model with interpolation encoding)
- gradfree_fun_final_batched (batched gradient-free physics loss)
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.plate_gano.Sp2GNO_frigate_variable_nodes_interpolate_batched import GraphFNOInterpolateBatched
from timeit import default_timer
from utils.utilities3 import *
from utils.plate_GANO import gradfree_fun_final_batched as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.plate_GANO.plate_gano_dataset_interpolate_batched import PlateGANODatasetInterpolateBatched, collate_batch_plate_gano_interpolate
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Plate_GANO_interpolate_batched')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat'

ntrain = 450
ntest = 50

batch_size = 4 # Batched processing
learning_rate = 0.001
epochs = 2000

width = 64
k = 20  # KNN for graph construction

# Load batched interpolate dataset
dataset = PlateGANODatasetInterpolateBatched(data_path, ntrain, ntest, k, 'Plate_GANO_interpolate_batched')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

# Use batched collate function
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch_plate_gano_interpolate)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch_plate_gano_interpolate)

params = [dataset.young, dataset.nu]

# Initialize batched gradient-free physics loss
gf = gradfree_fun.gradientfree_batched().cuda()

# Model hyperparameters
num_wavelet_layers = 6
width = 64
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65

N = dataset.N

logging.info("================training started ===================")
logging.info(f"dataset_name : Plate GANO Interpolate Batched")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")
logging.info(f"batch_size: {batch_size}")

model = GraphFNOInterpolateBatched(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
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
        out = model(batch)  # (B, N, 2)
        
        y_pred = out
        y_dash = batch.y
        
        coor = batch.pos.float()
        flag_BCxy = batch.flag_BC_xy
        flag_BCy = batch.flag_BC_y
        flag_BCload = batch.flag_BC_load
        valid_mask = batch.valid_mask
        pde_mask = batch.pde_mask
        
        # Compute batched physics loss
        physics_loss = gf.loss(
            y_pred.float(), 
            y_dash.float(), 
            params, 
            coor, 
            flag_BCxy, 
            flag_BCload, 
            flag_BCy,
            valid_mask,
            pde_mask
        )
        
        physics_loss.backward()
        optimizer.step()
        
        train_mse += physics_loss.item()
        
    scheduler.step()
    t2 = default_timer()
    
    ttrain[ep] = train_mse / len(train_loader)
    test_l2_61 = 0.0
    plot_data = []
    
    if ep % 1 == 0:
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                data = {}
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                
                valid_mask = batch.valid_mask
                
                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                data['pos'] = batch.pos
                data['flag_BC_xy'] = batch.flag_BC_xy.cpu()
                data['flag_BC_y'] = batch.flag_BC_y.cpu()
                data['flag_load'] = batch.flag_BC_load.cpu()
                data['valid_mask'] = valid_mask.cpu()
                data['f_BC'] = batch.f_bc
                plot_data.append(data)
                
                # Compute loss only on valid nodes
                out_valid = out * valid_mask.unsqueeze(-1)
                y_valid = batch.y * valid_mask.unsqueeze(-1)
                
                test_l2_61 += myloss(out_valid.view(1, -1), y_valid.view(1, -1)).item()
        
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
        
        logging.info(f'{ep} time: {t2-t1:.2f}s train_mse: {train_mse / len(train_loader):.6f} test_mse: {test_l2_61 / len(test_loader):.6f}')
    
    if ep % 20 == 0:
        indices = random.sample(range(min(ntest, len(plot_data))), min(4, len(plot_data)))
        
        for component_idx, component_name in enumerate(['u', 'v']):
            fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
            
            for col, ind in enumerate(indices):
                pos = plot_data[ind]['pos'].squeeze(0).cpu()
                valid_mask = plot_data[ind]['valid_mask'].squeeze(0).cpu().numpy()
                valid_idx = np.where(valid_mask == 1)[0]
                
                X = pos[valid_idx, 0].numpy()
                Y = pos[valid_idx, 1].numpy()
                out = plot_data[ind]['out'][0, valid_idx, component_idx]
                pred = out.detach().cpu().numpy()
                truth = plot_data[ind]['y'][0, valid_idx, component_idx].detach().cpu().numpy()
                flag_BC_load = plot_data[ind]['flag_load'][0, valid_idx].numpy()
                error = (truth - pred) ** 2
                
                # Extract values at BC load points
                load_mask = flag_BC_load == 1
                u_v_BC_load = truth[load_mask]
                x_BC_load = np.column_stack([X[load_mask], Y[load_mask]])
                
                # Row 0: Input Load
                ax[0, col].scatter(X, Y, s=0.5, c='grey')
                if len(x_BC_load) > 0:
                    pic0 = ax[0, col].scatter(x_BC_load[:, 0], x_BC_load[:, 1], c=u_v_BC_load, s=5, cmap='RdBu_r')
                    fig.colorbar(pic0, ax=ax[0, col]).ax.tick_params(labelsize=30)
                ax[0, col].set_xticks([])
                ax[0, col].set_yticks([])
                
                # Row 1: Truth
                pic1 = ax[1, col].scatter(X, Y, c=truth, cmap='RdBu_r')
                fig.colorbar(pic1, ax=ax[1, col]).ax.tick_params(labelsize=30)
                ax[1, col].set_xticks([])
                ax[1, col].set_yticks([])
                
                # Row 2: Prediction
                pic2 = ax[2, col].scatter(X, Y, c=pred, cmap='RdBu_r')
                fig.colorbar(pic2, ax=ax[2, col]).ax.tick_params(labelsize=30)
                ax[2, col].set_xticks([])
                ax[2, col].set_yticks([])
                
                # Row 3: Error
                pic3 = ax[3, col].scatter(X, Y, c=error, cmap='RdBu_r')
                fig.colorbar(pic3, ax=ax[3, col]).ax.tick_params(labelsize=30)
                ax[3, col].set_xticks([])
                ax[3, col].set_yticks([])
            
            row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
            for row, title in enumerate(row_titles):
                ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)
            
            testloss = test_l2_61 / len(test_loader)
            
            plt.tight_layout()
            plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}_{component_name}.pdf', dpi=300)
            plt.close()


""" For saving the trained model and prediction data """
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions, 'prediction_pinn_wno_poissons1.mat'), mdict={'pred': pred})
scipy.io.savemat(os.path.join(path_predictions, 'train_loss_poissons1.mat'), mdict={'train_loss': train_loss})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_poissons1.mat'), mdict={'test_loss': test_loss})
