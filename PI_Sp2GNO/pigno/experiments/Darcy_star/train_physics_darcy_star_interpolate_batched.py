"""
Batched training script for Darcy star problem with interpolation-based input encoding.
This script supports batch_size > 1 for faster training.

The interpolate variant uses boundary condition values interpolated to all interior nodes
as the input feature, combined with node coordinates.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.darcy_star.Sp2GNO_frigate_interpolate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Darcy_star import gradfree_fun_batched as gradfree_fun
from utils.logging_utils import *
from utils.utilities import *
from utils.Darcy_star.darcy_star_dataset_interpolate_batched import (
    DarcyStarDatasetInterpolateBatched as DarcyStarDataset,
    collate_batch_interpolate
)
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

# Create log folder
log_folder, path_model, path_image_test = create_log_folder('Darcy_star_interpolate_batched')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== Model configurations =====================

data_path = '../../../../raw_data/PI-DCON/Darcy_star/Darcy_star.mat'

ntrain = 800
ntest = 200

batch_size = 8  # Batched training
learning_rate = 0.001
epochs = 1500

k = 20  # KNN neighbors for graph construction

# ===================== Load dataset =====================

dataset = DarcyStarDataset(data_path, ntrain, ntest, k, 'Darcy_star_interpolate_batched')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain + ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

# Create data loaders with custom collate function
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch_interpolate)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch_interpolate)

# ===================== Data preparation =====================

coors = dataset.coor  # (N, 2)
BC_flags = dataset.BC_flags  # (N, 1) or (N,)

# Initialize gradient-free class for batched physics loss
gf = gradfree_fun.gradientfree(coors, BC_flags, nr=12, radius=0.0625)

# ===================== Model parameters =====================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65

N = dataset.N

# ===================== Training setup =====================

logging.info("================training started ===================")
logging.info(f"dataset_name : Darcy_star_interpolate_batched")
logging.info(f"batch_size : {batch_size}")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs,))
lowest_test_loss = float('inf')


# ===================== Training loop =====================

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0

    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        out = model(batch)  # (B, N, 1)
        
        # Get batch size and reshape ground truth
        B = out.shape[0]
        y_pred = out  # (B, N, 1)
        y_dash = batch.y.unsqueeze(-1) if batch.y.dim() == 2 else batch.y  # (B, N, 1)
        
        # Compute physics loss using batched gradient-free method
        physics_loss = gf.loss(y_pred.float(), y_dash.float(), coors.cuda(), BC_flags)
        
        physics_loss.backward()
        optimizer.step()

        train_mse += physics_loss.item()

    scheduler.step()
    t2 = default_timer()

    ttrain[ep] = train_mse / len(train_loader)
    
    # Evaluation
    if ep % 1 == 0:
        test_l2 = 0.0
        plot_data = []
        
        with torch.no_grad():
            for batch in test_loader:
                data = {}
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                
                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                data['f_bc'] = batch.f_bc
                data['BC_flags'] = batch.BC_flags
                plot_data.append(data)

                test_l2 += myloss(out.view(1, -1), batch.y.view(1, -1)).item()

        test_loss[ep] = test_l2 / len(test_loader)

        # Save model if test loss improves
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")

        logging.info(f'{ep} time: {t2-t1:.2f}s train_mse: {train_mse / len(train_loader):.6f} test_mse: {test_l2 / len(test_loader):.6f}')

    # Plotting
    if ep % 20 == 0:
        indices = random.sample(range(min(len(plot_data), ntest)), min(4, len(plot_data)))
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
        X, Y = dataset.coor[:, 0].detach().cpu().numpy(), dataset.coor[:, 1].detach().cpu().numpy()

        for col, ind in enumerate(indices):
            out = plot_data[ind]['out']
            f_bc = plot_data[ind]['f_bc'][..., 2].cpu().numpy()

            pred = out.squeeze().detach().cpu().numpy()
            truth = plot_data[ind]['y'].squeeze().detach().cpu().numpy()

            # Get boundary coordinates and values
            bc_indices = np.where(BC_flags.flatten() == 1)[0]
            x_BC = coors[bc_indices, :].float().cpu().numpy()
            
            error = (truth - pred) ** 2

            # Plot input (boundary conditions)
            pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')
            pic01 = ax[0, col].scatter(x_BC[:, 0], x_BC[:, 1], c=f_bc[0] if f_bc.ndim > 1 else f_bc[:len(x_BC)], s=5, cmap='RdBu_r')
            cbar0 = fig.colorbar(pic01, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=20)

            # Create triangulation for smooth plotting
            triang = matplotlib.tri.Triangulation(X, Y)
            
            # Mask bad triangles
            flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()
            
            # Mask triangles inside circular hole
            center_x, center_y = np.mean(X), np.mean(Y)
            radius = 1.01
            circle_mask = np.array([
                np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
                for tri in triang.triangles
            ])
            final_mask = flat_mask | circle_mask
            triang.set_mask(final_mask)

            # Plot ground truth
            pic1 = ax[1, col].tripcolor(triang, truth, cmap='RdBu_r', shading='gouraud')
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=30)

            # Plot prediction
            pic2 = ax[2, col].tripcolor(triang, pred, cmap='RdBu_r', shading='gouraud')
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=30)

            # Plot error
            pic3 = ax[3, col].tripcolor(triang, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=30)

            ax[0, col].set_xticks([])
            ax[0, col].set_yticks([])
            ax[1, col].set_xticks([])
            ax[1, col].set_yticks([])
            ax[2, col].set_xticks([])
            ax[2, col].set_yticks([])
            ax[3, col].set_xticks([])
            ax[3, col].set_yticks([])

        # Set row-wise titles
        row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        plt.tight_layout()
        testloss = test_l2 / len(test_loader)
        plt.savefig(path_image_test + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()


# ===================== Save results =====================

path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)

scipy.io.savemat(os.path.join(path_predictions, 'train_loss.mat'), mdict={'train_loss': train_loss.numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'test_loss.mat'), mdict={'test_loss': test_loss.numpy()})

logging.info(f"Training completed. Best test loss: {lowest_test_loss:.6f}")
logging.info(f"Model saved to: {log_folder}")
