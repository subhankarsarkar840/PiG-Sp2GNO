"""
Batched training script for physics-informed Poisson's equation.
This version supports batch_size > 1 with vectorized model and loss computation.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.darcy.Sp2GNO_frigate_batched import GraphFNOBatched
from timeit import default_timer
from utils.utilities3 import *
from utils.non_homogeneus_poissons import gradfree_fun_batched
from utils.logging_utils import *
from utils.utilities import *
from utils.non_homogeneus_poissons.dataset_physics_poissons_batched import DatasetBatched, collate_fn_batched
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Non_homogenious_poissons_batched')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../raw_data/PI-WNO/non_homogeneus_poissons/u_sol_poissons.mat'))
ntrain = 500
ntest = 100

batch_size = 16  # Now supports batch_size > 1
learning_rate = 0.001
epochs = 400

h = 65
k = 20
normalized = True

dataset = DatasetBatched(data_path, ntrain, ntest, k, 'Non_homogenious_poissons_batched', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain + ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_batched)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_batched)

# Set up coordinate grid for physics loss
lb = np.array([-1, -1])
ub = np.array([1, 1])
N_f = h
xt1 = lb[0] + (ub[0] - lb[0]) * np.linspace(0, 1, N_f)
yt1 = lb[1] + (ub[1] - lb[1]) * np.linspace(0, 1, N_f)
Xt1, Yt1 = np.meshgrid(xt1, yt1)
X_f_train = np.hstack([Xt1.reshape(N_f * N_f, 1), Yt1.reshape(N_f * N_f, 1)])
x_f_train = torch.tensor(X_f_train, dtype=torch.float).to(device)

# Initialize batched gradient-free loss computation
gf = gradfree_fun_batched.GradientFreeBatched(x_f_train).to(device)

# ====================== optimizable parameters ======================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
# ===================================================================

N = h ** 2  # Number of nodes

logging.info("================training started ===================")
logging.info(f"dataset_name : Non_homogenious_poisson_batched")
logging.info(f"batch_size: {batch_size}")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")

model = GraphFNOBatched(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs,))
lowest_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0

    for i, batch in enumerate(train_loader):
        # Convert batch dict to Data object and move to device
        batch = Data(**{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
        
        optimizer.zero_grad()
        
        # Forward pass - returns (B, N, 1)
        out = model(batch)
        
        # Decode input if normalized
        batch_x_decoded = dataset.x_normalizer.decode(batch.x)
        
        current_batch_size = out.shape[0]
        
        # Get predictions in grid format for boundary extraction
        y_pred = out.view(current_batch_size, dataset.sx, dataset.sy)  # (B, H, W)
        y_gt = batch.y.view(current_batch_size, dataset.sx, dataset.sy)  # (B, H, W)
        
        # Extract boundary conditions for BC loss
        # Top boundary
        tp_u = y_pred[:, 0, :]  # (B, W)
        tp_usol = y_gt[:, 0, :]
        # Bottom boundary
        bt_u = y_pred[:, -1, :]  # (B, W)
        bt_usol = y_gt[:, -1, :]
        # Left boundary
        lt_u = y_pred[:, :, 0]  # (B, H)
        lt_usol = y_gt[:, :, 0]
        # Right boundary
        rt_u = y_pred[:, :, -1]  # (B, H)
        rt_usol = y_gt[:, :, -1]
        
        # Stack all boundaries: (B, 4*H, 1)
        all_u_train = torch.cat([tp_u, bt_u, lt_u, rt_u], dim=1).unsqueeze(-1)
        all_u_sol = torch.cat([tp_usol, bt_usol, lt_usol, rt_usol], dim=1).unsqueeze(-1)
        
        # Get source term for PDE loss
        s_xy = batch_x_decoded.view(current_batch_size, N_f * N_f, 1)  # (B, N, 1)
        
        # Get predicted solution for PDE loss
        y_pf = out.view(current_batch_size, N_f * N_f, 1)  # (B, N, 1)
        
        # Compute physics-informed loss
        physics_loss = gf.loss(s_xy, all_u_train, all_u_sol, x_f_train, y_pf)
        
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
                data = {}
                batch = Data(**{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
                out = model(batch)
                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                plot_data.append(data)

                test_l2_61 += myloss(out.view(1, -1), batch.y.view(1, -1)).item()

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

        logging.info(f'{ep} time: {t2-t1:.2f} train_mse: {train_mse / len(train_loader):.6f} test_mse: {test_l2_61 / len(test_loader):.6f}')

    if ep % 20 == 0:
        indices = random.sample(range(min(ntest, len(plot_data))), 4)
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25), dpi=600)
        X, Y = torch.meshgrid(torch.arange(dataset.sx), torch.arange(dataset.sy))
        X = X.detach().cpu().numpy()
        Y = Y.detach().cpu().numpy()

        for col, ind in enumerate(indices):
            # Get the prediction and ground truth data
            out = plot_data[ind]['out']
            pred = out.view(1, dataset.sx, dataset.sx).squeeze(0).detach().cpu().numpy()
            truth = plot_data[ind]['y'].view(dataset.sx, dataset.sx).squeeze().detach().cpu().numpy()
            error = (truth - pred) ** 2
            input_data = plot_data[ind]['x'].view(dataset.sx, dataset.sx).detach().cpu().numpy()

            # Determine color limits based on the truth data
            vmin, vmax = truth.min(), truth.max()

            pic0 = ax[0, col].pcolormesh(X, Y, input_data, cmap='RdBu_r')
            cbar0 = fig.colorbar(pic0, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=30)

            pic1 = ax[1, col].pcolormesh(X, Y, truth, cmap='RdBu_r', vmin=vmin, vmax=vmax)
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=30)

            pic2 = ax[2, col].pcolormesh(X, Y, pred, cmap='RdBu_r', vmin=vmin, vmax=vmax)
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=30)

            pic3 = ax[3, col].pcolormesh(X, Y, error, cmap='RdBu_r')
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

        row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        plt.tight_layout()
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()


""" For saving the trained model and prediction data """
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)

scipy.io.savemat(os.path.join(path_predictions, 'prediction_pinn_wno_poissons1.mat'), mdict={'pred': pred})
scipy.io.savemat(os.path.join(path_predictions, 'train_loss_poissons1.mat'), mdict={'train_loss': train_loss.cpu().numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_poissons1.mat'), mdict={'test_loss': test_loss.cpu().numpy()})
