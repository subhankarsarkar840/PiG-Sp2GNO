"""
Test script for Darcy star problem with interpolation-based input encoding (batched).
Loads a trained model checkpoint, evaluates on the test set, computes test loss,
and plots predictions using scatter plots (same layout as training script).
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
from utils.utilities3 import *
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

# ===================== Paths =====================
model_checkpoint = "/home/subhankar/PI-Sp2GNO_review_1_changing/PI_Sp2GNO/pigno/experiments/Darcy_star/logs/training_logs_2026-01-31_16-13-44/model.pt"
model_dir = os.path.dirname(model_checkpoint)
path_image_test = os.path.join(model_dir, "GraphFNO_Darcy_star_interpolate_batched_test_Results", "image_irregular")
os.makedirs(path_image_test, exist_ok=True)
setup_logging(model_dir)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== Model configurations =====================

data_path = '../../../../raw_data/PI-DCON/Darcy_star/Darcy_star.mat'

ntrain = 800
ntest = 200

batch_size = 1

k = 20  # KNN neighbors for graph construction

# ===================== Load dataset =====================

dataset = DarcyStarDataset(data_path, ntrain, ntest, k, 'Darcy_star_interpolate_batched')

test_indices = [i for i in range(ntrain, ntrain + ntest)]
test_dataset = Subset(dataset, test_indices)

# Create data loader with custom collate function
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch_interpolate)

# ===================== Data preparation =====================

coors = dataset.coor  # (N, 2)
BC_flags = dataset.BC_flags  # (N, 1) or (N,)

# ===================== Model parameters =====================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64

N = dataset.N

# ===================== Load model =====================

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model.load_state_dict(torch.load(model_checkpoint, map_location=device))
model.eval()

myloss = LpLoss(size_average=False)

# ===================== Testing =====================

logging.info("================testing started ===================")
logging.info(f"dataset_name : Darcy_star_interpolate_batched")
logging.info(f"model_checkpoint : {model_checkpoint}")

plot_data = []
test_l2 = 0.0

with torch.no_grad():
    for batch in test_loader:
        batch = Data(**batch)
        batch = batch.to(device)
        out = model(batch)

        data = {
            'x': batch.x,
            'y': batch.y,
            'out': out,
            'f_bc': batch.f_bc,
            'BC_flags': batch.BC_flags,
        }
        plot_data.append(data)

        test_l2 += myloss(out.view(1, -1), batch.y.view(1, -1)).item()

test_loss = test_l2 / len(test_loader)
logging.info(f"Test loss: {test_loss:.6f}")

def save_pdf_with_size(fig, save_path, target_kb=800):
    dpi_candidates = [300, 200, 150, 120, 100, 80]
    for dpi in dpi_candidates:
        fig.savefig(save_path, format='pdf', dpi=dpi, bbox_inches='tight')
        file_size_kb = os.path.getsize(save_path) / 1024
        if file_size_kb <= target_kb:
            return

# ===================== Plotting =====================

indices = random.sample(range(ntest), 4)
fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
X, Y = dataset.coor[:, 0].detach().cpu().numpy(), dataset.coor[:, 1].detach().cpu().numpy()

for col, ind in enumerate(indices):
    out = plot_data[ind]['out']
    f_bc = plot_data[ind]['f_bc'][..., 2].cpu().numpy()

    x_BC = coors[np.where(BC_flags==1)[0],:].float().cpu().numpy()
    pred = out.view(batch_size, -1).squeeze(0).detach().cpu().numpy()
    truth = plot_data[ind]['y'].squeeze().detach().cpu().numpy()

    error = (truth - pred) ** 2

    input = plot_data[ind]['x'].detach().cpu().numpy()

    # Determine color limits based on the truth data
    vmin, vmax = truth.min(), truth.max()

    # plot input coords
    pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')
    pic01=ax[0, col].scatter(x_BC[:,0],x_BC[:,1], c= f_bc, s=2,cmap='RdBu_r')
    cbar0 = fig.colorbar(pic01, ax=ax[0, col])
    cbar0.ax.tick_params(labelsize=20)

    # Plot prediction
    triang = matplotlib.tri.Triangulation(X, Y)

    # Mask 1: Remove bad triangles (flat ones)
    flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()

    # Mask 2: Remove triangles inside the circular hole
    center_x, center_y = np.mean(X), np.mean(Y)
    radius = 1.01
    circle_mask = np.array([
        np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
        for tri in triang.triangles
    ])

    # Combine masks using logical OR (union)
    final_mask = flat_mask | circle_mask

    triang.set_mask(final_mask)

    # Plot truth using triangulation
    pic1 = ax[1, col].tripcolor(triang, truth, cmap='RdBu_r', shading='gouraud', rasterized=True)
    cbar1 = fig.colorbar(pic1, ax=ax[1, col])
    cbar1.ax.tick_params(labelsize=30)

    # Plot prediction using triangulation
    pic2 = ax[2, col].tripcolor(triang, pred, cmap='RdBu_r', shading='gouraud', rasterized=True)
    cbar2 = fig.colorbar(pic2, ax=ax[2, col])
    cbar2.ax.tick_params(labelsize=30)

    # Plot error using triangulation
    pic3 = ax[3, col].tripcolor(triang, error, cmap='RdBu_r', shading='gouraud', rasterized=True)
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
save_path = os.path.join(path_image_test, f'test_loss_{test_loss:.4f}.pdf')
save_pdf_with_size(fig, save_path, target_kb=800)
plt.close()

# ===================== Save results =====================

scipy.io.savemat(os.path.join(model_dir, 'test_loss.mat'), mdict={'test_loss': np.array([test_loss])})

logging.info(f"Testing completed. Test loss: {test_loss:.6f}")
logging.info(f"Plots saved to: {path_image_test}")
