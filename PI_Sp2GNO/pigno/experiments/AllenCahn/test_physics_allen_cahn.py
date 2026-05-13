import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from timeit import default_timer
from torch_geometric.data import Data
from torch.utils.data import Subset, DataLoader

from models.Allen_Cahn.Sp2GNO_frigate import GraphFNO
from utils.utilities3 import *
from utils.Allen_Cahn.AllenCahn_dataset_physics_test import AllenCahnDataset
from utils.Allen_Cahn import gradfree_fun
from utils.logging_utils import *
from utils.utilities import *

def Darcy_imshow(Data, vertexCoords, axes, cmap='viridis', vmin=None, vmax=None, title=None):
    x = vertexCoords[:, 0]
    y = vertexCoords[:, 1]
    z = Data.flatten()
    im = axes.tripcolor(x, y, z, cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')
    return im

def model_predict(model, batch, device, T ):
    xx = batch['x'].squeeze(-1).to(device)
    yy = batch['y'].to(device)

    for t in range(0, T, step):
        im = model(batch).unsqueeze(0)
        if t == 0:
            pred = im
        else:
            pred = torch.cat((pred, im), -1)
        xx = torch.cat((xx[..., step:], im), dim=-1)
        batch['x'] = xx
    return pred

# Set seeds
torch.manual_seed(0)
np.random.seed(0)

# Paths and logging
# log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/training_logs_2025-04-21_18-44-36'
# log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/training_logs_2025-05-13_16-22-39'
log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/[best_results_allen_cahn]training_logs_2025-05-13_16-22-39'

path_image_test = os.path.join(log_folder,'test_images' )
os.makedirs(path_image_test, exist_ok=True)
setup_logging(log_folder)

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')

# Dataset and model settings
data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-WNO/Allen_Cahn/Allen_Cahn_pde_65_65_1000_chatgpt_params(1).mat'
ntrain = 800
ntest = 50
batch_size = 1

h = 65
s = h
T = 20
step = 1
S = 65
k = 18
normalized = False

dataset = AllenCahnDataset(data_path, ntrain, ntest, k, T, 'AllenCahn', normalized=normalized)
# dataset = AllenCahnDataset(data_path, ntrain, ntest, k, 'AllenCahn', normalized=normalized)

train_indices = list(range(ntrain))
test_indices = list(range(ntrain, ntrain + ntest))

train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# Model parameters (should match training script)
num_wavelet_layers = 6
width = 32
num_of_frequency_to_learn = 32
N = s ** 2

# Load the best model
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model_path = os.path.join(log_folder, 'model.pt')
assert os.path.exists(model_path), f"Model file not found at {model_path}"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# Run inference on test set
test_l2_full = 0
t1 = default_timer()

with torch.no_grad():
    for batch in test_loader:
        batch = Data(**batch).to(device)
        xx = batch['x'].squeeze(-1).to(device)
        yy = batch['y'].to(device)

        for t in range(0, T, step):
            im = model(batch).unsqueeze(0)
            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)
            xx = torch.cat((xx[..., step:], im), dim=-1)
            batch['x'] = xx

        test_l2_full += (torch.norm(pred - yy.flatten(1, 2), p=2) / torch.norm(yy, p=2)).item()

t2 = default_timer()
logging.info(f'test examples: {ntest}, testing time: {t2 - t1:.2f}s, test L2 error: {test_l2_full / len(test_loader):.6f}')

# Visualization
index_to_plot = 0  # Change index as needed
batch = test_loader.dataset[index_to_plot]
batch = Data(**batch).to(device)

for key in batch.keys():
    val = getattr(batch, key)
    if isinstance(val, torch.Tensor):
        setattr(batch, key, val.unsqueeze(0).to(device))
    else:
        setattr(batch, key, torch.tensor(val).unsqueeze(0).to(device))

xx = batch['x'].squeeze(0).squeeze(-1).cpu()
yy = batch['y']
truth = yy.detach().flatten(1, 2).cpu()
approx = model_predict(model, batch, device,T).reshape(-1, T).detach().cpu()

mesh_coordinates = dataset.pos
_min, _max = torch.min(truth), torch.max(truth)

# num_t_plot = len(range(0, T, 2))
# fig, ax = plt.subplots(3, num_t_plot + 1, figsize=(6 * (num_t_plot + 1), 15))

# row_titles = ["Ground Truth", "Prediction", "Error"]
# column_titles = ["Initial Condition"] + [f"Time Step: {t+1}" for t in range(0, T, 2)]


# Select 4 evenly spaced time steps from T, and add initial condition → total 5 columns
num_cols = 5
time_indices = np.linspace(0, T - 1, num=num_cols - 1, dtype=int)  # 4 time steps after initial

fig, ax = plt.subplots(3, num_cols, figsize=(6 * num_cols, 15))

row_titles = ["Ground Truth", "Prediction", "Error"]
column_titles = ["Initial Condition"] + [f"Time Step: {t + 1}" for t in time_indices]



# Initial condition
sc = ax[0, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], c=xx[..., 0], cmap='viridis', s=15)
fig.colorbar(sc, ax=ax[0, 0], fraction=0.046, pad=0.04)
sc = ax[1, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], c=xx[..., 0], cmap='viridis', s=15)
fig.colorbar(sc, ax=ax[1, 0], fraction=0.046, pad=0.04)
ax[2, 0].axis('off')

for i, t in enumerate(time_indices):
    im_gt = Darcy_imshow(truth[..., t], dataset.pos, ax[0, i + 1], cmap='viridis', vmin=_min, vmax=_max)
    cbar0= fig.colorbar(im_gt, ax=ax[0, i + 1], fraction=0.046, pad=0.04)
    cbar0.ax.tick_params(labelsize=30)

    im_pred = Darcy_imshow(approx[..., t], dataset.pos, ax[1, i + 1], cmap='viridis', vmin=_min, vmax=_max)
    cbar1 =fig.colorbar(im_pred, ax=ax[1, i + 1], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=30)

    im_err = Darcy_imshow((approx[..., t] - truth[..., t]) ** 2, mesh_coordinates, ax[2, i + 1], cmap='viridis')
    cbar2 = fig.colorbar(im_err, ax=ax[2, i + 1], fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=30)

    for row in ax[:, i + 1]:
        row.set_xticks([])
        row.set_yticks([])
        for spine in row.spines.values():
            spine.set_visible(False)

for i, ax_row in enumerate(ax[:, 1]):
    ax_row.set_ylabel(row_titles[i], fontsize=30)

for i, ax_col in enumerate(ax[0, :]):
    ax_col.set_title(column_titles[i], fontsize=30)

plt.tight_layout(rect=[0, 0, 1, 1])
plot_path = os.path.join(path_image_test, f"allen_cahn_test_loss_{test_l2_full / ntest:.4f}.pdf")
plt.savefig(plot_path)
plt.close()
