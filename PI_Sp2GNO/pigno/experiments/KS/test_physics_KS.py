import sys
import os

# Add the pigno directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.KS.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.KS.KS_dataset import KSDataset
from utils.KS import gradfree_fun_FD_with_IC as gradfree_fun
# from utils.KS import gradfree_fun_1d_chatgpt as gradfree_fun
# from utils.KS import gradfree_fun_1d_gemini as gradfree_fun
# from utils.KS import gradfree_fun_1d_gemini as gradfree_fun
# from utils.KS import gradfree_fun_1d_gemini_2 as gradfree_fun
from utils.logging_utils import *
from utils.utilities import *
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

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
log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/KS_initial_results'

path_image_test = os.path.join(log_folder,'test_images' )
os.makedirs(path_image_test, exist_ok=True)
setup_logging(log_folder)

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')

# Dataset and model settings
data_path = '/home/subhankar/PI-Sp2GNO/raw_data/ArDensED/KS/KS_data_n_3000_t_500.mat'
ntrain = 500
ntest = 50
batch_size = 1


step = 1
S = 65
T_out = 30
k = 5
normalized = False

dataset = KSDataset(data_path, ntrain, ntest, k, 'KS', normalized=normalized)
# dataset = AllenCahnDataset(data_path, ntrain, ntest, k, 'AllenCahn', normalized=normalized)
s = dataset.s
train_indices = list(range(ntrain))
test_indices = list(range(ntrain, ntrain + ntest))

train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# Model parameters (should match training script)
num_wavelet_layers = 4
width = 32
num_of_frequency_to_learn = 10
N = dataset.s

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
plot_data = []
with torch.no_grad():
    for batch in test_loader:
        data ={}
        batch = Data(**batch).to(device)
        xx = batch['x'].squeeze(-1).to(device)
        yy = batch['y'].to(device)

        for t in range(0, T_out, step):
            im = model(batch).unsqueeze(0)
            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)
            xx = torch.cat((xx[..., step:], im), dim=-1)
            batch['x'] = xx

        data['pred'] = pred
        data['truth'] = yy
        plot_data.append(data)
        test_l2_full += (torch.norm(pred - yy[...,:T_out], p=2) / torch.norm(yy[...,:T_out], p=2)).item()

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


L = 22 * torch.pi
n =s-1 
X_f_train = L * torch.linspace(-n / 2, n / 2, n + 1) / n
x_f_train = torch.tensor(X_f_train, dtype=torch.float).reshape(s, 1).to(device)
mesh_coordinates = x_f_train


# num_t_plot = len(range(0, T, 2))
# fig, ax = plt.subplots(3, num_t_plot + 1, figsize=(6 * (num_t_plot + 1), 15))

# row_titles = ["Ground Truth", "Prediction", "Error"]
# column_titles = ["Initial Condition"] + [f"Time Step: {t+1}" for t in range(0, T, 2)]


# Select 4 evenly spaced time steps from T, and add initial condition → total 5 columns
T, X = 500, 97
num_examples = 4

# Simulated data (replace with actual tensors)


# Create 3x4 subplot grid
fig, axs = plt.subplots(3, num_examples, figsize=(22, 12), constrained_layout=True)

# Define color limits
vmin_truth_pred, vmax_truth_pred = -3.7, 3.7
vmin_err, vmax_err = 0, 9

# Plot data
breakpoint()
for i in range(num_examples):
    truth = plot_data[i]['truth'][...,:T_out].squeeze(0).cpu().numpy()  
    pred =  plot_data[i]['pred'][...,:T_out].squeeze(0).cpu().numpy()
    error = (truth - pred)**2  # or (truth - pred)**2
    im1 = axs[0, i].imshow(truth, aspect='auto', origin='lower',
                        vmin=vmin_truth_pred, vmax=vmax_truth_pred, cmap='turbo')
    # axs[0, i].set_title(f'Example {i+1}', fontsize=22)
    axs[0, i].set_ylabel('x', fontsize=18)
    axs[0, i].set_xlabel('t', fontsize=18)
    axs[0, i].set_xticks([])
    axs[0, i].set_yticks([])

    im2 = axs[1, i].imshow(pred, aspect='auto', origin='lower',
                        vmin=vmin_truth_pred, vmax=vmax_truth_pred, cmap='turbo')
    axs[1, i].set_ylabel('x', fontsize=18)
    axs[1, i].set_xlabel('t', fontsize=18)
    axs[1, i].set_xticks([])
    axs[1, i].set_yticks([])

    im3 = axs[2, i].imshow(error, aspect='auto', origin='lower',
                        vmin=vmin_err, vmax=vmax_err, cmap='viridis')
    axs[2, i].set_ylabel('x', fontsize=18)
    axs[2, i].set_xlabel('t', fontsize=18)
    axs[2, i].set_xticks([])
    axs[2, i].set_yticks([])

# Colorbar for truth & prediction
cbar1 = fig.colorbar(im1, ax=axs[:2, :], location='right',
                    shrink=1.0, pad=0.02, aspect=30)
cbar1.ax.tick_params(labelsize=30)

cbar2 = fig.colorbar(im3, ax=axs[2, :], location='right',
                    shrink=1.0, pad=0.02, aspect=30)
cbar2.ax.tick_params(labelsize=30)

row_titles = [ 'Ground Truth', 'Prediction' , 'Error']
for row, title in enumerate(row_titles):
    axs[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

# Save and show
# plt.suptitle("Truth (Top), Prediction (Middle), Error (Bottom)", fontsize=26)
plt.savefig(os.path.join(path_image_test,f"KS_predictions_test_loss_{test_l2_full / ntest:.4f}.png"))
plt.close()

