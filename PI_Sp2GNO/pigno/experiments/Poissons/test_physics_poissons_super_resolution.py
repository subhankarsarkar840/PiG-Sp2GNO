from typing import Any


import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.darcy.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.non_homogeneus_poissons import gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.non_homogeneus_poissons.dataset_physics_poissons_test import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/training_logs_2025-05-08_23-59-43'

path_image_test = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/training_logs_2025-05-08_23-59-43/test_images' 
os.makedirs(path_image_test, exist_ok=True)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')


""" Model configurations """

data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-WNO/non_homogeneus_poissons/u_sol_poissons_130_by_130.mat'
ntrain = 500
ntest = 100

batch_size = 1
learning_rate = 0.001
epochs = 400

level = 4
width = 64

r = 3
h = 65
s = h

k = 20
normalized = True


dataset = Dataset(data_path, ntrain, ntest, k, 'Non_homogenious_poissons_test_super_resolution', normalized = normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
B = 10
#===================================================================

N = s**2



logging.info("================training started ===================")

logging.info(f"dataset_name : Non_homogenious_poisson_test_super_resolution")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )


myloss = LpLoss(size_average=False)
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model_path = os.path.join(log_folder, 'model.pt')
assert os.path.exists(model_path), f"Model file not found at {model_path}"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

    

test_l2_61 = 0.0
plot_data = []
t1 = default_timer()
with torch.no_grad():
    for batch in test_loader:
        data={}
        batch = Data(**batch)
        batch = batch.to(device)
        out = model(batch)
        data['x'] = batch.x
        data['y'] = batch.y
        data['out'] = out
        plot_data.append(data)

        test_l2_61 += myloss(out.view(batch_size, -1),
                            batch.y.view(batch_size, -1)).item()

t2 = default_timer()
logging.info(f'test examples: {ntest}, testing time: {t2 - t1:.2f}s, test L2 error: {test_l2_61 / len(test_loader):.6f}')

indices = random.sample(range(ntest), 4)
fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
X, Y = torch.meshgrid(torch.arange(dataset.sx), torch.arange(dataset.sy))
X = X.detach().cpu().numpy()
Y = Y.detach().cpu().numpy()


for col, ind in enumerate(indices):
    
    # Get the prediction and ground truth data
    out = plot_data[ind]['out']
    pred = out.view(batch_size, dataset.sx, dataset.sx).squeeze(0).detach().cpu().numpy()
    truth = plot_data[ind]['y'].view(dataset.sx, dataset.sx).squeeze().detach().cpu().numpy()
    error = (truth - pred) ** 2
    
    input = plot_data[ind]['x'].view(dataset.sx, dataset.sx).detach().cpu().numpy()


    # Determine color limits based on the truth data
    vmin, vmax = truth.min(), truth.max()
    
    pic0 = ax[0, col].pcolormesh(X, Y, input, cmap='RdBu_r', shading='gouraud')
    cbar0 = fig.colorbar(pic0, ax=ax[0, col])
    cbar0.ax.tick_params(labelsize=20)

    # Plot prediction
    pic1 = ax[1, col].pcolormesh(X, Y, truth, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
    cbar1 = fig.colorbar(pic1, ax=ax[1, col])
    cbar1.ax.tick_params(labelsize=20)
    # cbar0.set_label('Predicted Values', fontsize=14, fontweight='bold')
    # ax[0, col].set_title(f'Index: {ind}', fontsize=14, fontweight='bold')

    # Plot ground truth
    pic2 = ax[2, col].pcolormesh(X, Y, pred, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
    cbar2 = fig.colorbar(pic2, ax=ax[2, col])
    cbar2.ax.tick_params(labelsize=20)
    # cbar1.set_label('Ground Truth', fontsize=14, fontweight='bold')
    # ax[1, col].set_title('Ground Truth', fontsize=14, fontweight='bold')

    # Plot error
    pic3 = ax[3, col].pcolormesh(X, Y, error, cmap='RdBu_r', shading='gouraud')
    cbar3 = fig.colorbar(pic3, ax=ax[3, col])
    cbar3.ax.tick_params(labelsize=20)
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
plot_path = os.path.join(path_image_test, f"poissons_super_resolution_test_loss_{testloss:.4f}.png")
plt.savefig(plot_path)
plt.close()

