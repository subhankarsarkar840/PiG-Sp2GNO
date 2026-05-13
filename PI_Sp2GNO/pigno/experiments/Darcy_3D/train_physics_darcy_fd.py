"""
Training script using torch.autograd for gradient computation.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import matplotlib.pyplot as plt
from models.darcy_3d.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *

# Use torch.autograd-based gradient computation
from utils.darcy_3d import gradfree_fun_fd as gradfree_fun

from utils.logging_utils import *
from utils.utilities import *
from utils.darcy_3d.dataset_physics_poissons_super_resolution import Dataset
from torch.utils.data import Subset, DataLoader

from torch_geometric.data import Data
import random

torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Darcy_3D_TorchAutograd')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """
data_path = '../../../../raw_data/FV-PIFNO/Darcy_3D'
if not os.path.exists(data_path):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../raw_data/FV-PIFNO/Darcy_3D'))

ntrain = 800
ntest = 100
batch_size = 1
learning_rate = 0.001
epochs = 400

k = 30
normalized = False

dataset = Dataset(data_path, ntrain, ntest, k, 'Darcy_3D', normalized=normalized)

train_indices = list(range(ntrain))
test_indices = list(range(ntrain, ntrain + ntest))
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = 12500

# Initialize torch.autograd-based physics loss
temp_data = dataset[0]
x_f_train = temp_data['pos'][0].to(device) # / 100.0

gf = gradfree_fun.gradientfree(x_f_train, sx, sy, sz).to(device)
p_index = gf.neighbour_index(x_f_train)
invp_index = gf.inverse_index(x_f_train)

# Model parameters
num_wavelet_layers = 4
width = 32
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65
B = 10

logging.info("================training started (torch.autograd)=================")
logging.info(f"dataset_name : Darcy_3D")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

lowest_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0
    
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        out = model(batch)
        
        current_batch_size = out.shape[0] // N
        x_pf = batch.x.view(current_batch_size, N, 1)
        y_pf = out.view(current_batch_size, N, 1)
        y_target = batch.y.view(current_batch_size, N, 1)
        
        # Physics loss using torch.autograd
        physics_loss, loss_dict = gf.loss(x_pf, y_pf, y_target, x_f_train, p_index, invp_index, sx, sy, sz)
        
        l2 = physics_loss
        batch_loss += l2
        
        if ep % 10 == 0 and i == 0:
            logging.info(f"  Loss: PDE={loss_dict['pde_loss']:.4f}, Neumann={loss_dict['neumann_loss']:.6f}, Dirichlet={loss_dict['dirichlet_loss']:.4f}")
        
        if (i + 1) % B == 0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

    scheduler.step()
    t2 = default_timer()

    # Test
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
            plot_data.append(data)
            test_l2 += myloss(out.view(batch_size, -1), batch.y.view(batch_size, -1)).item()

    test_loss = test_l2 / len(test_loader)
    
    if test_loss < lowest_test_loss:
        lowest_test_loss = test_loss
        torch.save(model.state_dict(), os.path.join(log_folder, "model.pt"))

    logging.info(f'{ep} time: {t2-t1:.2f} train: {train_mse/len(train_loader):.4f} test: {test_loss:.4f}')

    if ep % 20 == 0:
        from mpl_toolkits.mplot3d import Axes3D
        
        indices = random.sample(range(len(plot_data)), min(4, len(plot_data)))
        fig = plt.figure(figsize=(30, 25))

        for col, ind in enumerate(indices):
            pred_3d = plot_data[ind]['out'].view(sx, sy, sz).detach().cpu().numpy()
            truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
            input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
            error_3d = (truth_3d - pred_3d) ** 2

            def plot_voxels(ax, data_3d, cmap_name, label, sample_id):
                filled = np.ones(data_3d.shape, dtype=bool)
                data_norm = (data_3d - data_3d.min()) / (data_3d.max() - data_3d.min() + 1e-10)
                try:
                    cmap = plt.colormaps[cmap_name]
                except:
                    cmap = plt.cm.get_cmap(cmap_name)
                colors = cmap(data_norm)
                ax.voxels(filled, facecolors=colors, alpha=0.95)
                ax.set_box_aspect([1, 1, 0.2])
                ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
                ax.view_init(elev=25, azim=45)
                if sample_id is not None:
                    ax.set_title(f'Sample {sample_id}')
                norm = plt.Normalize(vmin=data_3d.min(), vmax=data_3d.max())
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                fig.colorbar(sm, ax=ax, shrink=0.5, aspect=5, label=label)

            ax0 = fig.add_subplot(4, 4, col + 1, projection='3d')
            plot_voxels(ax0, input_3d, 'jet', 'Permeability', ind)
            ax1 = fig.add_subplot(4, 4, col + 5, projection='3d')
            plot_voxels(ax1, truth_3d, 'jet', 'Pressure', None)
            ax2 = fig.add_subplot(4, 4, col + 9, projection='3d')
            plot_voxels(ax2, pred_3d, 'jet', 'Pressure', None)
            ax3 = fig.add_subplot(4, 4, col + 13, projection='3d')
            plot_voxels(ax3, error_3d, 'jet', 'Error', None)

            if col == 0:
                ax0.text2D(-0.15, 0.5, 'Permeability', transform=ax0.transAxes, fontsize=18, fontweight='bold', rotation=90, va='center')
                ax1.text2D(-0.15, 0.5, 'Ground Truth', transform=ax1.transAxes, fontsize=18, fontweight='bold', rotation=90, va='center')
                ax2.text2D(-0.15, 0.5, 'Prediction', transform=ax2.transAxes, fontsize=18, fontweight='bold', rotation=90, va='center')
                ax3.text2D(-0.15, 0.5, 'Error', transform=ax3.transAxes, fontsize=18, fontweight='bold', rotation=90, va='center')

        plt.tight_layout()
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{test_loss:.4f}.png')
        plt.close()
        logging.info(f"figure saved")
