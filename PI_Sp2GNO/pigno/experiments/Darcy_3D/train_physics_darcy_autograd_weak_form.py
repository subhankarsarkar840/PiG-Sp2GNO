"""
Training script using TRUE torch.autograd for gradients.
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

# Import the TRUE autograd utility
from utils.darcy_3d import gradfree_fun_weak_form as gradfree_fun

from utils.logging_utils import *
from utils.utilities import *
# from utils.darcy_3d.dataset_physics_poissons_super_resolution import Dataset
from utils.darcy_3d.dataset_physics_poissons_c_order import Dataset

from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Darcy_3D_Physics_True_AutoGrad_Weak_form')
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
epochs = 500

k = 30
normalized = False

dataset = Dataset(data_path, ntrain, ntest, k, 'Darcy_3D', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = 12500

# Initialize autograd utility
temp_data = dataset[0]
x_f_train = temp_data['pos'][0].to(device) # (N, 3)


gf = gradfree_fun.WeakDarcyLoss(weight_energy=1.0, weight_bc=100.0).to(device)
# gf = gradfree_fun.gradientfree(x_f_train, sx, sy, sz).to(device)
# Dummy indices
# p_index = gf.neighbour_index(x_f_train)
# invp_index = gf.inverse_index(x_f_train)

# Model parameters
num_wavelet_layers = 4
width = 32
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65
B = 10

logging.info("================training started (TRUE AUTOGRAD)=================")
logging.info(f"dataset_name : Darcy_3D")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
lowest_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0
    
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)


        # batch.pos is (1, 1, N, 3) usually
        original_pos_shape = batch.pos.shape
        current_batch_size = original_pos_shape[0] # Assuming batch dim is 0
        
        # We want coords to be (B, N, 3)
        # Flatten and reshape
        pos_flat = batch.pos.view(-1, 3).clone().detach().requires_grad_(True)
        coords = pos_flat.view(current_batch_size, N, 3)
        
        # Assign BACK to batch as a view, so model uses coords
        batch.pos = coords.view(original_pos_shape)
        batch['pos'] = batch.pos
        
        optimizer.zero_grad()
        out = model(batch)
        
        # current_batch_size = out.shape[0] // N # Already defined above approximately, but safer to rely on out
        
        x_pf = batch.x.view(current_batch_size, N, 1)
        y_target = batch.y.view(current_batch_size, N, 1)
        # coords = pos_with_grad.view(current_batch_size, N, 3) # Already have coords
        
        y_pf = out.view(current_batch_size, N, 1)
        # Physics loss using TRUE autograd
        physics_loss, loss_dict = gf.forward(x_pf, y_pf, coords)
        #physics_loss, loss_dict = gf.forward(x_pf, y_pf, coords)
        # physics_loss, loss_dict = gf.loss(x_pf, y_pf, y_target, coords, p_index, invp_index, sx, sy, sz)
        
        l2 = physics_loss
        batch_loss += l2
        
        if ep % 10 == 0 and i == 0:
            log_msg = f"  Loss breakdown - Energy: {loss_dict['energy_loss']:.6f}"
            log_msg += f", BC: {loss_dict['bc_loss']:.6f}"
            logging.info(log_msg)
        
        if (i+1) % B == 0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

    scheduler.step()
    t2 = default_timer()

    test_l2_61 = 0.0
    plot_data = []
    
    if ep % 1 == 0:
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
                test_l2_61 += myloss(out.view(batch_size, -1), batch.y.view(batch_size, -1)).item()

        test_loss[ep] = test_l2_61 / len(test_loader)
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            lowest_test_loss = current_test_loss
            torch.save(model.state_dict(), os.path.join(log_folder, "model.pt"))

        logging.info(f'{ep} time: {t2-t1:.2f} train_loss: {train_mse/len(train_loader):.6f} test_mse: {test_l2_61/len(test_loader):.6f}')

    if ep % 20 == 0:
        from mpl_toolkits.mplot3d import Axes3D
        
        indices = random.sample(range(len(plot_data)), min(4, len(plot_data)))
        fig = plt.figure(figsize=(30, 25))

        for col, ind in enumerate(indices):
            out = plot_data[ind]['out']
            pred_3d = out.view(sx, sy, sz).detach().cpu().numpy()
            truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
            input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
            error_3d = (truth_3d - pred_3d) ** 2

            z_scale = 0.2

            def plot_voxels(ax, data_3d, cmap_name, label, sample_id):
                filled = np.ones(data_3d.shape, dtype=bool)
                data_norm = (data_3d - data_3d.min()) / (data_3d.max() - data_3d.min() + 1e-10)
                try:
                    cmap = plt.colormaps[cmap_name]
                except:
                    cmap = plt.cm.get_cmap(cmap_name)
                colors = cmap(data_norm)
                ax.voxels(filled, facecolors=colors, alpha=0.95)
                ax.set_box_aspect([1, 1, z_scale])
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
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
        logging.info(f"figure saved at: {path_image_test61}test_at_epoch_{ep}_loss_{testloss:.4f}.png")
