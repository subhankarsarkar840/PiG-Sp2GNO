import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.darcy_3d.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.darcy_3d import gradfree_fun as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.darcy_3d.dataset_darcy_3d_gemini import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import torch.nn as nn
import random

# ============ Fourier Feature Encoding ============
# This is crucial for learning high-frequency patterns (stripes)
class FourierEncoding(nn.Module):
    def __init__(self, in_c=3, out_c=32, sigma=2.0):
        super().__init__()
        # Use a fixed random projection matrix
        self.B = nn.Parameter(torch.randn(in_c, out_c) * sigma, requires_grad=False)
        self.out_dim = 2 * out_c + 1 # +1 if we append original input, here we just output features
        
    def forward(self, x):
        # x: (Batch, N, 3)
        # Projection: (2*pi*x) @ B
        proj = (2 * np.pi * x) @ self.B
        # Return sin and cos features
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Darcy_3D_Physics_Informed')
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

# Increased K to ensure 3D connectivity in anisotropic grid
k = 30 
# normalized=False -> We load RAW permeability for physics accuracy, 
# but we will encode/scale it for the model.
normalized = False 

dataset = Dataset(data_path, ntrain, ntest, k, 'Darcy_3D', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Get grid dimensions
sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = 12500

# ============ INITIALIZE GRADIENT OPERATOR ============
# Dataset now returns coords in [0, 1], so we don't need to manually divide by 100.
temp_data = dataset[0]
x_f_train = temp_data['pos'][0].to(device) # Shape (N, 3), range [0, 1]

print(f"Gradient Free Coordinates Max: {x_f_train.max()}, Min: {x_f_train.min()}")
# Ensure this prints ~1.0 and 0.0. If 100, the dataset file wasn't updated correctly.

gf = gradfree_fun.gradientfree(x_f_train).to(device)
p_index = gf.neighbour_index(x_f_train)
invp_index = gf.inverse_index(x_f_train)

# ============ MODEL SETUP ============
num_wavelet_layers = 4 
width = 32
num_of_frequency_to_learn = 32 
step_size = 100
gamma = 0.65
B_accum = 10 # Gradient accumulation steps

logging.info("================training started ===================")
logging.info(f"dataset_name : Darcy_3D")

# We wrap the Fourier feature injection into the training loop manually 
# or assume Model handles feature dim. 
# Since GraphFNO expects a specific width, we simply use the permeability as input 
# but rely on the PHYSICS LOSS to enforce the structure.
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)

# Initialize Fourier Feature wrapper (optional, for enhancing coordinate inputs if needed)
# Currently model uses 'x' from batch which is Permeability. 
# If you want to concat coordinates:
fourier_enc = FourierEncoding(in_c=3, out_c=16, sigma=5.0).to(device)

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
        
        # NOTE: If batch.x is just permeability (N, 1), the model learns map K -> P.
        # This is correct for operator learning.
        
        optimizer.zero_grad()
        out = model(batch) # (batch_size*N, 1)
        
        # Reshape for Loss Calculation
        current_batch_size = out.shape[0] // N
        
        # 1. Permeability K (Input)
        # We need to scale K to [0, 1] for stable physics loss.
        # Max K is ~80. Scale factor ~1/80.
        s_xy_raw = batch.x.view(current_batch_size, N, 1)
        s_xy_norm = s_xy_raw / 80.0 
        
        # 2. Pressure P (Prediction)
        u_pred = out.view(current_batch_size, N, 1)
        
        # 3. Target (for Dirichlet BCs)
        u_target = batch.y.view(current_batch_size, N, 1)
        
        # 4. Coordinates
        # x_f_train is already [0, 1] from Dataset initialization
        
        # ============ PHYSICS LOSS ============
        # We pass the NORMALIZED Permeability (s_xy_norm) to the loss.
        # The coordinates x_f_train are also [0, 1].
        # This aligns with the "Normalized Physics" regime.
        
        physics_loss, loss_dict = gf.loss(s_xy_norm, u_pred, u_target, x_f_train, p_index, invp_index, sx, sy, sz)
        
        l2 = physics_loss
        batch_loss += l2
        
        if ep % 10 == 0 and i == 0:
            log_msg = f"Loss breakdown (Ep {ep}) - PDE: {loss_dict['pde_loss']:.6f}"
            if 'neumann_loss' in loss_dict:
                log_msg += f", Neu: {loss_dict['neumann_loss']:.6f}"
            if 'dirichlet_loss' in loss_dict:
                log_msg += f", Dir: {loss_dict['dirichlet_loss']:.6f}"
            logging.info(log_msg)
        
        if (i+1) % B_accum == 0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

    scheduler.step()
    t2 = default_timer()

    train_mse_avg = train_mse / len(train_loader)
    
    # ============ TESTING ============
    test_l2 = 0.0
    plot_data = []
    
    # Save plots every 20 epochs
    save_plots = (ep % 20 == 0)
    
    with torch.no_grad():
        for batch in test_loader:
            batch = Data(**batch)
            batch = batch.to(device)
            out = model(batch)
            
            # For MSE metric, we compare against Ground Truth directly
            test_l2 += myloss(out.view(batch_size, -1), batch.y.view(batch_size, -1)).item()
            
            if save_plots and len(plot_data) < 4:
                data_dict = {'x': batch.x, 'y': batch.y, 'out': out}
                plot_data.append(data_dict)

    test_loss_avg = test_l2 / len(test_loader)
    
    logging.info(f'{ep} time: {t2-t1:.2f} train_loss: {train_mse_avg:.5f} test_mse: {test_loss_avg:.5f}')

    if test_loss_avg < lowest_test_loss:
        lowest_test_loss = test_loss_avg
        torch.save(model.state_dict(), os.path.join(log_folder, "model.pt"))

    # ============ PLOTTING ============
    if save_plots:
        from mpl_toolkits.mplot3d import Axes3D
        
        indices = range(len(plot_data))
        fig = plt.figure(figsize=(25, 20))
        
        for col, ind in enumerate(indices):
            out = plot_data[ind]['out']
            pred_3d = out.view(sx, sy, sz).detach().cpu().numpy()
            truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
            input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
            error_3d = (truth_3d - pred_3d) ** 2
            
            def plot_voxels(ax, data_3d, cmap_name, title):
                # Normalize for colormap
                d_min, d_max = data_3d.min(), data_3d.max()
                data_norm = (data_3d - d_min) / (d_max - d_min + 1e-8)
                
                try: cmap = plt.colormaps[cmap_name]
                except: cmap = plt.cm.get_cmap(cmap_name)
                colors = cmap(data_norm)
                
                # Solid voxel plot
                filled = np.ones(data_3d.shape, dtype=bool)
                ax.voxels(filled, facecolors=colors, alpha=0.9)
                
                # Aesthetics
                ax.set_box_aspect([1, 1, 0.2]) # Compress Z
                ax.set_title(title, fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])
                
                # Add colorbar
                m = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(d_min, d_max))
                m.set_array([])
                plt.colorbar(m, ax=ax, shrink=0.4, aspect=10)

            # 1. Input (Permeability)
            ax0 = fig.add_subplot(4, 4, col + 1, projection='3d')
            plot_voxels(ax0, input_3d, 'jet', 'Permeability')
            
            # 2. Ground Truth
            ax1 = fig.add_subplot(4, 4, col + 5, projection='3d')
            plot_voxels(ax1, truth_3d, 'jet', 'Ground Truth')
            
            # 3. Prediction
            ax2 = fig.add_subplot(4, 4, col + 9, projection='3d')
            plot_voxels(ax2, pred_3d, 'jet', 'Prediction')
            
            # 4. Error
            ax3 = fig.add_subplot(4, 4, col + 13, projection='3d')
            plot_voxels(ax3, error_3d, 'turbo', 'Error (Sq)')

        plt.tight_layout()
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{test_loss_avg:.4f}.png')
        plt.close()
        logging.info(f"Plot saved at epoch {ep}")