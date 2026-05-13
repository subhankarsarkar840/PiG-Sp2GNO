"""
Physics-informed training script for Darcy 3D baselines.
Supports: PI-DCON, PI-GANO, PI-DeepONet

This script trains models using physics-informed loss with autograd
for computing spatial derivatives. The PDE is:
    -div(k * grad(u)) = 0
where k is permeability and u is pressure.

Boundary Conditions:
- Dirichlet BC on y=0 and y=L_y faces (pressure specified)
- Neumann BC (no-flow) on x=0, x=L_x, z=0, z=L_z faces
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'utils')))

import argparse
import numpy as np
import torch
import torch.nn as nn
import scipy.io
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from timeit import default_timer
import random

from utils.models import PI_DCON_3d, PI_GANO_3d, PIDeepONet_3d
from utils.utilities3 import LpLoss
from utils.logging_utils import setup_logging, create_log_folder
from utils.darcy3d_dataset import Darcy3DDataset
from utils.physics_loss import Darcy3DPhysicsLoss
from torch.utils.data import Subset, DataLoader

# Argument parser
parser = argparse.ArgumentParser(description='Physics-informed training of baselines on Darcy 3D')
parser.add_argument('--model', type=str, default='PI_DCON', 
                    choices=['PI_DCON', 'PI_GANO', 'PI_DeepONet'],
                    help='Model to train: PI_DCON, PI_GANO, PI_DeepONet')
args = parser.parse_args()

torch.manual_seed(0)
np.random.seed(0)

# Create log folder
log_folder, path_model, path_image_test = create_log_folder(f'Darcy3D_physics_{args.model}')
setup_logging(log_folder)

print(f'Physics-informed training with model: {args.model}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== Data configuration =====================

data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../raw_data/FV-PIFNO/Darcy_3D'))
if not os.path.exists(data_path):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../raw_data/FV-PIFNO/Darcy_3D'))

ntrain = 800
ntest = 100

# ===================== Model configurations =====================

model_configs = {
    'PI_DCON': {
        'model': {
            'fc_dim': 64,
            'fc_dim_branch': 64,
            'N_layer': 4,
        },
        'training': {
            'lr': 1e-4,
            'batch_size': 1,  # Physics loss works best with small batch
        }
    },
    'PI_GANO': {
        'model': {
            'fc_dim': 128,
            'N_layer': 4,
        },
        'training': {
            'lr': 1e-4,
            'batch_size': 1,
        }
    },
    'PI_DeepONet': {
        'model': {
            'branch_layers': [500, 100, 100, 100, 100],  # Input is sensor values
            'trunk_layers': [3, 100, 100, 100, 100],     # Input is 3D coordinates
            'activation': 'tanh',
        },
        'training': {
            'lr': 1e-4,
            'batch_size': 1,
        }
    },
}

# Get config
config = model_configs[args.model]
batch_size = config['training']['batch_size']
learning_rate = config['training']['lr']
epochs = 1000
gradient_accumulation_steps = 4  # Accumulate gradients for stability

# ===================== Load dataset =====================

# Physics-informed training uses unnormalized data for correct PDE residuals
normalized = False
dataset = Darcy3DDataset(data_path, ntrain, ntest, normalized=normalized)

train_indices = list(range(ntrain))
test_indices = list(range(ntrain, ntrain + ntest))
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = dataset.N

# ===================== Physics loss setup =====================

physics_loss_fn = Darcy3DPhysicsLoss(sx, sy, sz).to(device)

# ===================== Model initialization =====================

print(f"Initializing {args.model} model...")

if args.model == 'PI_DCON':
    model = PI_DCON_3d(config).to(device)
    
elif args.model == 'PI_GANO':
    model = PI_GANO_3d(config).to(device)
    
elif args.model == 'PI_DeepONet':
    model = PIDeepONet_3d(config).to(device)
    n_sensors = config['model']['branch_layers'][0]
else:
    raise ValueError(f"Unknown model: {args.model}")

# Print parameter count
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params}")

# ===================== Training setup =====================

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.65)

myloss = LpLoss(size_average=False)

train_loss_history = []
test_loss_history = []
best_test_loss = float('inf')

# Prepare grid coordinates (shared across samples)
pos_base = dataset.pos.to(device)  # (N, 3)

# For PI-DeepONet, select sensor indices
if args.model == 'PI_DeepONet':
    # Use stratified sampling across the grid for sensors
    sensor_indices = torch.linspace(0, N-1, n_sensors).long()

print("=" * 60)
print(f"Training {args.model} on Darcy 3D (physics-informed)")
print(f"Train samples: {ntrain}, Test samples: {ntest}")
print(f"Grid: {sx} x {sy} x {sz} = {N} points")
print(f"Batch size: {batch_size}, Learning rate: {learning_rate}")
print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
print("=" * 60)

# ===================== Training loop =====================

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_loss = 0.0
    batch_loss = 0.0
    
    for i, batch in enumerate(train_loader):
        # Get data
        k = batch['x'].to(device).view(-1, N)  # (B, N) permeability
        u_target = batch['y'].to(device).view(-1, N)  # (B, N) target pressure
        
        B = k.shape[0]
        
        # Create coordinates with requires_grad for autograd
        x_coor = pos_base[:, 0].unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)
        y_coor = pos_base[:, 1].unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)
        z_coor = pos_base[:, 2].unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)
        
        # Forward pass based on model type
        if args.model == 'PI_DCON':
            # Create parameter tensor: (x, y, z, k)
            pos_expanded = pos_base.unsqueeze(0).expand(B, -1, -1)  # (B, N, 3)
            par = torch.cat([pos_expanded, k.view(B, N, 1)], dim=-1)  # (B, N, 4)
            par_flag = torch.ones(B, N, device=device)
            
            out = model(x_coor, y_coor, z_coor, par, par_flag)  # (B, N)
            
        elif args.model == 'PI_GANO':
            # Create parameter tensor: (x, y, z, k)
            pos_expanded = pos_base.unsqueeze(0).expand(B, -1, -1)
            par = torch.cat([pos_expanded, k.view(B, N, 1)], dim=-1)
            par_flag = torch.ones(B, N, device=device)
            
            # Shape coordinates (same as evaluation points for fixed geometry)
            shape_coor = pos_expanded.clone()
            shape_flag = torch.ones(B, N, device=device)
            
            out = model(x_coor, y_coor, z_coor, par, par_flag, shape_coor, shape_flag)
            
        elif args.model == 'PI_DeepONet':
            # Branch input: sensor values (permeability at sensor locations)
            k_sensors = k[:, sensor_indices]  # (B, n_sensors)
            
            # Forward pass using the model
            out = model(k_sensors, x_coor, y_coor, z_coor)  # (B, N)
        
        # Physics loss with autograd
        loss, loss_dict = physics_loss_fn.loss(
            k, out, u_target, 
            x_coor, y_coor, z_coor,
            sx, sy, sz
        )
        
        # Gradient accumulation
        loss = loss / gradient_accumulation_steps
        loss.backward()
        
        batch_loss += loss.item() * gradient_accumulation_steps
        
        if (i + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            train_loss += batch_loss
            batch_loss = 0.0
    
    # Handle remaining batches
    if (i + 1) % gradient_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        train_loss += batch_loss
    
    scheduler.step()
    t2 = default_timer()
    
    avg_train_loss = train_loss / len(train_loader)
    train_loss_history.append(avg_train_loss)
    
    # ===================== Evaluation =====================
    
    test_l2 = 0.0
    plot_data = []
    
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            k = batch['x'].to(device).view(-1, N)
            u_target = batch['y'].to(device).view(-1, N)
            
            B = k.shape[0]
            
            x_coor = pos_base[:, 0].unsqueeze(0).expand(B, -1)
            y_coor = pos_base[:, 1].unsqueeze(0).expand(B, -1)
            z_coor = pos_base[:, 2].unsqueeze(0).expand(B, -1)
            
            if args.model == 'PI_DCON':
                pos_expanded = pos_base.unsqueeze(0).expand(B, -1, -1)
                par = torch.cat([pos_expanded, k.view(B, N, 1)], dim=-1)
                par_flag = torch.ones(B, N, device=device)
                out = model(x_coor, y_coor, z_coor, par, par_flag)
                
            elif args.model == 'PI_GANO':
                pos_expanded = pos_base.unsqueeze(0).expand(B, -1, -1)
                par = torch.cat([pos_expanded, k.view(B, N, 1)], dim=-1)
                par_flag = torch.ones(B, N, device=device)
                shape_coor = pos_expanded.clone()
                shape_flag = torch.ones(B, N, device=device)
                out = model(x_coor, y_coor, z_coor, par, par_flag, shape_coor, shape_flag)
                
            elif args.model == 'PI_DeepONet':
                k_sensors = k[:, sensor_indices]
                out = model(k_sensors, x_coor, y_coor, z_coor)
            
            test_l2 += myloss(out.view(B, -1), u_target.view(B, -1)).item()
            
            plot_data.append({
                'x': batch['x'],
                'y': batch['y'],
                'out': out.cpu()
            })
    
    avg_test_loss = test_l2 / len(test_loader)
    test_loss_history.append(avg_test_loss)
    
    # Save best model
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        torch.save(model.state_dict(), os.path.join(path_model, f'best_model_{args.model}.pt'))
    
    print(f'Epoch {ep}: time={t2-t1:.2f}s, train_physics={avg_train_loss:.6f}, test_L2={avg_test_loss:.6f}')
    
    # ===================== Visualization =====================
    
    if ep % 20 == 0:
        indices = random.sample(range(min(ntest, len(plot_data))), min(4, len(plot_data)))
        fig = plt.figure(figsize=(24, 20))
        
        z_scale = 0.2
        
        def plot_voxels(ax, data_3d, cmap_name, label, fig):
            filled = np.ones(data_3d.shape, dtype=bool)
            data_norm = (data_3d - data_3d.min()) / (data_3d.max() - data_3d.min() + 1e-10)
            
            try:
                cmap = plt.colormaps[cmap_name]
            except:
                cmap = plt.cm.get_cmap(cmap_name)
            colors = cmap(data_norm)
            
            ax.voxels(filled, facecolors=colors, alpha=0.9)
            ax.set_box_aspect([1, 1, z_scale])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.view_init(elev=25, azim=45)
            
            norm = plt.Normalize(vmin=data_3d.min(), vmax=data_3d.max())
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.5, aspect=5, label=label)
        
        for col, ind in enumerate(indices):
            out_np = plot_data[ind]['out'].view(sx, sy, sz).numpy()
            truth_np = plot_data[ind]['y'].view(sx, sy, sz).numpy()
            input_np = plot_data[ind]['x'].view(sx, sy, sz).numpy()
            error_np = (truth_np - out_np) ** 2
            
            ax0 = fig.add_subplot(4, 4, col + 1, projection='3d')
            plot_voxels(ax0, input_np, 'viridis', 'Permeability', fig)
            if col == 0:
                ax0.set_title('Input (k)')
            
            ax1 = fig.add_subplot(4, 4, col + 5, projection='3d')
            plot_voxels(ax1, truth_np, 'jet', 'Pressure', fig)
            if col == 0:
                ax1.set_title('Ground Truth')
            
            ax2 = fig.add_subplot(4, 4, col + 9, projection='3d')
            plot_voxels(ax2, out_np, 'jet', 'Pressure', fig)
            if col == 0:
                ax2.set_title('Prediction')
            
            ax3 = fig.add_subplot(4, 4, col + 13, projection='3d')
            plot_voxels(ax3, error_np, 'hot', 'Squared Error', fig)
            if col == 0:
                ax3.set_title('Error')
        
        plt.tight_layout()
        plt.savefig(os.path.join(path_image_test, f'test_epoch_{ep}_loss_{avg_test_loss:.4f}.png'), dpi=150)
        plt.close()

# ===================== Save results =====================

print("=" * 60)
print(f"Training complete. Best test L2 loss: {best_test_loss:.6f}")
print("=" * 60)

# Save loss history
scipy.io.savemat(os.path.join(log_folder, f'train_loss_{args.model}.mat'), 
                 mdict={'train_loss': np.array(train_loss_history)})
scipy.io.savemat(os.path.join(log_folder, f'test_loss_{args.model}.mat'), 
                 mdict={'test_loss': np.array(test_loss_history)})

# Plot loss curves
plt.figure(figsize=(10, 6))
plt.plot(train_loss_history, label='Train Physics Loss')
plt.plot(test_loss_history, label='Test L2')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title(f'Training Curves - {args.model} on Darcy 3D (Physics-Informed)')
plt.legend()
plt.yscale('log')
plt.grid(True)
plt.savefig(os.path.join(log_folder, f'loss_curves_{args.model}.png'), dpi=150)
plt.close()

# Save final info
with open(os.path.join(log_folder, 'training_info.txt'), 'w') as f:
    f.write(f"Model: {args.model}\n")
    f.write(f"Best test L2 loss: {best_test_loss:.6f}\n")
    f.write(f"Total parameters: {total_params}\n")
    f.write(f"Train samples: {ntrain}, Test samples: {ntest}\n")
    f.write(f"Grid: {sx} x {sy} x {sz} = {N} points\n")
    f.write(f"Config: {config}\n")
