"""
Data-driven training script for Darcy 3D baselines.
Supports: FNO3d, DIMON_3d

This script trains models using supervised learning with MSE loss 
between predictions and ground truth pressure field.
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

from utils.models import FNO3d, DIMON_3d
from utils.utilities3 import LpLoss
from utils.logging_utils import setup_logging, create_log_folder
from utils.darcy3d_dataset import Darcy3DDataset
from torch.utils.data import Subset, DataLoader

# Argument parser
parser = argparse.ArgumentParser(description='Data-driven training of baselines on Darcy 3D')
parser.add_argument('--model', type=str, default='FNO3d', 
                    choices=['FNO3d', 'DIMON'],
                    help='Model to train: FNO3d (Fourier Neural Operator), DIMON (DeepONet with masking)')
args = parser.parse_args()

torch.manual_seed(0)
np.random.seed(0)

# Create log folder
log_folder, path_model, path_image_test = create_log_folder(f'Darcy3D_datadriven_{args.model}')
setup_logging(log_folder)

print(f'Data-driven training with model: {args.model}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== Data configuration =====================

data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../raw_data/FV-PIFNO/Darcy_3D'))
if not os.path.exists(data_path):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../raw_data/FV-PIFNO/Darcy_3D'))

ntrain = 800
ntest = 100

# ===================== Model configurations =====================

model_configs = {
    'FNO3d': {
        'model': {
            'modes1': 8,
            'modes2': 8,
            'modes3': 3,
            'width': 20,
        },
        'training': {
            'lr': 1e-3,
            'batch_size': 4,
        }
    },
    'DIMON': {
        'model': {
            'fc_dim': 256,
            'N_layer': 4,
        },
        'training': {
            'lr': 1e-3,
            'batch_size': 4,
        }
    },
}

# Get config
config = model_configs[args.model]
batch_size = config['training']['batch_size']
learning_rate = config['training']['lr']
epochs = 1000

# ===================== Load dataset =====================

normalized = True  # Data-driven uses normalized data
dataset = Darcy3DDataset(data_path, ntrain, ntest, normalized=normalized)

train_indices = list(range(ntrain))
test_indices = list(range(ntrain, ntrain + ntest))
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = dataset.N

# ===================== Model initialization =====================

print(f"Initializing {args.model} model...")

if args.model == 'FNO3d':
    model = FNO3d(
        modes1=config['model']['modes1'],
        modes2=config['model']['modes2'],
        modes3=config['model']['modes3'],
        width=config['model']['width'],
        in_channels=1
    ).to(device)
elif args.model == 'DIMON':
    model = DIMON_3d(config).to(device)
else:
    raise ValueError(f"Unknown model: {args.model}")

# Print parameter count
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params}")

# ===================== Training setup =====================

# FNO3d uses complex parameters which don't work with weight_decay in Adam
weight_decay = 0 if args.model == 'FNO3d' else 1e-4
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.65)

mse_loss = nn.MSELoss()
myloss = LpLoss(size_average=False)

train_loss_history = []
test_loss_history = []
best_test_loss = float('inf')

print("=" * 60)
print(f"Training {args.model} on Darcy 3D (data-driven)")
print(f"Train samples: {ntrain}, Test samples: {ntest}")
print(f"Grid: {sx} x {sy} x {sz} = {N} points")
print(f"Batch size: {batch_size}, Learning rate: {learning_rate}")
print("=" * 60)

# ===================== Training loop =====================

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    
    for i, batch in enumerate(train_loader):
        optimizer.zero_grad()
        
        # Get data
        x = batch['x'].to(device)  # (B, N, 1)
        y = batch['y'].to(device)  # (B, N, 1)
        pos = batch['pos'].to(device)  # (B, N, 3) after batching
        
        B = x.shape[0]
        
        # Handle pos shape - DataLoader batches it as (B, N, 3)
        # All samples share the same grid, so we can use pos[0] or pos from any batch element
        if pos.dim() == 3:
            pos_shared = pos[0]  # (N, 3)
        else:
            pos_shared = pos  # (N, 3)
        
        # Forward pass based on model type
        if args.model == 'FNO3d':
            # FNO3d expects (B, X, Y, Z, C)
            fno_input = x.view(B, sx, sy, sz, 1)
            out = model(fno_input)  # (B, X, Y, Z, 1)
            out = out.view(B, -1, 1)  # (B, N, 1)
            
        elif args.model == 'DIMON':
            # DIMON expects coordinates and parameters
            x_coor = pos_shared[:, 0].unsqueeze(0).expand(B, -1)  # (B, N)
            y_coor = pos_shared[:, 1].unsqueeze(0).expand(B, -1)  # (B, N)
            z_coor = pos_shared[:, 2].unsqueeze(0).expand(B, -1)  # (B, N)
            
            # Create parameter tensor with coordinates and values
            pos_expanded = pos_shared.unsqueeze(0).expand(B, -1, -1)  # (B, N, 3)
            par = torch.cat([pos_expanded, x.view(B, N, 1)], dim=-1)  # (B, N, 4)
            par_flag = torch.ones(B, N, device=device)
            
            out = model(x_coor, y_coor, z_coor, par, par_flag)  # (B, N)
            out = out.view(B, -1, 1)  # (B, N, 1)
        
        # Loss
        y_target = y.view(B, -1)
        y_pred = out.view(B, -1)
        loss = mse_loss(y_pred, y_target)
        
        loss.backward()
        optimizer.step()
        
        train_mse += loss.item()
    
    scheduler.step()
    t2 = default_timer()
    
    avg_train_loss = train_mse / len(train_loader)
    train_loss_history.append(avg_train_loss)
    
    # ===================== Evaluation =====================
    
    test_l2 = 0.0
    plot_data = []
    
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            pos = batch['pos'].to(device)
            
            B = x.shape[0]
            
            # Handle pos shape
            if pos.dim() == 3:
                pos_shared = pos[0]
            else:
                pos_shared = pos
            
            if args.model == 'FNO3d':
                fno_input = x.view(B, sx, sy, sz, 1)
                out = model(fno_input)
                out = out.view(B, -1)
                
            elif args.model == 'DIMON':
                x_coor = pos_shared[:, 0].unsqueeze(0).expand(B, -1)
                y_coor = pos_shared[:, 1].unsqueeze(0).expand(B, -1)
                z_coor = pos_shared[:, 2].unsqueeze(0).expand(B, -1)
                pos_expanded = pos_shared.unsqueeze(0).expand(B, -1, -1)
                par = torch.cat([pos_expanded, x.view(B, N, 1)], dim=-1)
                par_flag = torch.ones(B, N, device=device)
                out = model(x_coor, y_coor, z_coor, par, par_flag)
            
            y_flat = y.view(B, -1)
            out_flat = out.view(B, -1)
            
            test_l2 += myloss(out_flat, y_flat).item()
            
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
    
    print(f'Epoch {ep}: time={t2-t1:.2f}s, train_mse={avg_train_loss:.6f}, test_L2={avg_test_loss:.6f}')
    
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
plt.plot(train_loss_history, label='Train MSE')
plt.plot(test_loss_history, label='Test L2')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title(f'Training Curves - {args.model} on Darcy 3D')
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
