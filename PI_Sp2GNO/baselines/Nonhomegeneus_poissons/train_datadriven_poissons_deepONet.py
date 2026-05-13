"""
Data-driven training script for DeepONet models on Poisson equation.
Uses supervised learning with MSE loss between predictions and ground truth.
"""
import sys
import os
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn as nn
import scipy.io
import matplotlib.pyplot as plt
from utils.models import DeepONet_darcy, DeepONet_nonflat, DIMON_nonflat, DIMON_flat, PI_DCON, PI_GANO, FNO2d
from timeit import default_timer
from utils.utilities3 import *
from utils.logging_utils import *
from utils.poissons_dataset import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

# Argument parser for model selection
parser = argparse.ArgumentParser(description='Data-driven training of models on Poisson equation')
parser.add_argument('--model', type=str, default='DON_FLAT', 
                    choices=['DON_FLAT', 'DON', 'DCON', 'GANO', 'DIMON', 'DIMON_FLAT', 'FNO2d'],
                    help='Model to train: DON_FLAT (flattened DeepONet), DON (non-flat DeepONet), '
                         'DCON (PI-DCON), GANO (PI-GANO), DIMON (DeepONet with masking), DIMON_FLAT (flattened DIMON), FNO2d (Fourier Neural Operator)')
parser.add_argument('--par_sample', type=int, default=0,
                    help='Number of parameter points for DCON/GANO (0 to disable sampling)')
args = parser.parse_args()

torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder(f'Non_homogenious_poissons_datadriven_{args.model}')
setup_logging(log_folder)

print(f'Data-driven training with model: {args.model}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = os.path.join(os.path.dirname(__file__), '../../../raw_data/PI-WNO/non_homogeneus_poissons/u_sol_poissons.mat')

ntrain = 500
ntest = 100

batch_size = 16
learning_rate = 0.0001
epochs = 400

h = 65
s = h

k = 20
normalized = True
par_sample = None if args.par_sample <= 0 else args.par_sample

dataset = Dataset(data_path, ntrain, ntest, k, 'Non_homogenious_poissons', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

#====================== optimizable parameters ======================
step_size = 100
gamma = 0.65
#===================================================================

logging.info("================ Data-driven training started ===================")
logging.info(f"Model: {args.model}")
logging.info(f"dataset_name: Non_homogenious_poisson")

model_configs = {
    'DON_FLAT': {
        'model': {
            "fc_dim_branch": 512,
            "fc_dim": 512,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-3
        }
    },
    'DON': {
        'model': {
            "fc_dim_branch": 512,
            "fc_dim": 512,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-3
        }
    },
    'DCON': {
        'model': {
            "fc_dim_branch": 64,
            "fc_dim": 64,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-3
        }
    },
    'GANO': {
        'model': {
            "fc_dim_branch": 256,
            "fc_dim": 256,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-3
        }
    },
    'DIMON': {
        'model': {
            "fc_dim_branch": 512,
            "fc_dim": 512,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-3
        }
    },
    'DIMON_FLAT': {
        'model': {
            "fc_dim_branch": 512,
            "fc_dim": 512,
            "N_layer": 3,
            "n_head": 1
        },
        'training': {
            "lr": 1e-4
        }
    },
    'GFNO': {
        'model': {
            "num_wavelet_layers": 6,
            "width": 48,
            "num_of_frequency_to_learn": 64
        },
        'training': {
            "lr": 1e-3
        }
    },
    'FNO2d': {
        'model': {
            "modes1": 12,
            "modes2": 12,
            "width": 32
        },
        'training': {
            "lr": 1e-3
        }
    }
}

model_config = model_configs[args.model]

# Model selection based on command line argument
if args.model == 'DON_FLAT':
    # Flattened DeepONet - takes flattened grid as input
    model = DeepONet_darcy(model_config, int(65*65)).to(device)
elif args.model == 'DON':
    # Non-flattened DeepONet with per-point processing and masked max pooling
    model = DeepONet_nonflat(model_config).to(device)
elif args.model == 'DCON':
    # DCON: DeepONet with per-point processing
    model = PI_DCON(model_config).to(device)
elif args.model == 'GANO':
    # GANO: Geometry-aware neural operator
    model = PI_GANO(model_config).to(device)
elif args.model == 'DIMON':
    # DIMON: DeepONet with masked pooling (single branch)
    model = DIMON_nonflat(model_config).to(device)
elif args.model == 'DIMON_FLAT':
    # DIMON_FLAT: Flattened DIMON without masked pooling
    model = DIMON_flat(model_config, int(65*65)).to(device)
elif args.model == 'FNO2d':
    # FNO2d: Fourier Neural Operator
    fno_config = model_config['model']
    model = FNO2d(
        modes1=fno_config['modes1'],
        modes2=fno_config['modes2'],
        width=fno_config['width'],
        in_channels=1  # coefficient field only
    ).to(device)
else:
    raise ValueError(f"Unknown model: {args.model}")

# Print model parameter count
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
logging.info(f"Total trainable parameters: {total_params}")

learning_rate = model_configs[args.model]['training']['lr']

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.65)
# logging.info(f"Optimizer: lr={lr}, weight_decay={wd}, step_size={step_sz}, gamma={gam}")

# Loss functions
mse_loss = nn.MSELoss()
myloss = LpLoss(size_average=False)

train_loss_history = []
test_loss_history = []
best_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        pos = batch.pos
        par = batch.x.view(batch.x.shape[0], -1)
        x_coor = pos[:, :, 0]
        y_coor = pos[:, :, 1]
        
        # Forward pass based on model type
        if args.model == 'DON_FLAT':
            out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
        elif args.model == 'DIMON_FLAT':
            out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
        elif args.model in ['DON', 'DIMON']:
            # Non-flattened models need par in (B, M', 3) format with coordinates
            B = par.shape[0]
            par_with_coords = torch.cat([
                pos,  # (B, M, 2) - x, y coordinates
                batch.x.view(B, -1, 1)  # (B, M, 1) - coefficient values
            ], dim=-1)  # (B, M, 3)
            par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
            out = model(x_coor, y_coor, par_with_coords, par_flag_full).view(-1, dataset.sx, dataset.sy)
        elif args.model in ['DCON', 'GANO']:
            # DCON/GANO: use sparse parameter points to avoid max-pool collapse
            par_mask = batch.par_flags.squeeze(-1).bool()
            if par_mask.dim() == 1:
                par_idx = par_mask.nonzero(as_tuple=False).squeeze(-1)
            else:
                par_idx = par_mask[0].nonzero(as_tuple=False).squeeze(-1)
            if par_sample is not None and par_idx.numel() > par_sample:
                perm = torch.randperm(par_idx.numel(), device=par_idx.device)[:par_sample]
                par_idx = par_idx[perm]
            par_vals = batch.x[:, par_idx]  # normalized coefficients at sparse points
            par_pos = pos[:, par_idx, :]
            par_with_coords = torch.cat([par_pos, par_vals], dim=-1)
            B = par_with_coords.shape[0]
            par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
            shape_coor = pos  # Use evaluation points as shape coordinates
            shape_flag = torch.ones(B, pos.shape[1], device=device)
            out = model(x_coor, y_coor, par_with_coords, par_flag_full, shape_coor, shape_flag).view(-1, dataset.sx, dataset.sy)
        elif args.model == 'FNO2d':
            # FNO2d: input is coefficient field with shape (B, H, W, 1)
            fno_input = batch.x.view(-1, dataset.sx, dataset.sy, 1)
            out = model(fno_input).squeeze(-1)  # (B, H, W)
        
        # Ground truth
        y_true = batch.y.view(-1, dataset.sx, dataset.sy)
        
        # Data-driven loss: MSE between prediction and ground truth
        loss = mse_loss(out, y_true)
        
        loss.backward()
        optimizer.step()
        
        train_mse += loss.item()
    
    scheduler.step()
    t2 = default_timer()
    
    avg_train_loss = train_mse / len(train_loader)
    train_loss_history.append(avg_train_loss)
    
    # Validation
    test_l2 = 0.0
    plot_data = []
    
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            data = {}
            batch = Data(**batch)
            batch = batch.to(device)
            pos = batch.pos
            par = batch.x.view(batch.x.shape[0], -1)
            x_coor = pos[:, :, 0]
            y_coor = pos[:, :, 1]
            
            # Forward pass based on model type
            if args.model == 'DON_FLAT':
                out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
            elif args.model == 'DIMON_FLAT':
                out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
            elif args.model in ['DON', 'DIMON']:
                B = par.shape[0]
                par_with_coords = torch.cat([
                    pos,
                    batch.x.view(B, -1, 1)
                ], dim=-1)
                par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
                out = model(x_coor, y_coor, par_with_coords, par_flag_full).view(-1, dataset.sx, dataset.sy)
            elif args.model in ['DCON', 'GANO']:
                par_mask = batch.par_flags.squeeze(-1).bool()
                if par_mask.dim() == 1:
                    par_idx = par_mask.nonzero(as_tuple=False).squeeze(-1)
                else:
                    par_idx = par_mask[0].nonzero(as_tuple=False).squeeze(-1)
                if par_sample is not None and par_idx.numel() > par_sample:
                    par_idx = par_idx[:par_sample]
                par_vals = batch.x[:, par_idx]
                par_pos = pos[:, par_idx, :]
                par_with_coords = torch.cat([par_pos, par_vals], dim=-1)
                B = par_with_coords.shape[0]
                par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
                shape_coor = pos
                shape_flag = torch.ones(B, pos.shape[1], device=device)
                out = model(x_coor, y_coor, par_with_coords, par_flag_full, shape_coor, shape_flag).view(-1, dataset.sx, dataset.sy)
            elif args.model == 'FNO2d':
                # FNO2d: input is coefficient field with shape (B, H, W, 1)
                fno_input = batch.x.view(-1, dataset.sx, dataset.sy, 1)
                out = model(fno_input).squeeze(-1)  # (B, H, W)
            
            data['x'] = batch.x
            data['y'] = batch.y
            data['out'] = out
            plot_data.append(data)
            
            test_l2 += myloss(out.view(-1, dataset.sx*dataset.sy),
                              batch.y.view(-1, dataset.sx*dataset.sy)).item()
    
    avg_test_loss = test_l2 / len(test_loader)
    test_loss_history.append(avg_test_loss)
    
    # Save best model
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        torch.save(model.state_dict(), os.path.join(path_model, f'best_model_{args.model}.pt'))
    
    logging.info(f'Epoch {ep}: time={t2-t1:.2f}s, train_mse={avg_train_loss:.6f}, test_L2={avg_test_loss:.6f}')
    
    # Visualization every 20 epochs
    if ep % 20 == 0:
        indices = random.sample(range(min(ntest, len(plot_data))), min(4, len(plot_data)))
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
        X, Y = torch.meshgrid(torch.arange(dataset.sx), torch.arange(dataset.sy), indexing='ij')
        X = X.detach().cpu().numpy()
        Y = Y.detach().cpu().numpy()

        for col, ind in enumerate(indices):
            out = plot_data[ind]['out']
            pred = out.view(-1, dataset.sx, dataset.sy).squeeze(0).detach().cpu().numpy()
            truth = plot_data[ind]['y'].view(dataset.sx, dataset.sy).squeeze().detach().cpu().numpy()
            error = (truth - pred) ** 2
            input_data = plot_data[ind]['x'].view(dataset.sx, dataset.sy).detach().cpu().numpy()

            vmin, vmax = truth.min(), truth.max()

            pic0 = ax[0, col].pcolormesh(X, Y, input_data, cmap='RdBu_r', shading='gouraud')
            cbar0 = fig.colorbar(pic0, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=20)

            pic1 = ax[1, col].pcolormesh(X, Y, truth, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=20)

            pic2 = ax[2, col].pcolormesh(X, Y, pred, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=20)

            pic3 = ax[3, col].pcolormesh(X, Y, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=20)

            for row in range(4):
                ax[row, col].set_xticks([])
                ax[row, col].set_yticks([])

        row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        plt.tight_layout()
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{avg_test_loss:.4f}.png')
        plt.close()

logging.info(f"Training complete. Best test L2 loss: {best_test_loss:.6f}")

""" Save training results """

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
plt.title(f'Training Curves - {args.model}')
plt.legend()
plt.yscale('log')
plt.savefig(os.path.join(log_folder, f'loss_curves_{args.model}.png'))
plt.close()
