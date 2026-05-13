"""
Batched physics-informed training script for Plate GANO with interpolation.
This version uses:
- PlateGANODataset (non-batched dataset with interpolation)
- Custom collate_padded function for batching (following Darcy pentagon batched pattern)
- GraphFNOInterpolateBatched (batched model with interpolation encoding)
- gradfree_fun_final_batched (batched gradient-free physics loss)

Key fix: Padding and batching logic is implemented in collate function,
not in the dataset, ensuring proper handling of flag_BC_y, flag_BC_xy, 
flag_BC_load for boundary indexing in physics loss.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.plate_gano.Sp2GNO_frigate_variable_nodes_interpolate_batched import GraphFNOInterpolateBatched
from timeit import default_timer
from utils.utilities3 import *
from utils.plate_GANO import gradfree_fun_final_batched as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
# Use the non-batched dataset (like Darcy pentagon batched script does)
from utils.plate_GANO.plate_gano_dataset_interpolate import PlateGANODataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Plate_GANO_interpolate_batched_v2')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat'

ntrain = 450
ntest = 50

batch_size = 4  # True batching
learning_rate = 0.001
epochs = 2000

width = 64
k = 20  # KNN for graph construction

# Load NON-BATCHED interpolate dataset (padding happens in collate function)
dataset = PlateGANODataset(data_path, ntrain, ntest, k, 'Plate_GANO_interpolate')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)


def collate_padded(batch_list):
    """
    Collate function that pads variable size graphs to the maximum size in the batch.
    
    CRITICAL: 
    - edge_index is stacked as (B, 2, max_edges) - model applies offsets
    - edge_dist/edge_weight is stacked as (B, max_edges) - model flattens
    - Properly handles flag_BC_y, flag_BC_xy, flag_BC_load for boundary indexing
    """
    
    # 1. Find max number of nodes and max edges in this batch
    max_nodes = 0
    max_edges = 0
    
    for item in batch_list:
        max_nodes = max(max_nodes, item['pos'].shape[0])
        max_edges = max(max_edges, item['edge_index'].shape[1])
        
    batch_size = len(batch_list)
    
    # 2. Prepare tensors - get dimensions from first item
    item0 = batch_list[0]
    
    x_dim = item0['x'].shape[1] if hasattr(item0['x'], 'shape') else np.array(item0['x']).shape[1]
    y_dim = item0['y'].shape[1] if hasattr(item0['y'], 'shape') else np.array(item0['y']).shape[1]
    U_dim = item0['U'].shape[1] if hasattr(item0['U'], 'shape') else np.array(item0['U']).shape[1]
    lif_dim = item0['lifshitz_embedding'].shape[1] if hasattr(item0['lifshitz_embedding'], 'shape') else np.array(item0['lifshitz_embedding']).shape[1]

    # Initialize padded tensors
    x_padded = torch.zeros(batch_size, max_nodes, x_dim, dtype=torch.float32)
    y_padded = torch.zeros(batch_size, max_nodes, y_dim, dtype=torch.float32)
    pos_padded = torch.zeros(batch_size, max_nodes, 2, dtype=torch.float32)
    U_padded = torch.zeros(batch_size, max_nodes, U_dim, dtype=torch.float32)
    lif_padded = torch.zeros(batch_size, max_nodes, lif_dim, dtype=torch.float32)
    
    # BC flags - use -1 for padded entries
    flag_BC_xy_padded = torch.full((batch_size, max_nodes), -1.0, dtype=torch.float32)
    flag_BC_y_padded = torch.full((batch_size, max_nodes), -1.0, dtype=torch.float32)
    flag_BC_load_padded = torch.full((batch_size, max_nodes), -1.0, dtype=torch.float32)
    
    # Valid mask and PDE mask
    valid_mask = torch.zeros(batch_size, max_nodes, dtype=torch.float32)
    pde_mask = torch.zeros(batch_size, max_nodes, dtype=torch.float32)
    
    # Edge tensors - stacked format (B, 2, max_edges) and (B, max_edges)
    # Model will apply offsets and flatten
    edge_index_padded = torch.zeros(batch_size, 2, max_edges, dtype=torch.long)
    edge_weight_padded = torch.zeros(batch_size, max_edges, dtype=torch.float32)
    edge_dist_padded = torch.zeros(batch_size, max_edges, dtype=torch.float32)
    
    # Boundary parameters
    f_bc_sample = item0['f_bc']
    par_flags_sample = item0['par_flags']
    
    if torch.is_tensor(par_flags_sample):
        max_par_nodes = par_flags_sample.shape[0]
        par_flags_dim = par_flags_sample.shape[-1] if par_flags_sample.dim() > 1 else 1
    else:
        par_flags_arr = np.array(par_flags_sample)
        max_par_nodes = par_flags_arr.shape[0]
        par_flags_dim = par_flags_arr.shape[-1] if par_flags_arr.ndim > 1 else 1
    
    if torch.is_tensor(f_bc_sample):
        if f_bc_sample.dim() == 3:
            f_bc_dim = f_bc_sample.shape[2]
        elif f_bc_sample.dim() == 2:
            f_bc_dim = f_bc_sample.shape[1]
        else:
            f_bc_dim = 1
    else:
        f_bc_arr = np.array(f_bc_sample)
        f_bc_dim = f_bc_arr.shape[-1] if f_bc_arr.ndim > 1 else 1
    
    par_flags_padded = torch.zeros(batch_size, max_par_nodes, par_flags_dim, dtype=torch.float32)
    f_bc_padded = torch.zeros(batch_size, max_par_nodes, f_bc_dim, dtype=torch.float32)
    
    # Lambda eigenvalues
    lambdas_list = []
    
    for i, item in enumerate(batch_list):
        num_nodes = item['pos'].shape[0]
        num_par_nodes = item['par_flags'].shape[0]
        num_edges = item['edge_index'].shape[1]
        
        # Copy main tensors
        x_padded[i, :num_nodes, :] = torch.tensor(item['x'], dtype=torch.float32) if not torch.is_tensor(item['x']) else item['x'].float()
        y_padded[i, :num_nodes, :] = torch.tensor(item['y'], dtype=torch.float32) if not torch.is_tensor(item['y']) else item['y'].float()
        pos_padded[i, :num_nodes, :] = torch.tensor(item['pos'], dtype=torch.float32) if not torch.is_tensor(item['pos']) else item['pos'].float()
        U_padded[i, :num_nodes, :] = torch.tensor(item['U'], dtype=torch.float32) if not torch.is_tensor(item['U']) else item['U'].float()
        lif_padded[i, :num_nodes, :] = torch.tensor(item['lifshitz_embedding'], dtype=torch.float32) if not torch.is_tensor(item['lifshitz_embedding']) else item['lifshitz_embedding'].float()
        
        # BC flags
        flag_xy = item['flag_BC_xy']
        flag_y = item['flag_BC_y']
        flag_load = item['flag_BC_load']
        
        if torch.is_tensor(flag_xy):
            flag_xy = flag_xy.flatten().float()
        else:
            flag_xy = torch.tensor(flag_xy, dtype=torch.float32).flatten()
        if torch.is_tensor(flag_y):
            flag_y = flag_y.flatten().float()
        else:
            flag_y = torch.tensor(flag_y, dtype=torch.float32).flatten()
        if torch.is_tensor(flag_load):
            flag_load = flag_load.flatten().float()
        else:
            flag_load = torch.tensor(flag_load, dtype=torch.float32).flatten()
        
        flag_BC_xy_padded[i, :num_nodes] = flag_xy
        flag_BC_y_padded[i, :num_nodes] = flag_y
        flag_BC_load_padded[i, :num_nodes] = flag_load
        
        valid_mask[i, :num_nodes] = 1.0
        
        pde_interior = (flag_xy == 0) & (flag_y == 0) & (flag_load == 0)
        pde_mask[i, :num_nodes] = pde_interior.float()
        
        # Boundary parameters
        f_bc_item = item['f_bc']
        if torch.is_tensor(f_bc_item):
            if f_bc_item.dim() == 3:
                f_bc_item = f_bc_item.squeeze(0)
            f_bc_padded[i, :num_par_nodes, :] = f_bc_item.float()
        else:
            f_bc_item = np.array(f_bc_item)
            if f_bc_item.ndim == 3:
                f_bc_item = f_bc_item.squeeze(0)
            f_bc_padded[i, :num_par_nodes, :] = torch.tensor(f_bc_item, dtype=torch.float32)
        
        par_flag_item = item['par_flags']
        if torch.is_tensor(par_flag_item):
            if par_flag_item.dim() == 3:
                par_flag_item = par_flag_item.squeeze(0)
            par_flags_padded[i, :num_par_nodes, :] = par_flag_item.float()
        else:
            par_flag_item = np.array(par_flag_item)
            if par_flag_item.ndim == 3:
                par_flag_item = par_flag_item.squeeze(0)
            par_flags_padded[i, :num_par_nodes, :] = torch.tensor(par_flag_item, dtype=torch.float32)
        
        # Handle edges - NO offset here, just pad to (2, max_edges)
        # Model will apply offsets
        edges = item['edge_index']
        if torch.is_tensor(edges):
            edge_index_padded[i, :, :num_edges] = edges.long()
        else:
            edge_index_padded[i, :, :num_edges] = torch.tensor(edges, dtype=torch.long)
        
        # Edge weights/distances
        dists = item['edge_dist']
        if torch.is_tensor(dists):
            edge_dist_padded[i, :num_edges] = dists.float()
        else:
            edge_dist_padded[i, :num_edges] = torch.tensor(dists, dtype=torch.float32)
        
        weights = item['edge_weight']
        if torch.is_tensor(weights):
            edge_weight_padded[i, :num_edges] = weights.float()
        else:
            edge_weight_padded[i, :num_edges] = torch.tensor(weights, dtype=torch.float32)
        
        # Lambdas
        lam = item['lambdas']
        if torch.is_tensor(lam):
            lambdas_list.append(lam.float())
        else:
            lambdas_list.append(torch.tensor(lam, dtype=torch.float32))
    
    # Stack lambdas - pad to max length
    max_lambda_len = max(lam.shape[0] for lam in lambdas_list)
    lambdas_padded = torch.zeros(batch_size, max_lambda_len, dtype=torch.float32)
    for i, lam in enumerate(lambdas_list):
        lambdas_padded[i, :lam.shape[0]] = lam
    
    # Create batch data dict
    batch_data = {
        'x': x_padded,
        'y': y_padded,
        'pos': pos_padded,
        'U': U_padded,
        'lambdas': lambdas_padded,
        'lifshitz_embedding': lif_padded,
        'flag_BC_xy': flag_BC_xy_padded,
        'flag_BC_y': flag_BC_y_padded,
        'flag_BC_load': flag_BC_load_padded,
        'valid_mask': valid_mask,
        'pde_mask': pde_mask,
        'f_bc': f_bc_padded,
        'par_flags': par_flags_padded,
        'edge_index': edge_index_padded,  # (B, 2, max_edges)
        'edge_weight': edge_weight_padded,  # (B, max_edges)
        'edge_dist': edge_dist_padded,  # (B, max_edges)
    }
    
    return batch_data


# Create data loaders with custom collate function
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_padded)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_padded)

params = [dataset.young, dataset.nu]

# Initialize batched gradient-free physics loss
gf = gradfree_fun.gradientfree_batched().cuda()

# Model hyperparameters
num_wavelet_layers = 6
width = 64
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65

N = dataset.N

logging.info("================training started ===================")
logging.info(f"dataset_name : Plate GANO Interpolate Batched v2 (collate-based padding)")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")
logging.info(f"batch_size: {batch_size}")

model = GraphFNOInterpolateBatched(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs, ))
lowest_test_loss = float('inf')

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        out = model(batch)  # (B, N, 2)
        
        y_pred = out
        y_dash = batch.y
        
        coor = batch.pos.float()
        flag_BCxy = batch.flag_BC_xy
        flag_BCy = batch.flag_BC_y
        flag_BCload = batch.flag_BC_load
        valid_mask = batch.valid_mask
        pde_mask = batch.pde_mask
        
        # Compute batched physics loss
        physics_loss = gf.loss(
            y_pred.float(), 
            y_dash.float(), 
            params, 
            coor, 
            flag_BCxy, 
            flag_BCload, 
            flag_BCy,
            valid_mask,
            pde_mask
        )
        
        physics_loss.backward()
        optimizer.step()
        
        train_mse += physics_loss.item()
        
    scheduler.step()
    t2 = default_timer()
    
    ttrain[ep] = train_mse / len(train_loader)
    test_l2_61 = 0.0
    plot_data = []
    
    if ep % 1 == 0:
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                
                valid_mask = batch.valid_mask
                B_curr = out.shape[0]
                
                # Unpack batch for plotting and loss computation
                for b in range(B_curr):
                    data = {}
                    vm = valid_mask[b]
                    valid_idx = (vm == 1).cpu().numpy().astype(bool)
                    
                    data['x'] = batch.x[b].cpu()
                    data['y'] = batch.y[b].cpu()
                    data['out'] = out[b].cpu()
                    data['pos'] = batch.pos[b].cpu()
                    data['flag_BC_xy'] = batch.flag_BC_xy[b].cpu()
                    data['flag_BC_y'] = batch.flag_BC_y[b].cpu()
                    data['flag_BC_load'] = batch.flag_BC_load[b].cpu()
                    data['valid_mask'] = vm.cpu()
                    data['f_bc'] = batch.f_bc[b].cpu()
                    data['par_flags'] = batch.par_flags[b].cpu()
                    plot_data.append(data)
                    
                    out_valid = out[b][valid_idx]
                    y_valid = batch.y[b][valid_idx]
                    
                    test_l2_61 += myloss(out_valid.view(1, -1), y_valid.view(1, -1)).item()
        
        test_loss[ep] = test_l2_61 / len(test_loader)
        
        current_test_loss = test_loss[ep]
        
        if current_test_loss < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")
        
        logging.info(f'{ep} time: {t2-t1:.2f}s train_mse: {train_mse / len(train_loader):.6f} test_mse: {test_l2_61 / len(test_loader):.6f}')
    
    if ep % 20 == 0:
        num_plots = min(4, len(plot_data))
        if num_plots == 0:
            continue
            
        indices = random.sample(range(len(plot_data)), num_plots)
        
        for component_idx, component_name in enumerate(['u', 'v']):
            fig, ax = plt.subplots(nrows=4, ncols=num_plots, figsize=(7.5 * num_plots, 25))
            
            if num_plots == 1:
                ax = ax.reshape(-1, 1)
            
            for col, ind in enumerate(indices):
                valid_mask_plot = plot_data[ind]['valid_mask'].numpy()
                valid_idx = np.where(valid_mask_plot == 1)[0]
                
                if len(valid_idx) == 0:
                    continue
                
                pos = plot_data[ind]['pos'].numpy()
                X = pos[valid_idx, 0]
                Y = pos[valid_idx, 1]
                
                out = plot_data[ind]['out'][valid_idx, component_idx].numpy()
                pred = out
                truth = plot_data[ind]['y'][valid_idx, component_idx].numpy()
                
                flag_BC_load = plot_data[ind]['flag_BC_load'].numpy()
                flag_BC_load_valid = flag_BC_load[valid_idx]
                
                error = (truth - pred) ** 2
                
                load_mask = flag_BC_load_valid == 1
                if np.any(load_mask):
                    u_v_BC_load = truth[load_mask]
                    x_BC_load = np.column_stack([X[load_mask], Y[load_mask]])
                else:
                    u_v_BC_load = np.array([])
                    x_BC_load = np.zeros((0, 2))
                
                ax[0, col].scatter(X, Y, s=0.5, c='grey', alpha=0.5)
                if len(x_BC_load) > 0:
                    pic0 = ax[0, col].scatter(x_BC_load[:, 0], x_BC_load[:, 1], c=u_v_BC_load, s=50, cmap='RdBu_r')
                    fig.colorbar(pic0, ax=ax[0, col]).ax.tick_params(labelsize=20)
                ax[0, col].set_xticks([])
                ax[0, col].set_yticks([])
                ax[0, col].set_aspect('equal')
                
                pic1 = ax[1, col].scatter(X, Y, c=truth, cmap='RdBu_r')
                fig.colorbar(pic1, ax=ax[1, col]).ax.tick_params(labelsize=20)
                ax[1, col].set_xticks([])
                ax[1, col].set_yticks([])
                ax[1, col].set_aspect('equal')
                
                pic2 = ax[2, col].scatter(X, Y, c=pred, cmap='RdBu_r')
                fig.colorbar(pic2, ax=ax[2, col]).ax.tick_params(labelsize=20)
                ax[2, col].set_xticks([])
                ax[2, col].set_yticks([])
                ax[2, col].set_aspect('equal')
                
                pic3 = ax[3, col].scatter(X, Y, c=error, cmap='RdBu_r')
                fig.colorbar(pic3, ax=ax[3, col]).ax.tick_params(labelsize=20)
                ax[3, col].set_xticks([])
                ax[3, col].set_yticks([])
                ax[3, col].set_aspect('equal')
            
            row_titles = ['Input Load', 'Ground Truth', 'Prediction', 'Error']
            for row, title in enumerate(row_titles):
                ax[row, 0].set_ylabel(title, fontdict={'fontsize': 24, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)
            
            testloss = test_l2_61 / len(test_loader)
            
            plt.tight_layout()
            plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}_{component_name}.pdf', dpi=300, bbox_inches='tight')
            plt.close()


""" For saving the trained model and prediction data """
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions, 'train_loss_batched_v2.mat'), mdict={'train_loss': train_loss.numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_batched_v2.mat'), mdict={'test_loss': test_loss.numpy()})
