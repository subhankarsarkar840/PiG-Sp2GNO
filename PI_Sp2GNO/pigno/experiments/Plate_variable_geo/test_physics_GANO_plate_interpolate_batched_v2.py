"""
Testing script for Plate GANO with interpolation (batched version).
Loads a pretrained model and evaluates on test data.

Error visualization: Normalized pointwise percentage error
    error = sqrt((pred - gt)^2 / pred^2) * 100 = |pred - gt| / |pred| * 100
    
Numerical stability: Uses epsilon to avoid division by zero.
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
from utils.utilities import *
from utils.plate_GANO.plate_gano_dataset_interpolate import PlateGANODataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============== Configuration ==============
# Path to pretrained model
MODEL_PATH = '/home/subhankar/PI-Sp2GNO_review_1_changing/PI_Sp2GNO/pigno/experiments/Plate_variable_geo/logs/training_logs_2026-01-30_13-04-14/model.pt'

# Data configuration
data_path = '../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat'
ntrain = 450
ntest = 50
k = 20  # KNN for graph construction

# Model hyperparameters (must match training)
num_wavelet_layers = 6
width = 64
num_of_frequency_to_learn = 64

# Output directory
output_dir = os.path.dirname(MODEL_PATH)
plots_dir = os.path.join(output_dir, 'test_plots')
os.makedirs(plots_dir, exist_ok=True)

print(f"Loading model from: {MODEL_PATH}")
print(f"Saving plots to: {plots_dir}")

# ============== Data Loading ==============
# Load dataset (non-batched, padding happens in collate function)
dataset = PlateGANODataset(data_path, ntrain, ntest, k, 'Plate_GANO_interpolate')

test_indices = [i for i in range(ntrain, ntrain + ntest)]
test_dataset = Subset(dataset, test_indices)


def collate_padded(batch_list):
    """
    Collate function that pads variable size graphs to the maximum size in the batch.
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
    
    # Edge tensors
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
        
        # Handle edges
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
        'edge_index': edge_index_padded,
        'edge_weight': edge_weight_padded,
        'edge_dist': edge_dist_padded,
    }
    
    return batch_data


def compute_normalized_percentage_error(pred, gt, eps=1e-8, max_pct=100.0, gt_threshold=1e-3):
    """
    Compute normalized pointwise percentage error with intelligent handling of zero GT regions.

    For non-zero GT regions (|gt| >= gt_threshold):
        error = |pred - gt| / |gt| * 100 (standard percentage error)

    For zero GT regions (|gt| < gt_threshold):
        These nodes are masked and excluded from visualization.
        They're typically holes or boundary regions where GT = 0.

    Args:
        pred: Predicted values (numpy array)
        gt: Ground truth values (numpy array)
        eps: Small value for numerical stability (not used in denominator)
        max_pct: Max percentage for clipping (default 100)
        gt_threshold: Threshold below which GT is considered zero (default 1e-6)

    Returns:
        Tuple of (normalized_error, valid_mask) where:
        - normalized_error: Percentage error (0-max_pct scale, clipped)
        - valid_mask: Boolean mask indicating non-zero GT regions
    """
    # Identify valid (non-zero GT) regions
    valid_mask = np.abs(gt) >= gt_threshold

    # Initialize error array
    normalized_error = np.zeros_like(pred, dtype=float)

    # For valid regions: standard percentage error
    if np.any(valid_mask):
        abs_diff = np.abs(pred[valid_mask] - gt[valid_mask])
        normalized_error[valid_mask] = (abs_diff / np.abs(gt[valid_mask])) * 100.0
        normalized_error[valid_mask] = np.clip(normalized_error[valid_mask], 0, max_pct)

    # For invalid regions (zero GT): set to 0 (will be masked in visualization)
    normalized_error[~valid_mask] = 0.0

    return normalized_error, valid_mask


# Create data loader
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_padded)

N = dataset.N

# ============== Model Loading ==============
print(f"\nInitializing model...")
model = GraphFNOInterpolateBatched(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)

print(f"Loading pretrained weights...")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print(f"Model loaded successfully!")

# ============== Loss Function ==============
myloss = LpLoss(size_average=False)

# ============== Testing ==============
print(f"\n{'='*60}")
print(f"Starting evaluation on {len(test_loader)} test samples...")
print(f"{'='*60}\n")

test_l2_total = 0.0
test_mse_total = 0.0
plot_data = []

with torch.no_grad():
    for batch_idx, batch in enumerate(test_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        out = model(batch)
        
        valid_mask = batch.valid_mask
        B_curr = out.shape[0]
        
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
            data['sample_idx'] = batch_idx
            plot_data.append(data)
            
            out_valid = out[b][valid_idx]
            y_valid = batch.y[b][valid_idx]
            
            # L2 relative error
            l2_error = myloss(out_valid.view(1, -1), y_valid.view(1, -1)).item()
            test_l2_total += l2_error
            
            # MSE
            mse = F.mse_loss(out_valid, y_valid).item()
            test_mse_total += mse
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Sample {batch_idx + 1}/{len(test_loader)}: L2 = {l2_error:.6f}, MSE = {mse:.6e}")

# Compute average metrics
avg_l2 = test_l2_total / len(test_loader)
avg_mse = test_mse_total / len(test_loader)

print(f"\n{'='*60}")
print(f"TEST RESULTS")
print(f"{'='*60}")
print(f"  Average L2 Relative Error: {avg_l2:.6f}")
print(f"  Average MSE: {avg_mse:.6e}")
print(f"{'='*60}\n")

# ============== Plotting ==============
print("Generating plots...")

# Plot only 4 random samples (like training script)
num_plots = min(4, len(plot_data))
samples_to_plot = random.sample(range(len(plot_data)), num_plots)

for sample_idx in samples_to_plot:
    data = plot_data[sample_idx]
    
    valid_mask_plot = data['valid_mask'].numpy()
    valid_idx = np.where(valid_mask_plot == 1)[0]
    
    if len(valid_idx) == 0:
        continue
    
    pos = data['pos'].numpy()
    X = pos[valid_idx, 0]
    Y = pos[valid_idx, 1]
    
    for component_idx, component_name in enumerate(['u', 'v']):
        pred = data['out'][valid_idx, component_idx].numpy()
        truth = data['y'][valid_idx, component_idx].numpy()
        
        # Compute normalized percentage error with zero-GT handling
        normalized_error, valid_error_mask = compute_normalized_percentage_error(pred, truth)
        
        # Get boundary load for input visualization
        flag_BC_load = data['flag_BC_load'].numpy()
        flag_BC_load_valid = flag_BC_load[valid_idx]
        
        load_mask = flag_BC_load_valid == 1
        if np.any(load_mask):
            u_v_BC_load = truth[load_mask]
            x_BC_load = np.column_stack([X[load_mask], Y[load_mask]])
        else:
            u_v_BC_load = np.array([])
            x_BC_load = np.zeros((0, 2))
        
        # Create figure with 4 subplots
        fig, ax = plt.subplots(nrows=1, ncols=4, figsize=(24, 5))
        
        # 1. Input (boundary load)
        ax[0].scatter(X, Y, s=2, c='grey', alpha=0.3)
        if len(x_BC_load) > 0:
            pic0 = ax[0].scatter(x_BC_load[:, 0], x_BC_load[:, 1], c=u_v_BC_load, s=50, cmap='RdBu_r')
            fig.colorbar(pic0, ax=ax[0]).ax.tick_params(labelsize=14)
        ax[0].set_title('Input (Boundary Load)', fontsize=16, fontweight='bold')
        ax[0].set_xticks([])
        ax[0].set_yticks([])
        ax[0].set_aspect('equal')
        
        # 2. Ground Truth
        pic1 = ax[1].scatter(X, Y, c=truth, s=3, cmap='RdBu_r')
        cbar1 = fig.colorbar(pic1, ax=ax[1])
        cbar1.ax.tick_params(labelsize=14)
        ax[1].set_title('Ground Truth', fontsize=16, fontweight='bold')
        ax[1].set_xticks([])
        ax[1].set_yticks([])
        ax[1].set_aspect('equal')
        
        # 3. Prediction
        pic2 = ax[2].scatter(X, Y, c=pred, s=3, cmap='RdBu_r')
        cbar2 = fig.colorbar(pic2, ax=ax[2])
        cbar2.ax.tick_params(labelsize=14)
        ax[2].set_title('Prediction', fontsize=16, fontweight='bold')
        ax[2].set_xticks([])
        ax[2].set_yticks([])
        ax[2].set_aspect('equal')
        
        # 4. Normalized Percentage Error (with masking for zero-GT regions)
        # Plot valid regions only, gray out zero-GT regions
        error_to_plot = normalized_error.copy()
        error_to_plot[~valid_error_mask] = np.nan  # Will not be plotted
        
        pic3 = ax[3].scatter(X, Y, c='lightgray', s=3, alpha=0.3, label='Zero GT (holes)')
        pic3 = ax[3].scatter(X[valid_error_mask], Y[valid_error_mask], c=normalized_error[valid_error_mask], 
                            s=3, cmap='hot_r', vmin=0, vmax=100)
        cbar3 = fig.colorbar(pic3, ax=ax[3])
        cbar3.ax.tick_params(labelsize=14)
        cbar3.set_label('Error (%)', fontsize=14)
        ax[3].set_title('Normalized Error (%) - Gray: Zero GT regions', fontsize=16, fontweight='bold')
        ax[3].set_xticks([])
        ax[3].set_yticks([])
        ax[3].set_aspect('equal')
        
        # Compute sample-wise metrics for title (valid regions only)
        l2_sample = np.sqrt(np.sum((pred[valid_error_mask] - truth[valid_error_mask])**2)) / np.sqrt(np.sum(truth[valid_error_mask]**2))
        mse_sample = np.mean((pred[valid_error_mask] - truth[valid_error_mask])**2)
        mean_pct_error = np.mean(normalized_error[valid_error_mask])
        num_zero_gt = np.sum(~valid_error_mask)
        
        fig.suptitle(f'Sample {sample_idx + 1} - Component {component_name} | '
                     f'L2 Rel. Error: {l2_sample:.4f} | Mean % Error: {mean_pct_error:.2f}% | Zero-GT nodes: {num_zero_gt}',
                     fontsize=16, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        save_path = os.path.join(plots_dir, f'test_sample_{sample_idx + 1:03d}_{component_name}.pdf')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

print(f"\nPlotted {num_plots} samples to: {plots_dir}")

# ============== Summary Statistics ==============
# Compute aggregate error statistics across all samples
all_errors_u = []
all_errors_v = []
all_zero_gt_u = []
all_zero_gt_v = []

for data in plot_data:
    valid_mask_plot = data['valid_mask'].numpy()
    valid_idx = np.where(valid_mask_plot == 1)[0]
    
    if len(valid_idx) == 0:
        continue
    
    pred_u = data['out'][valid_idx, 0].numpy()
    truth_u = data['y'][valid_idx, 0].numpy()
    pred_v = data['out'][valid_idx, 1].numpy()
    truth_v = data['y'][valid_idx, 1].numpy()
    
    # U component
    error_u, valid_u = compute_normalized_percentage_error(pred_u, truth_u)
    all_errors_u.extend(error_u[valid_u].tolist())
    all_zero_gt_u.extend(np.abs(pred_u[~valid_u] - truth_u[~valid_u]).tolist())
    
    # V component
    error_v, valid_v = compute_normalized_percentage_error(pred_v, truth_v)
    all_errors_v.extend(error_v[valid_v].tolist())
    all_zero_gt_v.extend(np.abs(pred_v[~valid_v] - truth_v[~valid_v]).tolist())

all_errors_u = np.array(all_errors_u)
all_errors_v = np.array(all_errors_v)

all_errors_u = np.array(all_errors_u)
all_errors_v = np.array(all_errors_v)
all_zero_gt_u = np.array(all_zero_gt_u)
all_zero_gt_v = np.array(all_zero_gt_v)

print(f"\n{'='*60}")
print(f"AGGREGATE ERROR STATISTICS")
print(f"{'='*60}")

print(f"\nComponent u (Non-Zero GT regions):")
if len(all_errors_u) > 0:
    print(f"  Samples: {len(all_errors_u)} points")
    print(f"  Mean: {np.mean(all_errors_u):.2f}%")
    print(f"  Median: {np.median(all_errors_u):.2f}%")
    print(f"  Std: {np.std(all_errors_u):.2f}%")
    print(f"  Min: {np.min(all_errors_u):.2f}%")
    print(f"  Max: {np.max(all_errors_u):.2f}%")
    print(f"  95th percentile: {np.percentile(all_errors_u, 95):.2f}%")
else:
    print(f"  No valid non-zero GT points")

print(f"\nComponent u (Zero GT regions - Absolute Error):")
if len(all_zero_gt_u) > 0:
    print(f"  Samples: {len(all_zero_gt_u)} points (holes/boundaries)")
    print(f"  Mean abs error: {np.mean(all_zero_gt_u):.6e}")
    print(f"  Median abs error: {np.median(all_zero_gt_u):.6e}")
    print(f"  Std abs error: {np.std(all_zero_gt_u):.6e}")
    print(f"  Max abs error: {np.max(all_zero_gt_u):.6e}")
else:
    print(f"  No zero GT points")

print(f"\nComponent v (Non-Zero GT regions):")
if len(all_errors_v) > 0:
    print(f"  Samples: {len(all_errors_v)} points")
    print(f"  Mean: {np.mean(all_errors_v):.2f}%")
    print(f"  Median: {np.median(all_errors_v):.2f}%")
    print(f"  Std: {np.std(all_errors_v):.2f}%")
    print(f"  Min: {np.min(all_errors_v):.2f}%")
    print(f"  Max: {np.max(all_errors_v):.2f}%")
    print(f"  95th percentile: {np.percentile(all_errors_v, 95):.2f}%")
else:
    print(f"  No valid non-zero GT points")

print(f"\nComponent v (Zero GT regions - Absolute Error):")
if len(all_zero_gt_v) > 0:
    print(f"  Samples: {len(all_zero_gt_v)} points (holes/boundaries)")
    print(f"  Mean abs error: {np.mean(all_zero_gt_v):.6e}")
    print(f"  Median abs error: {np.median(all_zero_gt_v):.6e}")
    print(f"  Std abs error: {np.std(all_zero_gt_v):.6e}")
    print(f"  Max abs error: {np.max(all_zero_gt_v):.6e}")
else:
    print(f"  No zero GT points")

# Save results to file
results = {
    'avg_l2_error': avg_l2,
    'avg_mse': avg_mse,
    'mean_pct_error_u': np.mean(all_errors_u),
    'mean_pct_error_v': np.mean(all_errors_v),
    'median_pct_error_u': np.median(all_errors_u),
    'median_pct_error_v': np.median(all_errors_v),
    'std_pct_error_u': np.std(all_errors_u),
    'std_pct_error_v': np.std(all_errors_v),
}

results_path = os.path.join(output_dir, 'test_results.mat')
scipy.io.savemat(results_path, results)
print(f"\nResults saved to: {results_path}")

print(f"\n{'='*60}")
print(f"Testing completed successfully!")
print(f"{'='*60}")
