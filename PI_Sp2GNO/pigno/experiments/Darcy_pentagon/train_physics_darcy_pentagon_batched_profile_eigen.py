"""
Profiling version of train_physics_darcy_pentagon_batched.py

This script is designed to profile the eigenvalue decomposition cost during forward pass.
During TEST INFERENCE:
- Eigenvectors (U) are computed ON-THE-FLY instead of using precomputed values
- Detailed timing breakdown is provided:
  1. Total forward pass time
  2. Laplacian construction time  
  3. Eigenvalue decomposition time
  4. GNN forward pass time (excluding eigen computation)

This helps understand the computational bottleneck for real-world deployment
where precomputed eigenvectors are not available.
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
from models.darcy_pentagon.Sp2GNO_frigate_variable_nodes_true_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Darcy_pentagon import gradfree_fun_batched as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.Darcy_pentagon.darcy_penta_dataset_non_padded import DarcyPentagonDataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import get_laplacian
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
import random
import time


torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Darcy_pentagon_profile_eigen')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Darcy/Darcy_DG.mat'

ntrain = 10
ntest = 10

# True batching - process multiple graphs per forward pass
batch_size = 2
learning_rate = 0.001
epochs = 25

k = 15


dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, 'Darcy_pentagon')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)


def truncated_eigen_decomposition_cuda(L, k1=64):
    """
    Truncated eigenvalue decomposition using LOBPCG.
    Works on both CPU and CUDA sparse tensors.
    """
    lambdas_low, U_low = torch.lobpcg(L, k=k1, largest=False, tol=1E-3)
    return lambdas_low, U_low


def compute_eigenvectors_on_the_fly(pos, edge_index, edge_dist, num_freq, device):
    """
    Compute Laplacian and eigenvectors on-the-fly during forward pass.
    
    Args:
        pos: (B, N, 2) - node positions for the batch
        edge_index: (2, E) - concatenated edge indices with batch offsets
        edge_dist: (E,) - edge distances
        num_freq: number of eigenvectors to compute
        device: cuda/cpu device
    
    Returns:
        U_batch: (B, max_N, num_freq) - eigenvector matrices
        timing_info: dict with timing breakdown
    """
    batch_size = pos.shape[0]
    max_nodes = pos.shape[1]
    
    timing_info = {
        'laplacian_times': [],
        'eigen_times': [],
        'total_eigen_time': 0
    }
    
    U_batch = torch.zeros(batch_size, max_nodes, num_freq, device=device)
    
    total_start = time.time()
    
    for b in range(batch_size):
        # Extract edges for this sample (edges are offset by b * max_nodes)
        offset = b * max_nodes
        mask = (edge_index[0] >= offset) & (edge_index[0] < offset + max_nodes)
        
        # Get edges for this sample and remove offset
        sample_edges = edge_index[:, mask] - offset
        sample_dists = edge_dist[mask]
        
        # Find actual number of nodes (non-padded)
        # We use the maximum node index in the edges
        if sample_edges.shape[1] > 0:
            actual_num_nodes = max(sample_edges.max().item() + 1, 1)
        else:
            actual_num_nodes = max_nodes
        
        # Compute Laplacian
        lap_start = time.time()
        L_norm_index, L_norm_values = get_laplacian(sample_edges, normalization='sym', num_nodes=actual_num_nodes)
        L_norm = torch.sparse_coo_tensor(
            indices=L_norm_index, 
            values=L_norm_values, 
            size=[actual_num_nodes, actual_num_nodes]
        ).to(device)
        lap_time = time.time() - lap_start
        timing_info['laplacian_times'].append(lap_time)
        
        # Compute eigenvectors using LOBPCG
        eigen_start = time.time()
        try:
            # Use k1 eigenvectors (smallest eigenvalues)
            k_eig = min(num_freq, actual_num_nodes - 1)
            if k_eig > 0:
                lambdas, U = truncated_eigen_decomposition_cuda(L_norm, k1=k_eig)
                # Pad U to match num_freq if needed
                if U.shape[1] < num_freq:
                    U_padded = torch.zeros(actual_num_nodes, num_freq, device=device)
                    U_padded[:, :U.shape[1]] = U
                    U = U_padded
            else:
                U = torch.zeros(actual_num_nodes, num_freq, device=device)
        except Exception as e:
            print(f"Eigendecomposition failed for sample {b}: {e}")
            U = torch.zeros(actual_num_nodes, num_freq, device=device)
        
        eigen_time = time.time() - eigen_start
        timing_info['eigen_times'].append(eigen_time)
        
        # Store in batch (pad to max_nodes)
        U_batch[b, :actual_num_nodes, :] = U[:, :num_freq]
    
    timing_info['total_eigen_time'] = time.time() - total_start
    
    return U_batch, timing_info


def collate_padded(batch_list):
    """
    Collate function that pads variable size graphs to the maximum size in the batch.
    Same approach as train_physics_darcy_pentagon_interpolate_batched.py
    """
    
    # 1. Find max number of nodes in this batch
    max_nodes = 0
    max_par_nodes = 0
    for item in batch_list:
        max_nodes = max(max_nodes, item['pos'].shape[0])
        max_par_nodes = max(max_par_nodes, item['par_flags'].shape[0])
        
    batch_size = len(batch_list)
    
    # Determine shapes from first item
    item0 = batch_list[0]
    
    # x is coordinates (2D) for non-padded dataset
    x_dim = item0['x'].shape[1] if len(item0['x'].shape) > 1 else 2
    U_dim = item0['U'].shape[1]
    lif_dim = item0['lifshitz_embedding'].shape[1]
    
    x_padded = torch.zeros(batch_size, max_nodes, x_dim)
    y_padded = torch.zeros(batch_size, max_nodes)
    pos_padded = torch.zeros(batch_size, max_nodes, 2)
    U_padded = torch.zeros(batch_size, max_nodes, U_dim)
    BC_flags_padded = torch.full((batch_size, max_nodes), -1.0)  # -1 for padded
    lif_padded = torch.zeros(batch_size, max_nodes, lif_dim)
    
    # par_flags and f_bc have different shape (max_par_nodes, 3)
    par_flags_dim = item0['par_flags'].shape[1] if len(item0['par_flags'].shape) > 1 else 1
    f_bc_dim = item0['f_bc'].shape[1] if len(item0['f_bc'].shape) > 1 else 1
    par_flags_padded = torch.zeros(batch_size, max_par_nodes, par_flags_dim)
    f_bc_padded = torch.zeros(batch_size, max_par_nodes, f_bc_dim)
    
    edge_indices = []
    edge_weights = []
    
    for i, item in enumerate(batch_list):
        num_nodes = item['pos'].shape[0]
        num_par_nodes = item['par_flags'].shape[0]
        
        # Copy data - handle both tensor and numpy inputs
        x_data = item['x'] if isinstance(item['x'], torch.Tensor) else torch.tensor(item['x'])
        if len(x_data.shape) == 1:
            x_data = x_data.unsqueeze(-1)
        x_padded[i, :num_nodes, :x_data.shape[1]] = x_data.float()
        
        y_data = item['y'] if isinstance(item['y'], torch.Tensor) else torch.tensor(item['y'])
        y_padded[i, :num_nodes] = y_data.flatten().float()
        
        pos_data = item['pos'] if isinstance(item['pos'], torch.Tensor) else torch.tensor(item['pos'])
        pos_padded[i, :num_nodes, :] = pos_data.float()
        
        U_data = item['U'] if isinstance(item['U'], torch.Tensor) else torch.tensor(item['U'])
        U_padded[i, :num_nodes, :] = U_data.float()
        
        BC_data = item['BC_flags'] if isinstance(item['BC_flags'], torch.Tensor) else torch.tensor(item['BC_flags'])
        BC_flags_padded[i, :num_nodes] = BC_data.flatten().float()
        
        lif_data = item['lifshitz_embedding'] if isinstance(item['lifshitz_embedding'], torch.Tensor) else torch.tensor(item['lifshitz_embedding'])
        lif_padded[i, :num_nodes, :] = lif_data.float()
        
        # par_flags and f_bc
        par_data = item['par_flags'] if isinstance(item['par_flags'], torch.Tensor) else torch.tensor(item['par_flags'])
        par_flags_padded[i, :num_par_nodes, :] = par_data.float()
        
        f_bc_data = item['f_bc'] if isinstance(item['f_bc'], torch.Tensor) else torch.tensor(item['f_bc'])
        f_bc_padded[i, :num_par_nodes, :] = f_bc_data.float()
        
        # Handle edges - offset by i * max_nodes for flattened processing
        offset = i * max_nodes
        edges = item['edge_index'] if isinstance(item['edge_index'], torch.Tensor) else torch.tensor(item['edge_index'])
        edge_indices.append(edges + offset)
        
        dists = item['edge_dist'] if isinstance(item['edge_dist'], torch.Tensor) else torch.tensor(item['edge_dist'])
        edge_weights.append(dists)
        
    # Concatenate edges
    edge_index_concat = torch.cat(edge_indices, dim=1)
    edge_weight_concat = torch.cat(edge_weights, dim=0)
    
    # Create Data object
    batch_data = Data()
    batch_data.x = x_padded
    batch_data.y = y_padded
    batch_data.pos = pos_padded
    batch_data.U = U_padded
    batch_data.BC_flags = BC_flags_padded
    batch_data.par_flags = par_flags_padded
    batch_data.f_bc = f_bc_padded
    batch_data.lifshitz_embedding = lif_padded
    batch_data.edge_index = edge_index_concat
    batch_data.edge_weight = edge_weight_concat
    batch_data.edge_dist = edge_weight_concat
    
    return batch_data


train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_padded)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_padded)

#====================== optimizable parameters ======================
# SAME as non-batched version
num_wavelet_layers = 4
width = 64
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65
#===================================================================

N = dataset.N

logging.info("================training started ===================")
logging.info(f"dataset_name : Darcy Pentagon PROFILING EIGEN")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")
logging.info(f"batch_size: {batch_size}")

# Use TRUE Batched model with PI_GANO encoder
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs,))
lowest_test_loss = float('inf')

# Use Batched GradFree for physics loss
gf = gradfree_fun.gradientfree().cuda()


def forward_with_on_the_fly_eigen(model, batch, num_freq, device):
    """
    Forward pass that computes eigenvectors on-the-fly instead of using precomputed.
    Returns output and detailed timing breakdown.
    """
    total_start = time.time()
    
    # Step 1: Compute eigenvectors on-the-fly
    pos = batch.x.float()  # (B, N, 2)
    edge_index = batch.edge_index
    edge_dist = batch.edge_dist
    
    U_computed, eigen_timing = compute_eigenvectors_on_the_fly(
        pos.cpu(), edge_index.cpu(), edge_dist.cpu(), num_freq, device
    )
    
    # Replace precomputed U with on-the-fly computed U
    batch.U = U_computed.to(device)
    
    # Step 2: Run the rest of the forward pass
    gnn_start = time.time()
    out = model(batch)
    gnn_time = time.time() - gnn_start
    
    total_time = time.time() - total_start
    
    timing = {
        'total_forward_time': total_time,
        'total_eigen_time': eigen_timing['total_eigen_time'],
        'laplacian_times': eigen_timing['laplacian_times'],
        'eigen_decomp_times': eigen_timing['eigen_times'],
        'gnn_forward_time': gnn_time,
        'eigen_percentage': (eigen_timing['total_eigen_time'] / total_time) * 100
    }
    
    return out, timing


# ==================== TRAINING PHASE ====================
# Training uses precomputed eigenvectors (normal operation)

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0

    for i, batch in enumerate(train_loader):
        
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass - model returns (B, max_N, 1)
        out = model(batch)
        
        # Loss calculation - batched physics loss
        y_pred = out  # (B, max_N, 1)
        y_dash = batch.y.unsqueeze(-1)  # (B, max_N, 1)
        x_f_train = batch.x  # (B, max_N, 2) - coordinates
        BC_flags = batch.BC_flags  # (B, max_N)
        
        # Physics loss handles batching and padding internally
        physics_loss = gf.loss(y_pred.float(), y_dash.float(), x_f_train.float(), BC_flags)
        
        physics_loss.backward()
        optimizer.step()

        train_mse += physics_loss.item()

    scheduler.step()
    t2 = default_timer()

    ttrain[ep] = train_mse / len(train_loader)
    test_l2_61 = 0.0
    plot_data = []
    
    # ==================== TEST PHASE WITH PROFILING ====================
    # Test phase: Compare precomputed vs on-the-fly eigenvectors
    
    if ep % 1 == 0:
        with torch.no_grad():
            
            # Collect timing statistics
            precomputed_times = []
            on_the_fly_times = []
            eigen_times_detailed = []
            
            for batch_idx, batch in enumerate(test_loader):
                batch = batch.to(device)
                
                # ========== PROFILE 1: Using precomputed eigenvectors ==========
                torch.cuda.synchronize() if device.type == 'cuda' else None
                precomp_start = time.time()
                out_precomputed = model(batch)
                torch.cuda.synchronize() if device.type == 'cuda' else None
                precomp_time = time.time() - precomp_start
                precomputed_times.append(precomp_time)
                
                # ========== PROFILE 2: Computing eigenvectors on-the-fly ==========
                # Make a copy of batch to avoid modifying original
                batch_copy = Data()
                for key in batch.keys():
                    setattr(batch_copy, key, getattr(batch, key).clone() if hasattr(getattr(batch, key), 'clone') else getattr(batch, key))
                batch_copy = batch_copy.to(device)
                
                torch.cuda.synchronize() if device.type == 'cuda' else None
                out_on_the_fly, timing_info = forward_with_on_the_fly_eigen(
                    model, batch_copy, num_of_frequency_to_learn, device
                )
                torch.cuda.synchronize() if device.type == 'cuda' else None
                on_the_fly_times.append(timing_info['total_forward_time'])
                eigen_times_detailed.append(timing_info)
                
                # Use precomputed results for accuracy calculation
                out = out_precomputed
                
                # Unpack batch for plotting and loss computation
                B_curr = out.shape[0]
                for b in range(B_curr):
                    # Unpad using BC_flags
                    flags = batch.BC_flags[b]
                    valid_mask = flags != -1
                    
                    # Unpad par_flags/f_bc
                    par_valid_mask = batch.par_flags[b].sum(dim=-1) != 0
                    
                    data_item = {}
                    data_item['x'] = batch.x[b][valid_mask]
                    data_item['y'] = batch.y[b][valid_mask]
                    data_item['out'] = out[b][valid_mask]
                    data_item['BC_flags'] = batch.BC_flags[b][valid_mask]
                    data_item['f_bc'] = batch.f_bc[b][par_valid_mask]
                    plot_data.append(data_item)
                
                    test_l2_61 += myloss(out[b][valid_mask].view(1, -1),
                                        batch.y[b][valid_mask].view(1, -1)).item()
            
            # ========== PRINT PROFILING RESULTS ==========
            if ep % 20 == 0:  # Print detailed stats every 20 epochs
                print("\n" + "="*80)
                print(f"EPOCH {ep} - EIGENVALUE DECOMPOSITION PROFILING RESULTS")
                print("="*80)
                
                avg_precomp = np.mean(precomputed_times)
                avg_on_the_fly = np.mean(on_the_fly_times)
                
                avg_eigen_time = np.mean([t['total_eigen_time'] for t in eigen_times_detailed])
                avg_gnn_time = np.mean([t['gnn_forward_time'] for t in eigen_times_detailed])
                avg_eigen_percent = np.mean([t['eigen_percentage'] for t in eigen_times_detailed])
                
                avg_laplacian_time = np.mean([np.mean(t['laplacian_times']) for t in eigen_times_detailed])
                avg_decomp_time = np.mean([np.mean(t['eigen_decomp_times']) for t in eigen_times_detailed])
                
                print(f"\n--- Per-batch Average Timing (over {len(test_loader)} test batches) ---")
                print(f"  With PRECOMPUTED eigenvectors:  {avg_precomp*1000:.2f} ms")
                print(f"  With ON-THE-FLY eigenvectors:   {avg_on_the_fly*1000:.2f} ms")
                print(f"  Slowdown factor:                {avg_on_the_fly/avg_precomp:.2f}x")
                
                print(f"\n--- Eigenvalue Decomposition Breakdown (ON-THE-FLY) ---")
                print(f"  Total eigen computation time:   {avg_eigen_time*1000:.2f} ms")
                print(f"    - Laplacian construction:     {avg_laplacian_time*1000:.2f} ms")
                print(f"    - LOBPCG eigen decomposition: {avg_decomp_time*1000:.2f} ms")
                print(f"  GNN forward pass time:          {avg_gnn_time*1000:.2f} ms")
                
                print(f"\n--- CRITICAL METRIC ---")
                print(f"  Eigen decomposition percentage: {avg_eigen_percent:.1f}% of total forward pass")
                print("="*80 + "\n")
                
                logging.info(f"Epoch {ep}: Precomp={avg_precomp*1000:.2f}ms, OnTheFly={avg_on_the_fly*1000:.2f}ms, EigenPercent={avg_eigen_percent:.1f}%")
                

        test_loss[ep] = test_l2_61 / len(test_dataset)

        # Save model if test loss improves
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")

        logging.info(f'{ep} time: {t2-t1:.2f}s train_mse: {train_mse / len(train_loader):.6f} test_mse: {test_l2_61 / len(test_dataset):.6f}')
    
    
    if ep % 20 == 0:
        # Plotting
        num_plots = min(4, len(plot_data))
        indices = random.sample(range(len(plot_data)), num_plots)
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))

        for col, ind in enumerate(indices):
            coors = plot_data[ind]['x'].cpu()
            X, Y = coors[:, 0].detach().cpu().numpy(), coors[:, 1].detach().cpu().numpy()
            
            out_val = plot_data[ind]['out']
            f_bc = plot_data[ind]['f_bc'][..., 2].cpu().numpy()
            BC_flags_plot = plot_data[ind]['BC_flags'].cpu().numpy()

            x_BC = coors[np.where(BC_flags_plot == 1)[0], :].float().cpu().numpy()
            len_BC = x_BC.shape[0]

            pred = out_val.view(-1).detach().cpu().numpy()
            truth = plot_data[ind]['y'].view(-1).detach().cpu().numpy()
            error = (truth - pred) ** 2
            
            vmin, vmax = truth.min(), truth.max()
            
            pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')
            if len_BC > 0 and len(f_bc) >= len_BC:
                pic01 = ax[0, col].scatter(x_BC[:, 0], x_BC[:, 1], c=f_bc[:len_BC], s=2, cmap='RdBu_r')
                cbar0 = fig.colorbar(pic01, ax=ax[0, col])
                cbar0.ax.tick_params(labelsize=20)

            triang = matplotlib.tri.Triangulation(X, Y)
            flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()
            final_mask = flat_mask
            triang.set_mask(final_mask)

            pic1 = ax[1, col].tripcolor(triang, truth, cmap='RdBu_r', shading='gouraud')
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=20)

            pic2 = ax[2, col].tripcolor(triang, pred, cmap='RdBu_r', shading='gouraud')
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=20)

            pic3 = ax[3, col].tripcolor(triang, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=20)

            for row in range(4):
                ax[row, col].set_xticks([])
                ax[row, col].set_yticks([])

        row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        plt.tight_layout()
        testloss = test_loss[ep]
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()


# ==================== FINAL PROFILING SUMMARY ====================
print("\n" + "="*80)
print("FINAL EIGENVALUE DECOMPOSITION PROFILING SUMMARY")
print("="*80)

# Run final profiling with more samples
model.eval()
final_precomp_times = []
final_on_the_fly_times = []
final_eigen_times = []
final_laplacian_times = []
final_decomp_times = []
final_gnn_times = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        
        # Precomputed timing
        torch.cuda.synchronize() if device.type == 'cuda' else None
        start = time.time()
        _ = model(batch)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        final_precomp_times.append(time.time() - start)
        
        # On-the-fly timing
        batch_copy = Data()
        for key in batch.keys():
            setattr(batch_copy, key, getattr(batch, key).clone() if hasattr(getattr(batch, key), 'clone') else getattr(batch, key))
        batch_copy = batch_copy.to(device)
        
        _, timing = forward_with_on_the_fly_eigen(model, batch_copy, num_of_frequency_to_learn, device)
        final_on_the_fly_times.append(timing['total_forward_time'])
        final_eigen_times.append(timing['total_eigen_time'])
        final_laplacian_times.extend(timing['laplacian_times'])
        final_decomp_times.extend(timing['eigen_decomp_times'])
        final_gnn_times.append(timing['gnn_forward_time'])

print(f"\n--- Final Statistics (over {len(test_loader)} test batches, batch_size={batch_size}) ---")
print(f"  Average forward pass with PRECOMPUTED eigenvectors: {np.mean(final_precomp_times)*1000:.2f} ± {np.std(final_precomp_times)*1000:.2f} ms")
print(f"  Average forward pass with ON-THE-FLY eigenvectors:  {np.mean(final_on_the_fly_times)*1000:.2f} ± {np.std(final_on_the_fly_times)*1000:.2f} ms")
print(f"  Slowdown factor: {np.mean(final_on_the_fly_times)/np.mean(final_precomp_times):.2f}x")

print(f"\n--- Eigenvalue Decomposition Breakdown (per sample in batch) ---")
print(f"  Laplacian construction:     {np.mean(final_laplacian_times)*1000:.2f} ± {np.std(final_laplacian_times)*1000:.2f} ms")
print(f"  LOBPCG eigen decomposition: {np.mean(final_decomp_times)*1000:.2f} ± {np.std(final_decomp_times)*1000:.2f} ms")
print(f"  Total eigen per batch:      {np.mean(final_eigen_times)*1000:.2f} ± {np.std(final_eigen_times)*1000:.2f} ms")
print(f"  GNN forward pass:           {np.mean(final_gnn_times)*1000:.2f} ± {np.std(final_gnn_times)*1000:.2f} ms")

eigen_percent = (np.mean(final_eigen_times) / np.mean(final_on_the_fly_times)) * 100
gnn_percent = (np.mean(final_gnn_times) / np.mean(final_on_the_fly_times)) * 100

print(f"\n--- CRITICAL DEPLOYMENT METRICS ---")
print(f"  Eigenvalue decomposition: {eigen_percent:.1f}% of total forward pass")
print(f"  GNN computation:          {gnn_percent:.1f}% of total forward pass")
print(f"  Overhead ratio:           {np.mean(final_on_the_fly_times)/np.mean(final_precomp_times):.2f}x slower than precomputed")

print("\n--- Implications for Real-World Deployment ---")
if eigen_percent > 50:
    print(f"  WARNING: Eigenvalue decomposition dominates ({eigen_percent:.1f}%) - consider:")
    print(f"    1. Chebyshev polynomial approximation (avoids explicit decomposition)")
    print(f"    2. Pre-trained eigenvector estimation networks")
    print(f"    3. Caching for similar geometries")
    print(f"    4. GPU-accelerated eigensolvers (cuSOLVER)")
else:
    print(f"  Eigenvalue decomposition is manageable ({eigen_percent:.1f}%)")

print("="*80)

# Save profiling results
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)

# Save detailed profiling log to log.txt
log_file_path = os.path.join(log_folder, 'profiling_log.txt')
with open(log_file_path, 'w') as f:
    f.write("="*80 + "\n")
    f.write("EIGENVALUE DECOMPOSITION PROFILING RESULTS\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"Configuration:\n")
    f.write(f"  Number of test batches: {len(test_loader)}\n")
    f.write(f"  Batch size: {batch_size}\n")
    f.write(f"  Number of eigenvectors: {num_of_frequency_to_learn}\n")
    f.write(f"  Device: {device}\n\n")
    
    f.write("="*80 + "\n")
    f.write("FINAL STATISTICS\n")
    f.write("="*80 + "\n\n")
    
    f.write(f"--- Per-batch Average Timing ---\n")
    f.write(f"  Forward with PRECOMPUTED eigenvectors: {np.mean(final_precomp_times)*1000:.2f} ± {np.std(final_precomp_times)*1000:.2f} ms\n")
    f.write(f"  Forward with ON-THE-FLY eigenvectors:  {np.mean(final_on_the_fly_times)*1000:.2f} ± {np.std(final_on_the_fly_times)*1000:.2f} ms\n")
    f.write(f"  Slowdown factor: {np.mean(final_on_the_fly_times)/np.mean(final_precomp_times):.2f}x\n\n")
    
    f.write(f"--- Eigenvalue Decomposition Breakdown (per sample) ---\n")
    f.write(f"  Laplacian construction:     {np.mean(final_laplacian_times)*1000:.2f} ± {np.std(final_laplacian_times)*1000:.2f} ms\n")
    f.write(f"  LOBPCG eigen decomposition: {np.mean(final_decomp_times)*1000:.2f} ± {np.std(final_decomp_times)*1000:.2f} ms\n")
    f.write(f"  Total eigen per batch:      {np.mean(final_eigen_times)*1000:.2f} ± {np.std(final_eigen_times)*1000:.2f} ms\n")
    f.write(f"  GNN forward pass:           {np.mean(final_gnn_times)*1000:.2f} ± {np.std(final_gnn_times)*1000:.2f} ms\n\n")
    
    f.write(f"--- CRITICAL DEPLOYMENT METRICS ---\n")
    f.write(f"  Eigenvalue decomposition: {eigen_percent:.1f}% of total forward pass\n")
    f.write(f"  GNN computation:          {gnn_percent:.1f}% of total forward pass\n")
    f.write(f"  Overhead ratio:           {np.mean(final_on_the_fly_times)/np.mean(final_precomp_times):.2f}x slower than precomputed\n\n")
    
    f.write("="*80 + "\n")
    f.write("IMPLICATIONS FOR REAL-WORLD DEPLOYMENT\n")
    f.write("="*80 + "\n\n")
    if eigen_percent > 50:
        f.write(f"  WARNING: Eigenvalue decomposition dominates ({eigen_percent:.1f}%) - consider:\n")
        f.write(f"    1. Chebyshev polynomial approximation (avoids explicit decomposition)\n")
        f.write(f"    2. Pre-trained eigenvector estimation networks\n")
        f.write(f"    3. Caching for similar geometries\n")
        f.write(f"    4. GPU-accelerated eigensolvers (cuSOLVER)\n")
    else:
        f.write(f"  Eigenvalue decomposition is manageable ({eigen_percent:.1f}%)\n")
    f.write("="*80 + "\n")

print(f"\nProfiling log saved to: {log_file_path}")

# Save profiling results to CSV
import csv

# Summary CSV
summary_csv_path = os.path.join(path_predictions, 'profiling_summary.csv')
with open(summary_csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Metric', 'Mean (ms)', 'Std (ms)'])
    writer.writerow(['Precomputed Forward Pass', f'{np.mean(final_precomp_times)*1000:.2f}', f'{np.std(final_precomp_times)*1000:.2f}'])
    writer.writerow(['On-the-fly Forward Pass', f'{np.mean(final_on_the_fly_times)*1000:.2f}', f'{np.std(final_on_the_fly_times)*1000:.2f}'])
    writer.writerow(['Laplacian Construction', f'{np.mean(final_laplacian_times)*1000:.2f}', f'{np.std(final_laplacian_times)*1000:.2f}'])
    writer.writerow(['LOBPCG Eigen Decomposition', f'{np.mean(final_decomp_times)*1000:.2f}', f'{np.std(final_decomp_times)*1000:.2f}'])
    writer.writerow(['Total Eigen per Batch', f'{np.mean(final_eigen_times)*1000:.2f}', f'{np.std(final_eigen_times)*1000:.2f}'])
    writer.writerow(['GNN Forward Pass', f'{np.mean(final_gnn_times)*1000:.2f}', f'{np.std(final_gnn_times)*1000:.2f}'])
    writer.writerow([''])
    writer.writerow(['Metric', 'Value', ''])
    writer.writerow(['Eigen Decomposition Percentage', f'{eigen_percent:.1f}%', ''])
    writer.writerow(['GNN Computation Percentage', f'{gnn_percent:.1f}%', ''])
    writer.writerow(['Slowdown Factor', f'{np.mean(final_on_the_fly_times)/np.mean(final_precomp_times):.2f}x', ''])

print(f"Profiling summary CSV saved to: {summary_csv_path}")

# Detailed per-batch CSV
detailed_csv_path = os.path.join(path_predictions, 'profiling_detailed.csv')
with open(detailed_csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Batch', 'Precomputed_ms', 'OnTheFly_ms', 'Eigen_ms', 'GNN_ms'])
    for i in range(len(final_precomp_times)):
        writer.writerow([
            i,
            f'{final_precomp_times[i]*1000:.2f}',
            f'{final_on_the_fly_times[i]*1000:.2f}',
            f'{final_eigen_times[i]*1000:.2f}',
            f'{final_gnn_times[i]*1000:.2f}'
        ])

print(f"Detailed profiling CSV saved to: {detailed_csv_path}")

# Per-sample eigen breakdown CSV
sample_csv_path = os.path.join(path_predictions, 'profiling_per_sample.csv')
with open(sample_csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Sample', 'Laplacian_ms', 'EigenDecomp_ms'])
    for i in range(len(final_laplacian_times)):
        writer.writerow([
            i,
            f'{final_laplacian_times[i]*1000:.2f}',
            f'{final_decomp_times[i]*1000:.2f}'
        ])

print(f"Per-sample profiling CSV saved to: {sample_csv_path}")
