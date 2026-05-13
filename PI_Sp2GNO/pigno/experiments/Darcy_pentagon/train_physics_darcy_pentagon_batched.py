"""
TRUE Batched version of train_physics_darcy_pentagon.py

This script processes multiple graphs in a single forward pass using padding,
matching the approach in train_physics_darcy_pentagon_interpolate_batched.py.

Key features:
1. Uses the SAME model architecture as non-batched (PI_GANO encoder, 3*width projection)
2. Uses the SAME dataset (darcy_penta_dataset_non_padded)  
3. Uses the SAME hyperparameters as non-batched
4. Processes batches in single forward pass (no gradient accumulation B)
5. Uses batched physics loss computation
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
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('Darcy_pentagon_true_batched')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Darcy/Darcy_DG.mat'

ntrain = 450
ntest = 50

# True batching - process multiple graphs per forward pass
batch_size = 8
learning_rate = 0.001
epochs = 1200

k = 15


dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, 'Darcy_pentagon')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)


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
logging.info(f"dataset_name : Darcy Pentagon TRUE BATCHED")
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
    
    if ep % 1 == 0:
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                out = model(batch)
                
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


""" For saving the trained model and prediction data """

path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions, 'train_loss_batched.mat'), mdict={'train_loss': train_loss.numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_batched.mat'), mdict={'test_loss': test_loss.numpy()})
