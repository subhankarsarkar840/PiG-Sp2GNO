import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.darcy_pentagon.Sp2GNO_frigate_variable_nodes_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Darcy_pentagon import gradfree_fun_batched as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.Darcy_pentagon.darcy_penta_dataset_non_padded_interpolate import DarcyPentagonDataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Darcy_pentagon_batched')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-GANO/Darcy/Darcy_DG.mat'

ntrain = 450
ntest = 50

# True batching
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
    """
    
    # 1. Find max number of nodes in this batch
    max_nodes = 0
    max_par_nodes = 0
    for item in batch_list:
        max_nodes = max(max_nodes, item['pos'].shape[0])
        max_par_nodes = max(max_par_nodes, item['par_flags'].shape[0])
        
    batch_size = len(batch_list)
    
    # 2. Prepare tensors
    # x: (B, max_nodes, feature_dim)
    # y: (B, max_nodes)
    # pos: (B, max_nodes, 2)
    # U: (B, max_nodes, max_nodes, freq) -> actually U is (N, freq) in dataset? 
    # Let's check dataset: U comes from calculate_lambdas_U... usually (N, k) or (N,N).
    # In dataset code: lambdas, U = calculate_lambdas_U_truncated_sparse...
    # U is (N, num_freq).
    # But GraphFourierLayer expects (B, N, N_freq).
    
    # BC_flags: (B, max_nodes)
    # par_flags: (B, max_par_nodes, 3) - boundary parameter flags
    # f_bc: (B, max_par_nodes, 3) - boundary parameter values
    
    # edge_index: Needs to be concatenated with offsets.
    # Since model uses padded x flattened as (B*max_nodes, C), 
    # offsets should be i * max_nodes.
    
    # Initialize with zeros (padding)
    # Determine shapes from first item
    item0 = batch_list[0]
    
    x_dim = item0['x'].shape[1]
    y_dim = 1 # Scalar field
    U_dim = item0['U'].shape[1] # num_freq
    lif_dim = item0['lifshitz_embedding'].shape[1]
    
    x_padded = torch.zeros(batch_size, max_nodes, x_dim)
    y_padded = torch.zeros(batch_size, max_nodes)
    pos_padded = torch.zeros(batch_size, max_nodes, 2)
    U_padded = torch.zeros(batch_size, max_nodes, U_dim)
    BC_flags_padded = torch.full((batch_size, max_nodes), -1.0) # -1 for padded
    lif_padded = torch.zeros(batch_size, max_nodes, lif_dim)
    
    # par_flags and f_bc have different shape (max_par_nodes, 3)
    par_flags_dim = item0['par_flags'].shape[1] if len(item0['par_flags'].shape) > 1 else 1
    f_bc_dim = item0['f_bc'].shape[1] if len(item0['f_bc'].shape) > 1 else 1
    par_flags_padded = torch.zeros(batch_size, max_par_nodes, par_flags_dim)
    f_bc_padded = torch.zeros(batch_size, max_par_nodes, f_bc_dim)
    
    edge_indices = []
    edge_weights = [] # dists
    
    for i, item in enumerate(batch_list):
        num_nodes = item['pos'].shape[0]
        num_par_nodes = item['par_flags'].shape[0]
        
        # Copy data
        x_padded[i, :num_nodes, :] = torch.tensor(item['x'])
        y_padded[i, :num_nodes] = torch.tensor(item['y'])
        pos_padded[i, :num_nodes, :] = torch.tensor(item['pos'])
        U_padded[i, :num_nodes, :] = torch.tensor(item['U']) # Assuming U is (N, freq)
        BC_flags_padded[i, :num_nodes] = torch.tensor(item['BC_flags'])
        lif_padded[i, :num_nodes, :] = torch.tensor(item['lifshitz_embedding'])
        
        # par_flags and f_bc use their own dimension
        par_flags_padded[i, :num_par_nodes, :] = torch.tensor(item['par_flags'])
        f_bc_padded[i, :num_par_nodes, :] = torch.tensor(item['f_bc'])
        
        # Handle edges
        # Edge index is (2, E). We offset it by i * max_nodes
        # This maps to the flattened padded tensor
        offset = i * max_nodes
        edges = item['edge_index'] + offset
        edge_indices.append(edges)
        
        dists = item['edge_dist']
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
    batch_data.edge_weight = edge_weight_concat # Used as dist
    batch_data.edge_dist = edge_weight_concat
    
    return batch_data


train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_padded)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_padded)

#====================== optimizable parameters======================
num_wavelet_layers = 4
width = 64
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65
#===================================================================

N = dataset.N # Use generic N, though N varies


logging.info("================training started ===================")

logging.info(f"dataset_name : Darcy Pentagon Batched")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

# Use Batched Model
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs, ))
lowest_test_loss = float('inf')

# Use Batched GradFree
gf = gradfree_fun.gradientfree().cuda()

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0

    for i, batch in enumerate(train_loader):
        
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        # Model returns (B, max_N, 1)
        out = model(batch) 
        
        # Loss calculation
        y_pred = out # (B, max_N, 1)
        y_dash = batch.y.unsqueeze(-1) # (B, max_N, 1)
        x_f_train = batch.pos # (B, max_N, 2)
        BC_flags = batch.BC_flags # (B, max_N)
        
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
                data={}
                batch = batch.to(device)
                out = model(batch)
                
                data['pos'] = batch.pos
                data['y'] = batch.y
                data['out'] = out
                data['BC_flags'] = batch.BC_flags
                data['f_bc'] = batch.f_bc
                
                # For plotting, we just store the first element of the batch if batch_size > 1
                # Or unpack.
                # Let's unpack the batch for plotting storage
                B_curr = out.shape[0]
                for b in range(B_curr):
                    # Unpad main mesh nodes using BC_flags
                    flags = batch.BC_flags[b]
                    valid_mask = flags != -1
                    
                    # Unpad par_flags/f_bc using par_flags (different size than main mesh)
                    # par_flags has zeros for padded entries
                    par_valid_mask = batch.par_flags[b].sum(dim=-1) != 0
                    
                    data_item = {}
                    data_item['pos'] = batch.pos[b][valid_mask]
                    data_item['y'] = batch.y[b][valid_mask]
                    data_item['out'] = out[b][valid_mask]
                    data_item['BC_flags'] = batch.BC_flags[b][valid_mask]
                    data_item['f_bc'] = batch.f_bc[b][par_valid_mask]  # Use par_valid_mask for f_bc
                    plot_data.append(data_item)
                
                    test_l2_61 += myloss(out[b][valid_mask].view(1, -1),
                                        batch.y[b][valid_mask].view(1, -1)).item()
                

        test_loss[ep] = test_l2_61 / len(test_dataset) # Average over samples

        # Save model if test loss improves
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")

        logging.info(f'{ep} time: {t2-t1} train_mse: {train_mse / len(train_loader)} test_mse: {test_l2_61 / len(test_dataset)}')
    
    
    if ep % 20 == 0:
        # Plotting
        num_plots = min(4, len(plot_data))
        indices = random.sample(range(len(plot_data)), num_plots)
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))

        for col, ind in enumerate(indices):

            coors = plot_data[ind]['pos'].cpu()
            X, Y = coors[:, 0].detach().cpu().numpy(), coors[:, 1].detach().cpu().numpy()
            
            # Get the prediction and ground truth data
            
            out_val = plot_data[ind]['out']
            f_bc = plot_data[ind]['f_bc'][...,2].cpu().numpy() # Assuming (N, 3)
            BC_flags = plot_data[ind]['BC_flags'].cpu().numpy()

            x_BC = coors[np.where(BC_flags==1)[0],:].float().cpu().numpy()
            len_BC = x_BC.shape[0]

            pred = out_val.view(-1).detach().cpu().numpy()
            truth = plot_data[ind]['y'].view(-1).detach().cpu().numpy()
            error = (truth - pred) ** 2
            
            # Determine color limits based on the truth data
            vmin, vmax = truth.min(), truth.max()
            
            # plot input coords
            pic0 = ax[0, col].scatter(X, Y, s=0.5, c='grey')

            pic01=ax[0, col].scatter(x_BC[:,0],x_BC[:,1], c= f_bc[:len_BC], s=2,cmap='RdBu_r') # Use f_bc directly?
            cbar0 = fig.colorbar(pic01, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=30)
            

            # Plot prediction
            triang = matplotlib.tri.Triangulation(X, Y)
            
            # Mask 1: Remove bad triangles (flat ones)
            flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()
            final_mask = flat_mask
            triang.set_mask(final_mask)

            # Plot truth using triangulation
            pic1 = ax[1, col].tripcolor(triang, truth, cmap='RdBu_r', shading='gouraud')
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=30)

            # Plot prediction using triangulation
            pic2 = ax[2, col].tripcolor(triang, pred, cmap='RdBu_r', shading='gouraud')
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=30)

            # Plot error using triangulation
            pic3 = ax[3, col].tripcolor(triang, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=30)
            
            ax[0, col].set_xticks([])
            ax[0, col].set_yticks([])
            ax[1, col].set_xticks([])
            ax[1, col].set_yticks([])
            ax[2, col].set_xticks([])
            ax[2, col].set_yticks([])
            ax[3, col].set_xticks([])
            ax[3, col].set_yticks([])

        # Set column-wise titles
        for col, ind in enumerate(indices):
            pass

        # Set row-wise titles
        row_titles = ['Input', 'Ground Truth', 'Prediction' , 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        # Adjust layout and save the figure
        plt.tight_layout()
        testloss = test_loss[ep]
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
    


""" For saving the trained model and prediction data """


path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions, 'train_loss_batched.mat'), mdict={'train_loss': train_loss.numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'pred_loss_batched.mat'), mdict= {'test_loss': test_loss.numpy()})

