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
### CHOOSE BOUNDARY CONDITION IMPLEMENTATION ###
# Option 1: Mixed BC (Dirichlet on X-faces, Neumann on Y/Z-faces) - Figure 2 from paper
# from utils.darcy_3d import gradfree_fun

# Option 2: Dirichlet BC on ALL faces (original 2D Poisson style)
#from utils.darcy_3d import gradfree_fun_dirichlet as gradfree_fun 
from utils.darcy_3d import gradfree_fun_c_order as gradfree_fun 

# Option 3: AUTOGRAD-based gradient computation (NEW - for testing)
# from utils.darcy_3d.gradfree_fun_weak_form import gradfree_fun as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.darcy_3d.dataset_physics_poissons_c_order import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random


torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder('Darcy_3D_Physics_Informed')
# save_scripts(log_folder)
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')

""" Model configurations """

# Path to the directory containing permeability.npy and pressure.npy
data_path = '/home/subhankar/PI-Sp2GNO_review_1/raw_data/FV-PIFNO/Darcy_3D'
# If that path is not accessible, try the relative path found earlier
if not os.path.exists(data_path):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../raw_data/FV-PIFNO/Darcy_3D'))

ntrain = 800
ntest = 100 # Total 1000 samples

batch_size = 1
learning_rate = 0.001
epochs = 2000


k = 30 # Increased neighbors for 3D
normalized = False # Usually False for physics informed unless carefully handled

dataset = Dataset(data_path, ntrain, ntest, k, 'Darcy_3D', normalized = normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Get grid dimensions from dataset
sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = 12500

# Use the grid from dataset for physics loss gradient calculation
# Assumes all samples are on the same grid
# We can take the first sample's pos to initialize gradients
temp_data = dataset[0]
x_f_train = temp_data['pos'][0].to(device)/100.0 # (N, 3)

# Initialize gradient computation function
gf = gradfree_fun.gradientfree(x_f_train).to(device)

# Note: For autograd version, neighbor indices are not needed
# The placeholder methods are included for interface compatibility
p_index = gf.neighbour_index(x_f_train)
invp_index = gf.inverse_index(x_f_train)


#====================== optimizable parameters======================
num_wavelet_layers = 4 # Reduced layers slightly for 3D memory
width = 32
num_of_frequency_to_learn = 32 # 3D has more freqs, maybe reduce
step_size = 100
gamma = 0.65
B = 10
#===================================================================

logging.info("================training started ===================")

logging.info(f"dataset_name : Darcy_3D")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")
logging.info("Using Stochastic Projection Method for gradient Computation")

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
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
    batch_loss = 0.0
    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        out = model(batch) # (batch_size*N, 1)
        
        # Reshape out to (batch_size, sx, sy, sz)
        # Note: Dataset flattens (sx, sy, sz) in that order
        # ============ PHYSICS-INFORMED LOSS ============
        # Boundary conditions are handled inside gf.loss()
        # Current implementation: Check import at top of file
        #   - gradfree_fun: Mixed BC (Dirichlet X-faces, Neumann Y/Z-faces)
        #   - gradfree_fun_dirichlet: Dirichlet BC on all 6 faces
        
        # Prepare inputs for physics loss
        current_batch_size = out.shape[0] // N
        x_pf = batch.x.view(current_batch_size, N, 1)
        y_pf = out.view(current_batch_size, N, 1)
        y_target = batch.y.view(current_batch_size, N, 1)
        
        # Calculate complete physics loss
        # All boundary conditions are handled inside gf.loss()
        physics_loss, loss_dict = gf.loss(x_pf, y_pf, y_target, x_f_train, p_index, invp_index, sx, sy, sz)
        
        # Use physics loss for backpropagation
        l2 = physics_loss
        batch_loss += l2
        
        # Log individual loss components periodically
        if ep % 10 == 0 and i == 0:
            # Check which keys are available in loss_dict
            log_msg = f"  Loss breakdown - PDE: {loss_dict['pde_loss']:.6f}"
            if 'neumann_loss' in loss_dict:
                log_msg += f", Neumann: {loss_dict['neumann_loss']:.6f}"
            if 'dirichlet_loss' in loss_dict:
                log_msg += f", Dirichlet: {loss_dict['dirichlet_loss']:.6f}"
            if 'bc_loss' in loss_dict:
                log_msg += f", BC (all faces): {loss_dict['bc_loss']:.6f}"
            logging.info(log_msg)
        
        if (i+1)%B==0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

    scheduler.step()
    t2 = default_timer()

    ttrain[ep] = train_mse / len(train_loader)
    test_l2_61 = 0.0
    plot_data = []
    if ep % 1 == 0:
        with torch.no_grad():
            for batch in test_loader:
                data={}
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                plot_data.append(data)

                # If normalized, decode the output and target for loss calculation
                if normalized:
                    # Decode (assuming y_normalizer is available in dataset)
                    out_decoded = dataset.y_normalizer.decode(out.view(batch_size, -1))
                    y_decoded = dataset.y_normalizer.decode(batch.y.view(batch_size, -1))
                    test_l2_61 += myloss(out_decoded, y_decoded).item()
                else:
                    test_l2_61 += myloss(out.view(batch_size, -1),
                                        batch.y.view(batch_size, -1)).item()
                

        test_loss[ep] = test_l2_61 / len(test_loader)       
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            # print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)
        # else:
            # print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")
        
        t2 = default_timer()

        logging.info(f'{ep} time: {t2-t1} train_loss (physics): {train_mse / len(train_loader)} test_mse: {test_l2_61 / len(test_loader)}')
    
    
    if ep % 20 == 0:
        # ============ COMMENTED OUT: Original 2D Slice Plotting ============
        # indices = random.sample(range(len(plot_data)), min(4, len(plot_data)))
        # fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
        # 
        # # Create 2D meshgrid for slicing (middle slice in Z)
        # slice_idx = sz // 2
        # X, Y = torch.meshgrid(torch.linspace(0, 1, sx), torch.linspace(0, 1, sy))
        # X = X.numpy()
        # Y = Y.numpy()
        #
        # for col, ind in enumerate(indices):
        #     
        #     # Get the prediction and ground truth data
        #     out = plot_data[ind]['out']
        #     pred_3d = out.view(sx, sy, sz).detach().cpu().numpy()
        #     truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
        #     input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
        #     
        #     # Slice at Z = middle
        #     pred = pred_3d[:, :, slice_idx]
        #     truth = truth_3d[:, :, slice_idx]
        #     input_val = input_3d[:, :, slice_idx]
        #     
        #     error = (truth - pred) ** 2
        #     
        #     # Determine color limits based on the truth data
        #     vmin, vmax = truth.min(), truth.max()
        #     
        #     pic0 = ax[0, col].pcolormesh(X, Y, input_val, cmap='RdBu_r', shading='gouraud')
        #     cbar0 = fig.colorbar(pic0, ax=ax[0, col])
        #     cbar0.ax.tick_params(labelsize=20)
        #
        #     # Plot ground truth
        #     pic1 = ax[1, col].pcolormesh(X, Y, truth, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
        #     cbar1 = fig.colorbar(pic1, ax=ax[1, col])
        #     cbar1.ax.tick_params(labelsize=20)
        #
        #     # Plot prediction
        #     pic2 = ax[2, col].pcolormesh(X, Y, pred, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
        #     cbar2 = fig.colorbar(pic2, ax=ax[2, col])
        #     cbar2.ax.tick_params(labelsize=20)
        #
        #     # Plot error
        #     pic3 = ax[3, col].pcolormesh(X, Y, error, cmap='RdBu_r', shading='gouraud')
        #     cbar3 = fig.colorbar(pic3, ax=ax[3, col])
        #     cbar3.ax.tick_params(labelsize=20)
        #     
        #     ax[0, col].set_xticks([])
        #     ax[0, col].set_yticks([])
        #
        # # Set row-wise titles
        # row_titles = ['Input (Slice)', 'Ground Truth (Slice)', 'Prediction (Slice)' , 'Error (Slice)']
        # for row, title in enumerate(row_titles):
        #     ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)
        
        # ============ NEW: 3D Surface Plotting ============
        from mpl_toolkits.mplot3d import Axes3D
        
        indices = random.sample(range(len(plot_data)), min(4, len(plot_data)))
        fig = plt.figure(figsize=(30, 25))
        
        # Create 3D meshgrid for the full volume
        X_3d, Y_3d, Z_3d = np.meshgrid(
            np.linspace(0, 100, sx),
            np.linspace(0, 100, sy),
            np.linspace(0, 20, sz),
            indexing='ij'
        )

        for col, ind in enumerate(indices):
            # Get the prediction and ground truth data

            out = plot_data[ind]['out']
            pred_3d = out.view(sx, sy, sz).detach().cpu().numpy()
            truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
            input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
            
            error_3d = (truth_3d - pred_3d) ** 2
            
            # Use voxels to create a solid volume appearance
            z_scale = 0.2  # Compress Z-axis visually
            
            # Helper function to create voxel plot
            def plot_voxels(ax, data_3d, cmap_name, label, sample_id):
                # Create boolean array for filled voxels (all True)
                filled = np.ones(data_3d.shape, dtype=bool)
                
                # Normalize data for colors
                data_norm = (data_3d - data_3d.min()) / (data_3d.max() - data_3d.min() + 1e-10)
                
                # Create color array (RGBA) - use new colormap API
                try:
                    cmap = plt.colormaps[cmap_name]
                except (AttributeError, KeyError):
                    # Fallback for older matplotlib versions
                    cmap = plt.cm.get_cmap(cmap_name)
                colors = cmap(data_norm)
                
                # Plot voxels - create seamless volume appearance
                # Note: edgecolors parameter removed to avoid matplotlib compatibility issues
                ax.voxels(filled, facecolors=colors, alpha=0.95)
                
                # Set aspect ratio to compress Z
                ax.set_box_aspect([1, 1, z_scale])
                
                # Set labels and limits
                ax.set_xlabel('X', fontsize=12)
                ax.set_ylabel('Y', fontsize=12)
                ax.set_zlabel('Z', fontsize=10)
                ax.set_xlim(0, sx)
                ax.set_ylim(0, sy)
                ax.set_zlim(0, sz)
                
                # Set viewing angle
                ax.view_init(elev=25, azim=45)
                
                if sample_id is not None:
                    ax.set_title(f'Sample {sample_id}', fontsize=14)
                
                # Add colorbar
                norm = plt.Normalize(vmin=data_3d.min(), vmax=data_3d.max())
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                fig.colorbar(sm, ax=ax, shrink=0.5, aspect=5, label=label)
            
            # Row 0: Input (Permeability)
            ax0 = fig.add_subplot(4, 4, col + 1, projection='3d')
            plot_voxels(ax0, input_3d, 'jet', 'Permeability', ind)
            
            # Row 1: Ground Truth
            ax1 = fig.add_subplot(4, 4, col + 5, projection='3d')
            plot_voxels(ax1, truth_3d, 'jet', 'Pressure', None)
            
            # Row 2: Prediction
            ax2 = fig.add_subplot(4, 4, col + 9, projection='3d')
            plot_voxels(ax2, pred_3d, 'jet', 'Pressure', None)
            
            # Row 3: Error
            ax3 = fig.add_subplot(4, 4, col + 13, projection='3d')
            plot_voxels(ax3, error_3d, 'jet', 'Error', None)
            
            # Add row labels
            if col == 0:
                ax0.text2D(-0.15, 0.5, 'Permeability', transform=ax0.transAxes, 
                          fontsize=18, fontweight='bold', rotation=90, va='center')
                ax1.text2D(-0.15, 0.5, 'Ground Truth', transform=ax1.transAxes, 
                          fontsize=18, fontweight='bold', rotation=90, va='center')
                ax2.text2D(-0.15, 0.5, 'Prediction', transform=ax2.transAxes, 
                          fontsize=18, fontweight='bold', rotation=90, va='center')
                ax3.text2D(-0.15, 0.5, 'Error', transform=ax3.transAxes, 
                          fontsize=18, fontweight='bold', rotation=90, va='center')

        plt.tight_layout()
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
        logging.info(f"figure saved at: {path_image_test61}test_at_epoch_{ep}_loss_{testloss:.4f}.png")
    

""" For saving the trained model and prediction data """

# scipy.io.savemat('pred/prediction_darcy3d.mat', mdict={'pred': pred.cpu().numpy()})
