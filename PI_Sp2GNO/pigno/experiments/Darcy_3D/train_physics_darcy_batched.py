import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.darcy_3d.Sp2GNO_frigate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.darcy_3d import gradfree_fun_c_order as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.darcy_3d.dataset_physics_poissons_c_order import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

torch.manual_seed(0)
np.random.seed(0)

# Create log folder
log_folder, path_model, path_image_test = create_log_folder('Darcy_3D_Batched')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== Model configurations =====================

data_path = '../../../../raw_data/FV-PIFNO/Darcy_3D'
if not os.path.exists(data_path):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../raw_data/FV-PIFNO/Darcy_3D'))

ntrain = 800
ntest = 100

batch_size = 10  # Batched training
learning_rate = 0.001
epochs = 1500

k = 30
normalized = False

# ===================== Load dataset =====================

dataset = Dataset(data_path, ntrain, ntest, k, 'Darcy_3D', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain + ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

def to_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x

def collate_batch(batch_list):
    """
    Custom collate function to stack batch data properly.
    """
    B = len(batch_list)
    
    x = torch.stack([to_tensor(b['x']) for b in batch_list], dim=0)  # (B, N, 1)
    y = torch.stack([to_tensor(b['y']) for b in batch_list], dim=0)  # (B, N, 1)
    U = torch.stack([to_tensor(b['U']) for b in batch_list], dim=0)  # (B, N, K)
    lambdas = torch.stack([to_tensor(b['lambdas']) for b in batch_list], dim=0)  # (B, K)
    edge_index = torch.stack([to_tensor(b['edge_index']) for b in batch_list], dim=0)  # (B, 2, E)
    edge_weight = torch.stack([to_tensor(b['edge_weight']) for b in batch_list], dim=0)  # (B, E)
    edge_dist = torch.stack([to_tensor(b['edge_dist']) for b in batch_list], dim=0)  # (B, E)
    pos = torch.stack([to_tensor(b['pos']) for b in batch_list], dim=0)  # (B, 1, N, 3) -> needs fix
    
    # Handle pos shape: dataset returns (1, N, 3)
    if pos.dim() == 4:
        pos = pos.squeeze(1)  # (B, N, 3)
    
    lifshitz_embedding = to_tensor(batch_list[0]['lifshitz_embedding'])  # (N, lif_dim)
    
    return {
        'x': x,
        'y': y,
        'U': U,
        'lambdas': lambdas,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'edge_dist': edge_dist,
        'pos': pos,
        'lifshitz_embedding': lifshitz_embedding
    }

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)

# ===================== Data preparation =====================

sx, sy, sz = dataset.sx, dataset.sy, dataset.sz
N = 12500

# Get coordinates for physics loss
temp_data = dataset[0]
x_f_train = to_tensor(temp_data['pos']).to(device).squeeze(0) / 100.0  # (N, 3)

# Initialize gradient computation function
gf = gradfree_fun.gradientfree(x_f_train).to(device)
p_index = gf.neighbour_index(x_f_train)
invp_index = gf.inverse_index(x_f_train)

# ===================== Model parameters =====================
num_wavelet_layers = 4
width = 32
num_of_frequency_to_learn = 32
step_size = 100
gamma = 0.65

# ===================== Training setup =====================

logging.info("================training started ===================")
logging.info(f"dataset_name : Darcy_3D_Batched")
logging.info(f"batch_size : {batch_size}")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}")

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs,))
lowest_test_loss = float('inf')

# ===================== Training loop =====================

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0

    for i, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        optimizer.zero_grad()
        out = model(batch)  # (B, N, 1)
        
        B_curr = out.shape[0]
        x_pf = batch.x  # (B, N, 1)
        y_pf = out  # (B, N, 1)
        y_target = batch.y  # (B, N, 1)
        
        # Calculate physics loss (gradfree_fun already supports batching)
        physics_loss, loss_dict = gf.loss(x_pf, y_pf, y_target, x_f_train, p_index, invp_index, sx, sy, sz)
        
        physics_loss.backward()
        optimizer.step()

        train_mse += physics_loss.item()

    scheduler.step()
    t2 = default_timer()

    ttrain[ep] = train_mse / len(train_loader)
    
    # Evaluation
    if ep % 1 == 0:
        test_l2 = 0.0
        plot_data = []
        
        with torch.no_grad():
            for batch in test_loader:
                batch = Data(**batch)
                batch = batch.to(device)
                out = model(batch)
                
                plot_data.append({
                    'x': batch.x,
                    'y': batch.y,
                    'out': out
                })

                test_l2 += myloss(out.view(1, -1), batch.y.view(1, -1)).item()

        test_loss[ep] = test_l2 / len(test_loader)

        # Save model if test loss improves
        current_test_loss = test_loss[ep]

        if current_test_loss < lowest_test_loss:
            lowest_test_loss = current_test_loss
            model_save_path = os.path.join(log_folder, "model.pt")
            torch.save(model.state_dict(), model_save_path)

        logging.info(f'{ep} time: {t2-t1:.2f}s train_loss (physics): {train_mse / len(train_loader):.6f} test_mse: {test_l2 / len(test_loader):.6f}')

    # Plotting
    if ep % 20 == 0:
        from mpl_toolkits.mplot3d import Axes3D
        
        indices = random.sample(range(len(plot_data)), min(4, len(plot_data)))
        fig = plt.figure(figsize=(30, 25))
        
        z_scale = 0.2

        def plot_voxels(ax, data_3d, cmap_name, label):
            filled = np.ones(data_3d.shape, dtype=bool)
            data_norm = (data_3d - data_3d.min()) / (data_3d.max() - data_3d.min() + 1e-10)
            
            try:
                cmap = plt.colormaps[cmap_name]
            except:
                cmap = plt.cm.get_cmap(cmap_name)
            colors = cmap(data_norm)
            
            ax.voxels(filled, facecolors=colors, alpha=0.95)
            ax.set_box_aspect([1, 1, z_scale])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_xlim(0, sx)
            ax.set_ylim(0, sy)
            ax.set_zlim(0, sz)
            ax.view_init(elev=25, azim=45)
            
            norm = plt.Normalize(vmin=data_3d.min(), vmax=data_3d.max())
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.5, aspect=5, label=label)

        for col, ind in enumerate(indices):
            out = plot_data[ind]['out']
            pred_3d = out.view(sx, sy, sz).detach().cpu().numpy()
            truth_3d = plot_data[ind]['y'].view(sx, sy, sz).detach().cpu().numpy()
            input_3d = plot_data[ind]['x'].view(sx, sy, sz).detach().cpu().numpy()
            error_3d = (truth_3d - pred_3d) ** 2
            
            ax0 = fig.add_subplot(4, 4, col + 1, projection='3d')
            plot_voxels(ax0, input_3d, 'jet', 'Permeability')
            
            ax1 = fig.add_subplot(4, 4, col + 5, projection='3d')
            plot_voxels(ax1, truth_3d, 'jet', 'Pressure')
            
            ax2 = fig.add_subplot(4, 4, col + 9, projection='3d')
            plot_voxels(ax2, pred_3d, 'jet', 'Pressure')
            
            ax3 = fig.add_subplot(4, 4, col + 13, projection='3d')
            plot_voxels(ax3, error_3d, 'jet', 'Error')

        plt.tight_layout()
        testloss = test_l2 / len(test_loader)
        plt.savefig(path_image_test + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()

# Save final losses
path_predictions = os.path.join(log_folder, 'predictions')
os.makedirs(path_predictions, exist_ok=True)
scipy.io.savemat(os.path.join(path_predictions, 'train_loss.mat'), mdict={'train_loss': train_loss.numpy()})
scipy.io.savemat(os.path.join(path_predictions, 'test_loss.mat'), mdict={'test_loss': test_loss.numpy()})

logging.info(f"Training completed. Best test loss: {lowest_test_loss:.6f}")
logging.info(f"Model and results saved to: {log_folder}")
