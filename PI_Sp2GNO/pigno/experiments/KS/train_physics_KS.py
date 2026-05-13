import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.KS.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.KS.KS_dataset import KSDataset
from utils.KS import gradfree_fun_FD_with_IC as gradfree_fun
# from utils.KS import gradfree_fun_1d_chatgpt as gradfree_fun
# from utils.KS import gradfree_fun_1d_gemini as gradfree_fun
from utils.KS import gradfree_fun_1d_gemini as gradfree_fun
# from utils.KS import gradfree_fun_1d_gemini_2 as gradfree_fun
from utils.logging_utils import *
from utils.utilities import *
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random

# 1D visualization function
def Darcy_imshow(Data, vertexCoords, axes, cmap='viridis', vmin=None, vmax=None, title=None):
    x = vertexCoords[:, 0]  # Only x for 1D
    z = Data.flatten()  # Flatten to 1D data
    im = axes.plot(x, z, color='b')  # Plot as a line for 1D
    return im

def model_predict(model_, batch, T_out=10, device='cuda:0'):
    xx = batch['x'].squeeze(-1).to(device)
    yy = batch['y'].to(device)

    for t in range(0, T, step):
        y = yy[..., t:t + step]
        im = model(batch).unsqueeze(0)
        if t == 0:
            pred = im
        else:
            pred = torch.cat((pred, im), -1)

        xx = torch.cat((xx[..., step:], im), dim=-1)
        batch['x'] = xx
    return pred

torch.manual_seed(0)
np.random.seed(0)

log_folder, path_model, path_image_test61 = create_log_folder('KS')
setup_logging(log_folder)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model configurations
data_path = '../../../../raw_data/ArDensED/KS/KS_data_n_3000_t_500.mat'

ntrain = 500
ntest = 50
batch_size = 1
learning_rate = 0.0001
epochs = 1000

step = 1
T_in = 10
T_out = 10
T = 10
k = 5

normalized = False

# 1D Dataset (adjusted for 1D problem)
dataset = KSDataset(data_path, ntrain, ntest, k, 'KS', normalized=normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 1D spatial domain
# lb = np.array([0])
# ub = np.array([22*np.pi])  # 1D upper bound for y

# xt1 = lb[0] + (ub[0] - lb[0]) * np.linspace(0, 1, N_f)
# X_f_train = xt1.reshape(N_f, 1)  # 1D spatial data
s = dataset.s
L = 22 * torch.pi  # Length of the domain
n =s-1
N_f = s
X_f_train = L * torch.linspace(-n / 2, n / 2, n + 1) / n
x_f_train = torch.tensor(X_f_train, dtype=torch.float).reshape(N_f, 1).to(device)
dx = L / n # Spatial step size
gf = gradfree_fun.gradientfree(x_f_train)
gf = gf.float()

# ====================== optimizable parameters =======================
num_wavelet_layers =4
width = 32
num_of_frequency_to_learn = 10
step_size = 100
gamma = 0.65
B = 16  # 16
N = dataset.N
# =====================================================================

# Model and training setup
model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model = model.float()  # Ensure model parameters are in float format
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)
train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
lowest_test_loss = float('inf')

# Training loop
for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0
    for i, batch in enumerate(train_loader):
        batch = Data(**batch).to(device)
        physics_loss = 0

        xx = batch['x'].squeeze(-1).float().to(device)
        yy = batch['y'].float().to(device)
        # breakpoint()

        for t in range(0, T_out, step):
            y = yy[..., t:t + step].float()
            im = model(batch).unsqueeze(0)

            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)

            xx = torch.cat((xx[..., step:], im), dim=-1)
            batch['x'] = xx

            # Boundary conditions for 1D (left and right boundaries)
            y_pred = im.view(-1, s, 1)[0, :, :].squeeze(-1)
            y_dash = y[0, :, :].squeeze(-1).float()
            
            # tp_u = y_pred[0, None]  # Left boundary
            # tp_usol = y_dash[0, None]
            # bt_u = y_pred[-1, None]  # Right boundary
            # bt_usol = y_dash[-1, None]

            # all_u_train = torch.vstack([tp_u, bt_u]).float()  # [2, 1] for 1D
            # all_u_sol = torch.vstack([tp_usol, bt_usol]).float()  # [2, 1]
            
            # breakpoint()
            physics_loss += gf.loss(xx[...,0].float(), pred[...,0].float(), xx.view(-1, s, 1)[-2, :, :].reshape(-1, 1).float(), x_f_train.float(), y_pred.reshape(-1, 1).float())
    
    
    
                                                                    # up, usol, ut, x_to_train_f_unused, ut1
        l2 = physics_loss
        batch_loss += l2 
            
        if (i + 1) % B == 0:
            batch_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            batch_loss = 0.0

        train_mse += l2.item()

    scheduler.step()

    # Evaluation on test set
    model.eval()
    test_l2_full = 0
    plot_data = []
    with torch.no_grad():
        for batch in test_loader:
            data ={}
            batch = Data(**batch).to(device)
            # breakpoint()
            xx = batch['x'].squeeze(-1).to(device)
            yy = batch['y'].to(device)

            for t in range(0, T_out, step):
                y = yy[..., t:t + step]
                im = model(batch).unsqueeze(0)

                if t == 0:
                    pred = im
                else:
                    pred = torch.cat((pred, im), -1)

                xx = torch.cat((xx[..., step:], im), dim=-1)
                batch['x'] = xx
            
            data['pred'] = pred
            data['truth'] = yy
            plot_data.append(data)
            test_l2_full += (torch.norm(pred - yy[...,:T_out], p=2) / torch.norm(yy[...,:T_out], p=2)).item()

    test_loss[ep] = test_l2_full / len(test_loader)

    # Save model if test loss improves
    current_test_loss = test_loss[ep]
    if current_test_loss < lowest_test_loss:
        print(f"Test loss improved from {lowest_test_loss:.6f} to {current_test_loss:.6f}. Saving model...")
        lowest_test_loss = current_test_loss
        model_save_path = os.path.join(log_folder, "model.pt")
        torch.save(model.state_dict(), model_save_path)
    else:
        print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f}). Model not saved.")

    t2 = default_timer()
    logging.info(f'{ep} time: {t2 - t1} train_mse: {train_mse / len(train_loader)} test_mse: {test_l2_full / len(test_loader)}')


    if ep%1 == 0:

        # Dummy data shapes (4 examples, each [T, X])
        T, X = 500, 97
        num_examples = 4

        # Simulated data (replace with actual tensors)


        # Create 3x4 subplot grid
        fig, axs = plt.subplots(3, num_examples, figsize=(22, 12), constrained_layout=True)

        # Define color limits
        vmin_truth_pred, vmax_truth_pred = -3.5, 3.5
        vmin_err, vmax_err = 0, 8

        # Plot data

        for i in range(num_examples):
            truth = plot_data[i]['truth'][...,:T_out].squeeze(0).cpu().numpy()  
            pred =  plot_data[i]['pred'][...,:T_out].squeeze(0).cpu().numpy()
            error = (truth - pred)**2  # or (truth - pred)**2
            im1 = axs[0, i].imshow(truth, aspect='auto', origin='lower',
                                vmin=vmin_truth_pred, vmax=vmax_truth_pred, cmap='turbo')
            # axs[0, i].set_title(f'Example {i+1}', fontsize=22)
            axs[0, i].set_ylabel('x', fontsize=18)
            axs[0, i].set_xlabel('t', fontsize=18)
            axs[0, i].set_xticks([])
            axs[0, i].set_yticks([])

            im2 = axs[1, i].imshow(pred, aspect='auto', origin='lower',
                                vmin=vmin_truth_pred, vmax=vmax_truth_pred, cmap='turbo')
            axs[1, i].set_ylabel('x', fontsize=18)
            axs[1, i].set_xlabel('t', fontsize=18)
            axs[1, i].set_xticks([])
            axs[1, i].set_yticks([])

            im3 = axs[2, i].imshow(error, aspect='auto', origin='lower',
                                vmin=vmin_err, vmax=vmax_err, cmap='viridis')
            axs[2, i].set_ylabel('x', fontsize=18)
            axs[2, i].set_xlabel('t', fontsize=18)
            axs[2, i].set_xticks([])
            axs[2, i].set_yticks([])

        # Colorbar for truth & prediction
        cbar1 = fig.colorbar(im1, ax=axs[:2, :], location='right',
                            shrink=1.0, pad=0.02, aspect=30)
        cbar1.ax.tick_params(labelsize=30)

        cbar2 = fig.colorbar(im3, ax=axs[2, :], location='right',
                            shrink=1.0, pad=0.02, aspect=30)
        cbar2.ax.tick_params(labelsize=30)

        row_titles = [ 'Ground Truth', 'Prediction' , 'Error']
        for row, title in enumerate(row_titles):
            axs[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        # Save and show
        # plt.suptitle("Truth (Top), Prediction (Middle), Error (Bottom)", fontsize=26)
        plt.savefig(os.path.join(path_image_test61,f"KS_predictions_test_loss_{current_test_loss}.png"))
        plt.close()

