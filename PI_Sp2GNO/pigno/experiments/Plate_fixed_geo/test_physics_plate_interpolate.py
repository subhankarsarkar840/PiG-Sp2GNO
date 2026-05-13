import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import matplotlib
from models.plate_pidcon.Sp2GNO_frigate_interpolate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.plate_pidcon import gradfree_fun_opt1 as gradfree_fun 
from utils.logging_utils import *
from utils.utilities import *
from utils.plate_pidcon.plate_dataset_interpolate import PlateDataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random
from utils.plate_pidcon.sampling import extract_sampled_bc_flags


torch.manual_seed(0)
np.random.seed(0)

log_folder = '/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/logs/[best_results_plate_interpolate]training_logs_2025-05-13_16-03-26'

path_image_test = os.path.join(log_folder,'test_images' )
os.makedirs(path_image_test, exist_ok=True)
setup_logging(log_folder)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = '../../../../raw_data/PI-DCON/plate_dis_high/plane_dis_high.mat'

ntrain = 800
ntest = 200

batch_size = 1
learning_rate = 0.001
epochs = 1200


width = 64

# r = 3
# h = 65
# s = h

k = 20



dataset = PlateDataset(data_path, ntrain, ntest, k, 'Plate_pidcon')

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

#====================== data preparation ======================

coors = dataset.coors          # (M , 2)
flag_BCxy =  dataset.flag_BCxy # (M, 1)
flag_BCy =   dataset.flag_BCy # (M, 1)
flag_BC_load =  dataset.flag_load # (M, 1)
params = [dataset.youngs, dataset.nu]


x_f_train = coors.float().cuda()
flag_BCxy_new, flag_BCy_new, flag_BC_load_new , flag_x_f = torch.tensor(flag_BCxy) , torch.tensor(flag_BCy), \
                                                    torch.tensor(flag_BC_load), torch.ones(coors.shape[0],1)

# x_f_train, flag_BCxy_new, flag_BCy_new, flag_BC_load_new , flag_x_f = extract_sampled_bc_flags(
#     coors, flag_BCxy, flag_BCy, flag_BC_load, sample_step=1, device=device
# )

# plt.figure()
# plt.scatter(coors[np.where(flag_x_f== 1)[0],0].cpu(), coors[np.where(flag_x_f==1)[0],1].cpu(), c='r', s=1)
# plt.savefig(path_image_test61 + 'interior_points_direct.png')
# plt.figure()
# plt.scatter(x_f_train[:,0].cpu(),
#             x_f_train[:,1].cpu(), c='r', s=1)
# plt.savefig(path_image_test61 + 'interior_points_x_f_train.png')

# BC_flags = dataset.BC_flags
# BC_coors = coors[np.where(BC_flags==1)[0],:].float().to(device)

# x_f_train = coors[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:].to(device)

# x_f_interior_all = coors[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:]
# x_f_interior_sampled = x_f_interior_all[::4,:]
# x_f_BC = coors[np.where(flag_BCxy+flag_BCy + flag_BC_load==1)[0],:]

# x_f_train = torch.cat([x_f_interior_sampled, x_f_BC], dim=0).to(device).to(device)

# plt.figure()
# plt.scatter(x_f_BC[:,0].cpu().numpy(), x_f_BC[:,1].cpu().numpy(), c='r', s=1)
# plt.scatter(x_f_interior_sampled[:,0].cpu().numpy(), x_f_interior_sampled[:,1].cpu().numpy(), c='b', s=1)
# plt.savefig(path_image_test61 + 'interior_points.png')
# breakpoint()
# x_f_train = coors #****************************************************

N_pde= x_f_train.shape[0]



#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
B = 4
#===================================================================

N = dataset.N



# logging.info("================training started ===================")

# logging.info(f"dataset_name : Plate Interpolate")
# logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model_path = os.path.join(log_folder, 'model.pt')
assert os.path.exists(model_path), f"Model file not found at {model_path}"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()
myloss = LpLoss(size_average=False)
# y_normalizer.cuda()


    

test_l2_61 = 0.0
plot_data = []

with torch.no_grad():
    for batch in test_loader:
        data={}
        batch = Data(**batch)
        batch = batch.to(device)
        out = model(batch)
        data['pos'] = batch.pos
        data['y'] = batch.y
        data['out'] = out
        # data['flag_BC_xy']= batch.flag_BC_xy
        # data['flag_BC_y']= batch.flag_BC_y
        # data['flag_load']= batch.flag_load
        # data['BC_flags'] = batch.BC_flags
        data['f_BC'] = batch.f_BC
        plot_data.append(data)

        test_l2_61 += myloss(out.view(batch_size, -1),
                            batch.y.view(batch_size, -1)).item()
    
    
    test_loss = test_l2_61 / len(test_loader)
    
    logging.info(f'final_test_loss : {test_loss}')
    # Save model if test loss improves




indices = random.sample(range(ntest), 4)
X, Y = dataset.coors[:, 0].detach().cpu().numpy(), dataset.coors[:, 1].detach().cpu().numpy()
x_BC_load = coors[np.where(flag_BC_load == 1)[0], :].float().cpu().numpy()

for comp_idx, comp_name in enumerate(['u', 'v']):
    fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))

    for col, ind in enumerate(indices):
        out = plot_data[ind]['out']
        f_bc = plot_data[ind]['f_BC'].cpu().numpy()
        pred = out.squeeze(0).detach().cpu().numpy()
        truth = plot_data[ind]['y'].squeeze().detach().cpu().numpy()
        u_v_BC_load = truth[np.where(flag_BC_load == 1)[0], comp_idx]
        error = (truth - pred) ** 2

        triang = matplotlib.tri.Triangulation(X, Y)
        flat_mask = matplotlib.tri.TriAnalyzer(triang).get_flat_tri_mask()
        center_x, center_y = np.mean(X), np.mean(Y)
        radius = 3.02
        circle_mask = np.array([
            np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
            for tri in triang.triangles
        ])
        final_mask = flat_mask | circle_mask
        triang.set_mask(final_mask)

        # Input plot (BC points colored by u/v values)
        ax[0, col].scatter(X, Y, s=0.5, c='grey')
        pic0 = ax[0, col].scatter(x_BC_load[:, 0], x_BC_load[:, 1], c=u_v_BC_load, s=5, cmap='RdBu_r')
        cbar0 = fig.colorbar(pic0, ax=ax[0, col])
        cbar0.ax.tick_params(labelsize=30)

        # Ground Truth
        pic1 = ax[1, col].tripcolor(triang, truth[..., comp_idx], cmap='RdBu_r', shading='gouraud')
        fig.colorbar(pic1, ax=ax[1, col]).ax.tick_params(labelsize=30)

        # Prediction
        pic2 = ax[2, col].tripcolor(triang, pred[..., comp_idx], cmap='RdBu_r', shading='gouraud')
        fig.colorbar(pic2, ax=ax[2, col]).ax.tick_params(labelsize=30)

        # Error
        pic3 = ax[3, col].tripcolor(triang, error[..., comp_idx], cmap='RdBu_r', shading='gouraud')
        fig.colorbar(pic3, ax=ax[3, col]).ax.tick_params(labelsize=30)

        for row in [1, 2, 3]:
            ax[row, col].set_xticks([])
            ax[row, col].set_yticks([])

    row_titles = ['Input', 'Ground Truth', 'Prediction', 'Error']
    for row, title in enumerate(row_titles):
        ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

    plt.tight_layout()
    plt.savefig(path_image_test + f'/test_component_{comp_name}_loss_{test_loss:.4f}.pdf', dpi=300)
    plt.close()

logging.info("testing Finished")






