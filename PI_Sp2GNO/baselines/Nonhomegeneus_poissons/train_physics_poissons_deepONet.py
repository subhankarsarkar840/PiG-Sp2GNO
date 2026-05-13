import sys
import os
import argparse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from utils.models import DeepONet_darcy, DeepONet_nonflat, DIMON_nonflat, DIMON_flat, PI_DCON, PI_GANO, FNO2d
from pigno.models.darcy.Sp2GNO_frigate import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils import physics_loss as gradfree_fun 
# Import gradient-free physics loss for GFNO (same as working script)
from pigno.utils.non_homogeneus_poissons import gradfree_fun as gfno_gradfree_fun
from utils.logging_utils import *
# from utils.utilities import *
from utils.poissons_dataset import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random
from torch.autograd import Variable

# Argument parser for model selection
parser = argparse.ArgumentParser(description='Train models on Poisson equation')
parser.add_argument('--model', type=str, default='DON_FLAT', 
                    choices=['DON_FLAT', 'DON', 'DCON', 'GANO', 'DIMON', 'DIMON_FLAT', 'GFNO', 'FNO2d'],
                    help='Model to train: DON_FLAT (flattened DeepONet), DON (non-flat DeepONet), '
                         'DCON (PI-DCON), GANO (PI-GANO), DIMON (DeepONet with masking), DIMON_FLAT (flattened DIMON), GFNO (GraphFNO), FNO2d (Fourier Neural Operator)')
parser.add_argument('--par_sample', type=int, default=0,
                    help='Number of parameter points for DCON/GANO (0 to disable sampling)')
parser.add_argument('--loss_type', type=str, default='gradientfree',
                    choices=['gradientfree', 'autograd'],
                    help='Physics loss computation method: gradientfree (finite difference) or autograd (automatic differentiation)')
args = parser.parse_args()

torch.manual_seed(0)
np.random.seed(0)

log_folder , path_model, path_image_test61 = create_log_folder(f'Non_homogenious_poissons_{args.model}_{args.loss_type}')
# save_scripts(log_folder)
setup_logging(log_folder)

print(f'Training with model: {args.model}, loss_type: {args.loss_type}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

""" Model configurations """

data_path = os.path.join(os.path.dirname(__file__), '../../../raw_data/PI-WNO/non_homogeneus_poissons/u_sol_poissons.mat')

ntrain = 500
ntest = 100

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
            "lr": 1e-4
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
            "lr": 1e-4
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
            "lr": 1e-4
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
            "lr": 1e-3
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

# Model-specific hyperparameters
if args.model == 'GFNO':
    batch_size = 1  # GFNO works best with batch_size=1 for physics loss
elif args.model == 'FNO2d':
    batch_size = 4  # FNO2d can use larger batch sizes
elif args.loss_type == 'gradientfree':
    batch_size = 1  # Gradient-free loss works best with batch_size=1
else:
    batch_size = 4

# Get learning rate from model_configs
learning_rate = model_configs[args.model]['training']['lr']
epochs = 400

level = 4
width = 64

r = 3
h = 65
s = h

k = 20
normalized = True
par_sample = None if args.par_sample <= 0 else args.par_sample

dataset = Dataset(data_path, ntrain, ntest, k, 'Non_homogenious_poissons', normalized = normalized)

train_indices = [i for i in range(ntrain)]
test_indices = [i for i in range(ntrain, ntrain+ntest)]
train_dataset = Subset(dataset, train_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)


lb = np.array([-1,-1])
ub = np.array([1, 1])
N_f = h
xt1=lb[0] + (ub[0]-lb[0])*np.linspace(0,1,N_f)
yt1=lb[1] + (ub[1]-lb[1])*np.linspace(0,1,N_f)
Xt1, Yt1 = np.meshgrid(xt1,yt1)
X_f_train = np.hstack([Xt1.reshape(N_f*N_f,1),Yt1.reshape(N_f*N_f,1)])
x_f_train = torch.tensor(X_f_train,dtype=torch.float).to(device)

gf = gradfree_fun.gradientfree().cuda()

# Initialize gradient-free physics loss (used when loss_type='gradientfree')
gf_gfno = gfno_gradfree_fun.gradientfree().to(device)
if args.loss_type == 'gradientfree':
    p_index = gf_gfno.neighbour_index(x_f_train)
    invp_index = gf_gfno.inverse_index(x_f_train)


#====================== optimizable parameters======================
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65
# B = gradient accumulation steps (gradientfree with batch_size=1 needs larger B for stability)
B = 10 if (args.model == 'GFNO' or (args.loss_type == 'gradientfree' and args.model != 'FNO2d')) else 1
#===================================================================

N = s**2



logging.info("================training started ===================")

logging.info(f"dataset_name : Non_homogenious_poisson")
logging.info(f"model: {args.model}, loss_type: {args.loss_type}")
logging.info(f"number of GraphFourier Layer {num_wavelet_layers}" )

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
elif args.model == 'GFNO':
    # GraphFNO model
    gfno_config = model_config['model']
    model = GraphFNO(
        gfno_config['num_wavelet_layers'], 
        gfno_config['width'], 
        N,  # s**2 = 65*65 
        gfno_config['num_of_frequency_to_learn'], 
        device, 
        dataset
    ).to(device)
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

# for name, param in model.named_parameters():
#     print(f"{name}: {param.mean().item()}, {param.std().item()}")

# model.apply(init_weights)

# for name, param in model.named_parameters():
#     if param.requires_grad:
#         print(name, param.data.mean(), param.data.std())

# FNO2d uses complex parameters which don't work with weight_decay in Adam
weight_decay = 0 if args.model == 'FNO2d' else 1e-4
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# optimizer = Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
ttrain = np.zeros((epochs, ))
# y_normalizer.cuda()

for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0.0
    batch_loss = 0.0
    for i, batch in enumerate(train_loader):
        # print(f"Epoch {ep} Batch {i}")
        batch = Data(**batch)
        batch = batch.to(device)
        physics_loss = 0
        
        optimizer.zero_grad()
        # pos = batch.pos.clone().detach().requires_grad_(True) 
        
        # Create leaf variables for x and y coordinates to enable gradient tracking (only needed for autograd)
        if args.loss_type == 'autograd' and args.model != 'GFNO':
            x_coor = batch.pos[:,:,0].clone().detach().float().requires_grad_(True)
            y_coor = batch.pos[:,:,1].clone().detach().float().requires_grad_(True)
            
            # Reconstruct pos from x_coor and y_coor so that operations on pos are linked to x_coor/y_coor
            pos = torch.stack([x_coor, y_coor], dim=-1)
        else:
            pos = batch.pos
            x_coor = batch.pos[:,:,0]
            y_coor = batch.pos[:,:,1]

        par = batch.x.view(batch.x.shape[0], -1)

        par_flag = batch.par_flags
        
        # Forward pass based on model type
        if args.model == 'DON_FLAT':
            out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
        elif args.model in ['DON', 'DIMON']:
            # Non-flattened models need par in (B, M', 3) format with coordinates
            # Create par with (x, y, u) format from the coefficient field
            B = par.shape[0]
            # par is the flattened coefficient field, we need to reshape it with coordinates
            par_with_coords = torch.cat([
                pos,  # (B, M, 2) - x, y coordinates
                batch.x.view(B, -1, 1)  # (B, M, 1) - coefficient values
            ], dim=-1)  # (B, M, 3)
            par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
            out = model(x_coor, y_coor, par_with_coords, par_flag_full).view(-1, dataset.sx, dataset.sy)
        elif args.model == 'DIMON_FLAT':
            out = model(x_coor, y_coor, par).view(-1, dataset.sx, dataset.sy)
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
            par_vals = batch.x[:, par_idx]
            par_pos = pos[:, par_idx, :]
            par_with_coords = torch.cat([par_pos, par_vals], dim=-1)
            B = par_with_coords.shape[0]
            par_flag_full = torch.ones(B, par_with_coords.shape[1], device=device)
            shape_coor = pos  # Use evaluation points as shape coordinates
            shape_flag = torch.ones(B, pos.shape[1], device=device)
            out = model(x_coor, y_coor, par_with_coords, par_flag_full, shape_coor, shape_flag).view(-1, dataset.sx, dataset.sy)
        elif args.model == 'GFNO':
            # GraphFNO takes batch directly
            out = model(batch).view(-1, dataset.sx, dataset.sy)
        elif args.model == 'FNO2d':
            # FNO2d: input is coefficient field with shape (B, H, W, 1)
            fno_input = batch.x.view(-1, dataset.sx, dataset.sy, 1)
            out = model(fno_input).squeeze(-1)  # (B, H, W)
        # out = dataset.y_normalizer.decode(out)
        # breakpoint()
        
        batch.x = dataset.x_normalizer.decode(batch.x)
        # if normalized:
        #     out = dataset.y_normalizer.decode(out.view(batch_size, -1)).view(-1,dataset.sx, dataset.sy)
        #     batch.y = dataset.y_normalizer.decode(batch.y.view(batch_size, -1)).view(-1,dataset.sx, dataset.sy)

        # for kk in range(out.shape[0]):

        #     y_pred = out[kk,:,:]
        #     y_dash = batch.y.view(batch_size, dataset.sx, dataset.sy)[kk,:,:]
        #     #bound condition 1
        #     tp_u = y_pred[0,:][:,None]
        #     tp_usol = y_dash[0,:][:,None]
        #     bt_u = y_pred[-1,:][:,None]
        #     bt_usol = y_dash[-1,:][:,None] 
        #     lt_u =  y_pred[:,0][:,None] #L2
        #     lt_usol = y_dash[:,0][:,None] #L2
        #     rt_u = y_pred[:,-1][:,None]
        #     rt_usol = y_dash[:,-1][:,None]
            
        #     all_u_train = torch.vstack([tp_u,bt_u,lt_u,rt_u]) #FOR bc loss # X_u_train [200,2] (800 = 200(L1)+200(L2)+200(L3)+200(L4))
        #     all_u_sol = torch.vstack([tp_usol,bt_usol,lt_usol,rt_usol])    #For BC loss #corresponding u [800x1]
            
        #     y_pf = y_pred.reshape(N_f*N_f,1) # for PDE loss
        #     x_pf = batch.x[kk,:,:].reshape(N_f*N_f,1) # for PDE loss
        #     # physics_loss += gf.loss(x_pf,all_u_train,all_u_sol,x_f_train,y_pf)
        #     physics_loss += gf.loss(x_pf,all_u_train,all_u_sol,x_coor[kk,...], y_coor[kk,...],y_pf)
        

        y_pred = out
        y_dash = batch.y.view(-1, dataset.sx, dataset.sy)
        
        # Choose physics loss computation method based on loss_type argument
        if args.loss_type == 'gradientfree':
            # Gradient-free physics loss (finite difference method)
            # Process each sample in batch
            for kk in range(out.shape[0]):
                y_pred_k = out[kk,:,:]
                y_dash_k = batch.y.view(-1, dataset.sx, dataset.sy)[kk,:,:]
                # Boundary conditions
                tp_u = y_pred_k[0,:][:,None]
                tp_usol = y_dash_k[0,:][:,None]
                bt_u = y_pred_k[-1,:][:,None]
                bt_usol = y_dash_k[-1,:][:,None] 
                lt_u = y_pred_k[:,0][:,None]
                lt_usol = y_dash_k[:,0][:,None]
                rt_u = y_pred_k[:,-1][:,None]
                rt_usol = y_dash_k[:,-1][:,None]
                
                all_u_train = torch.vstack([tp_u,bt_u,lt_u,rt_u])
                all_u_sol = torch.vstack([tp_usol,bt_usol,lt_usol,rt_usol])
                
                y_pf = y_pred_k.reshape(N_f*N_f,1)
                x_pf = batch.x[kk,:,:].reshape(N_f*N_f,1)
                # Use gradient-free physics loss with precomputed neighbor indices
                physics_loss += gf_gfno.loss(x_pf,all_u_train,all_u_sol,x_f_train,y_pf,p_index,invp_index)
        else:
            # Autograd-based physics loss (automatic differentiation)
            #bound condition 1
            tp_u = y_pred[...,0,:]  
            tp_usol = y_dash[...,0,:]   
            bt_u = y_pred[...,-1,:]
            bt_usol = y_dash[...,-1,:]  
            lt_u =  y_pred[...,:,0] #L2
            lt_usol = y_dash[...,:,0] #L2
            rt_u = y_pred[...,:,-1]
            rt_usol = y_dash[...,:,-1] 
            
            # all_u_train = torch.vstack([tp_u,bt_u,lt_u,rt_u]) 
            # all_u_sol = torch.vstack([tp_usol,bt_usol,lt_usol,rt_usol])
                    
            all_u_train = torch.cat([tp_u,bt_u,lt_u,rt_u], dim =1) 
            all_u_sol = torch.cat([tp_usol,bt_usol,lt_usol,rt_usol], dim =1)        
            
            y_pf = y_pred.reshape(-1,N_f*N_f) # for PDE loss
            x_pf = batch.x[:,:,:].reshape(-1,N_f*N_f) # for PDE loss
            # breakpoint()
            # physics_loss += gf.loss(x_pf,all_u_train,all_u_sol,x_f_train,y_pf)
            physics_loss += gf.loss(x_pf,all_u_train,all_u_sol,x_coor, y_coor,y_pf)
        
        
        
        l2 = physics_loss
        batch_loss += l2
        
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
                pos = batch.pos.clone().detach().requires_grad_(True)

                par = batch.x.view(batch.x.shape[0], -1)
                x_coor = pos[...,0] 
                y_coor = pos[...,1]

                par_flag = batch.par_flags
                
                # Forward pass based on model type
                if args.model == 'DON_FLAT':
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
                elif args.model == 'GFNO':
                    # GraphFNO takes batch directly
                    out = model(batch).view(-1, dataset.sx, dataset.sy)
                elif args.model == 'FNO2d':
                    # FNO2d: input is coefficient field with shape (B, H, W, 1)
                    fno_input = batch.x.view(-1, dataset.sx, dataset.sy, 1)
                    out = model(fno_input).squeeze(-1)  # (B, H, W)
                # out = dataset.y_normalizer.decode(out)

        

                data['x'] = batch.x
                data['y'] = batch.y
                data['out'] = out
                plot_data.append(data)

                # if normalized:
                    # breakpoint()
                    # out = dataset.y_normalizer.decode(out.view(batch_size, -1))
                    # batch.y = dataset.y_normalizer.decode(batch.y.view(batch_size , -1))

                test_l2_61 += myloss(out.view(-1, dataset.sx*dataset.sy),
                                    batch.y.view(-1, dataset.sx*dataset.sy)).item()

        logging.info(f'{ep} time: {t2-t1} train_mse: {train_mse / len(train_loader)} test_mse: {test_l2_61 / len(test_loader)}')
    
    
    if ep % 20 == 0:
        indices = random.sample(range(ntest), 4)
        fig, ax = plt.subplots(nrows=4, ncols=4, figsize=(30, 25))
        X, Y = torch.meshgrid(torch.arange(dataset.sx), torch.arange(dataset.sy))
        X = X.detach().cpu().numpy()
        Y = Y.detach().cpu().numpy()


        for col, ind in enumerate(indices):
            
            # Get the prediction and ground truth data
            out = plot_data[ind]['out']
            pred = out.view(-1, dataset.sx, dataset.sy).squeeze(0).detach().cpu().numpy()
            truth = plot_data[ind]['y'].view(dataset.sx, dataset.sy).squeeze().detach().cpu().numpy()
            error = (truth - pred) ** 2
            
            input = plot_data[ind]['x'].view(dataset.sx, dataset.sy).detach().cpu().numpy()


            # Determine color limits based on the truth data
            vmin, vmax = truth.min(), truth.max()

            pic0 = ax[0, col].pcolormesh(X, Y, input, cmap='RdBu_r', shading='gouraud')
            cbar0 = fig.colorbar(pic0, ax=ax[0, col])
            cbar0.ax.tick_params(labelsize=20)

            # Plot prediction
            pic1 = ax[1, col].pcolormesh(X, Y, truth, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
            cbar1 = fig.colorbar(pic1, ax=ax[1, col])
            cbar1.ax.tick_params(labelsize=20)
            # cbar0.set_label('Predicted Values', fontsize=14, fontweight='bold')
            # ax[0, col].set_title(f'Index: {ind}', fontsize=14, fontweight='bold')

            # Plot ground truth
            pic2 = ax[2, col].pcolormesh(X, Y, pred, cmap='RdBu_r', shading='gouraud', vmin=vmin, vmax=vmax)
            cbar2 = fig.colorbar(pic2, ax=ax[2, col])
            cbar2.ax.tick_params(labelsize=20)
            # cbar1.set_label('Ground Truth', fontsize=14, fontweight='bold')
            # ax[1, col].set_title('Ground Truth', fontsize=14, fontweight='bold')

            # Plot error
            pic3 = ax[3, col].pcolormesh(X, Y, error, cmap='RdBu_r', shading='gouraud')
            cbar3 = fig.colorbar(pic3, ax=ax[3, col])
            cbar3.ax.tick_params(labelsize=20)
            # cbar2.set_label('Prediction Error', fontsize=14, fontweight='bold')
            # ax[2, col].set_title('Prediction Error', fontsize=14, fontweight='bold')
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
            # ax[0, col].set_title(f'Test Example: {col}', fontsize=20, fontweight='bold')

        # Set row-wise titles
        row_titles = ['Input', 'Ground Truth', 'Prediction' , 'Error']
        for row, title in enumerate(row_titles):
            ax[row, 0].set_ylabel(title, fontdict={'fontsize': 30, 'fontweight': 'bold', 'fontname': 'serif'}, rotation=90)

        # Set overall title
        # plt.suptitle(f'Darcy Flow Predictions at Epoch {ep}', fontsize=16, fontweight='bold')

        # Adjust layout and save the figure
        plt.tight_layout()
        testloss = test_l2_61 / len(test_loader)
        plt.savefig(path_image_test61 + f'test_at_epoch_{ep}_loss_{testloss:.4f}.png')
        plt.close()
    


""" For saving the trained model and prediction data """

# torch.save(model, 'model/model_phy_cwno_poissons1')
scipy.io.savemat('pred/prediction_pinn_wno_poissons1.mat', mdict={'pred': pred.cpu().numpy()})

scipy.io.savemat('epoch_loss/train_loss_poissons1.mat', mdict={'train_loss': train_loss.cpu().numpy()})
scipy.io.savemat('epoch_loss/pred_loss_poissons1.mat', mdict= {'test_loss': test_loss.cpu().numpy()})


