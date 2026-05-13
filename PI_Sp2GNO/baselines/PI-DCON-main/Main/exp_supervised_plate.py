import torch
import argparse
import yaml
import sys
import os
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from model_geofno import FNO2d
from model_dimon_plate_flat import opnn_plate_flat
from model_dimon_plate import opnn_plate
from data import generate_plate_dataloader

# Set CUDA debugging flags
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

# Define arguments
parser = argparse.ArgumentParser(description='command setting')
parser.add_argument('--phase', type=str, default='train')
parser.add_argument('--data', type=str, default='plate_dis_high')
parser.add_argument('--model', type=str, default='FNO', choices=['FNO', 'DIMON', 'DIMON_FLAT'])
args = parser.parse_args()
print('Model forward phase: {}'.format(args.phase))
print('Using dataset: {}'.format(args.data))
print('Using model: {}'.format(args.model))

# Extract configuration
config_path = os.path.join(os.path.dirname(__file__), 'configs', '{}_{}.yaml'.format(args.model, args.data))
if not os.path.exists(config_path):
    print(f"Config file not found: {config_path}")
    sys.exit(1)

with open(config_path, 'r') as stream:
    config = yaml.load(stream, yaml.FullLoader)

# Define device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Load the data first (need num_bc_nodes for DIMON_FLAT model)
# generate_plate_dataloader returns: coors, train_loader, val_loader, test_loader, youngs, nu, num_bc_nodes, flag_BCxy, flag_BCy, flag_load
coors, train_loader, val_loader, test_loader, youngs, nu, num_bc_nodes, flag_BCxy, flag_BCy, flag_load = generate_plate_dataloader(config)

# Define model
if args.model == 'FNO':
    model = FNO2d(config)
elif args.model == 'DIMON':
    # DIMON: Uses per-point processing with masked max pooling for variable geometry
    # No need to set M_shape/M_par - the model handles variable-length inputs via masking
    model = opnn_plate(config)
elif args.model == 'DIMON_FLAT':
    # DIMON_FLAT: Uses flattened inputs without masking/pooling
    # Set M_shape and M_par from the loaded data
    config['model']['M_shape'] = num_bc_nodes
    config['model']['M_par'] = num_bc_nodes
    model = opnn_plate_flat(config)
else:
    raise ValueError(f"Unknown model: {args.model}")

# Move model to device
model = model.to(device)

def supervised_train(args, config, model, device, loaders, coors):
    """
    Supervised training function for data-driven approach
    Uses MSE loss on solution values u and v
    """

    # Print training configuration
    print('Training configuration')
    print('Batchsize:', config['train']['batchsize'])
    print('Learning rate:', config['train']['base_lr'])
    print('Epochs:', config['train']['epochs'])

    # Get train and test loader
    train_loader, val_loader, test_loader = loaders

    # Define model training configuration
    pbar = range(config['train']['epochs'])
    pbar = tqdm(pbar, dynamic_ncols=True, smoothing=0.1)

    # Extract coordinates
    coors_tensor = coors.float().to(device)  # (M, 2)
    x_coor = coors_tensor[:, 0].unsqueeze(0)  # (1, M)
    y_coor = coors_tensor[:, 1].unsqueeze(0)  # (1, M)

    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=config['train']['base_lr'])

    # Define loss
    mse = nn.MSELoss()

    # Visual frequency
    vf = config['train']['visual_freq']

    # Store the train loss
    avg_loss = np.inf

    # Try loading the pre-trained model
    save_path = r'../res/saved_models/best_model_{}_{}_sup.pkl'.format(args.data, args.model)
    try:
        model.load_state_dict(torch.load(save_path, map_location=device))
        print('Loaded pre-trained model')
    except:
        print('No pre-trained model found.')
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Start the training
    if args.phase == 'train':
        min_val_err = np.inf
        for e in pbar:

            # Show the performance improvement
            if e % vf == 0:
                model.eval()
                err = validate(model, val_loader, coors_tensor, device)
                print(f'Epoch {e}: Validation L2 relative error: {err:.6f}')
                print(f'Current period loss: {avg_loss/vf:.6f}')
                avg_loss = 0

                # Save the model if new lowest validation err is seen
                if err < min_val_err:
                    torch.save(model.state_dict(), save_path)
                    min_val_err = err

            # Train one epoch
            model.train()
            for (par, u, v) in train_loader:
                # par: (B, M', 4) where M' is number of BC nodes (only load BC in PI-DCON data)
                # u: (B, M)
                # v: (B, M)

                # Prepare data
                batch = par.shape[0]
                par = par.float().to(device)
                u_gt = u.float().to(device)
                v_gt = v.float().to(device)

                # Expand coordinates for batch
                x_coor_batch = x_coor
                y_coor_batch = y_coor

                # Create par_flag (all ones since all provided boundary nodes are valid)
                par_flag = torch.ones((batch, par.shape[1]), device=device)  # (B, M')

                # Create shape_coor and shape_flag
                # In PI-DCON, geometry is fixed. We can use the boundary coordinates provided in par.
                # par contains (x, y, u, v) for the load boundary.
                shape_coor = par[:, :, :2]  # (B, M', 2)
                shape_flag = torch.ones((batch, par.shape[1]), device=device)  # (B, M')

                # Model forward
                # Both FNO2d and opnn (DIMON) share the forward_plate interface
                # forward_plate(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
                u_pred, v_pred = model.forward_plate(x_coor_batch, y_coor_batch, par, par_flag, shape_coor, shape_flag)

                # Compute loss
                
                loss_u = mse(u_pred, u_gt)
                loss_v = mse(v_pred, v_gt)
                loss = loss_u + loss_v

                # Store the loss
                avg_loss += loss.detach().cpu().item()

                # Update parameters
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    # Final model test
    try:
        model.load_state_dict(torch.load(save_path, map_location=device))
        print("Loaded best model for testing")
    except:
        print("Could not load best model, testing with current weights")
        
    model.eval()
    err = test(model, test_loader, coors_tensor, device, args)
    print('Best L2 relative error on test loader:', err)


def validate(model, loader, coors, device):
    """
    Validation function
    """
    x_coor = coors[:, 0].unsqueeze(0).float().to(device)
    y_coor = coors[:, 1].unsqueeze(0).float().to(device)

    mean_relative_L2 = 0
    num = 0
    
    with torch.no_grad():
        for (par, u, v) in loader:
            # Move the batch data to device
            batch = par.shape[0]
            par = par.float().to(device)
            u_gt = u.float().to(device)
            v_gt = v.float().to(device)

            # Create par_flag
            par_flag = torch.ones((batch, par.shape[1]), device=device)

            # Create shape_coor and shape_flag
            shape_coor = par[:, :, :2]
            shape_flag = torch.ones((batch, par.shape[1]), device=device)

            # Model forward
            u_pred, v_pred = model.forward_plate(x_coor, y_coor,
                                       par, par_flag, shape_coor, shape_flag)

            # Calculate relative L2 error
            # sqrt(sum((u_pred-u)**2 + (v_pred-v)**2)) / sqrt(sum(u**2 + v**2))
            diff_norm = torch.sqrt(torch.sum((u_pred - u_gt)**2 + (v_pred - v_gt)**2, dim=-1))
            gt_norm = torch.sqrt(torch.sum(u_gt**2 + v_gt**2, dim=-1))
            
            L2_relative = diff_norm / (gt_norm + 1e-8)
            
            mean_relative_L2 += torch.sum(L2_relative).item()
            num += batch

    if num > 0:
        mean_relative_L2 /= num
    
    return mean_relative_L2


def test(model, loader, coors, device, args):
    """
    Testing function with visualization
    """
    x_coor = coors[:, 0].unsqueeze(0).float().to(device)
    y_coor = coors[:, 1].unsqueeze(0).float().to(device)

    mean_relative_L2 = 0
    num = 0
    max_relative_err = -1
    min_relative_err = np.inf

    # Variables to store worst and best cases
    worst_u_pred, worst_u_gt = None, None
    best_u_pred, best_u_gt = None, None
    worst_v_pred, worst_v_gt = None, None
    best_v_pred, best_v_gt = None, None
    
    with torch.no_grad():
        for (par, u, v) in loader:
            # Move the batch data to device
            batch = par.shape[0]
            par = par.float().to(device)
            u_gt = u.float().to(device)
            v_gt = v.float().to(device)

            # Create par_flag
            par_flag = torch.ones((batch, par.shape[1]), device=device)

            # Create shape_coor and shape_flag
            shape_coor = par[:, :, :2]
            shape_flag = torch.ones((batch, par.shape[1]), device=device)

            # Model forward
            u_pred, v_pred = model.forward_plate(x_coor.repeat(batch, 1), y_coor.repeat(batch, 1),
                                       par, par_flag, shape_coor, shape_flag)

            # Calculate relative L2 error
            diff_norm = torch.sqrt(torch.sum((u_pred - u_gt)**2 + (v_pred - v_gt)**2, dim=-1))
            gt_norm = torch.sqrt(torch.sum(u_gt**2 + v_gt**2, dim=-1))
            
            L2_relative = diff_norm / (gt_norm + 1e-8)

            # Find the max and min error sample in this batch
            max_err, max_err_idx = torch.topk(L2_relative, 1)
            if max_err > max_relative_err:
                max_relative_err = max_err.item()
                worst_u_pred = u_pred[max_err_idx, :].detach().cpu().numpy()
                worst_u_gt = u_gt[max_err_idx, :].detach().cpu().numpy()
                worst_v_pred = v_pred[max_err_idx, :].detach().cpu().numpy()
                worst_v_gt = v_gt[max_err_idx, :].detach().cpu().numpy()
                
            min_err, min_err_idx = torch.topk(-L2_relative, 1)
            min_err = -min_err.item()
            if min_err < min_relative_err:
                min_relative_err = min_err
                best_u_pred = u_pred[min_err_idx, :].detach().cpu().numpy()
                best_u_gt = u_gt[min_err_idx, :].detach().cpu().numpy()
                best_v_pred = v_pred[min_err_idx, :].detach().cpu().numpy()
                best_v_gt = v_gt[min_err_idx, :].detach().cpu().numpy()

            mean_relative_L2 += torch.sum(L2_relative).item()
            num += batch

    if num > 0:
        mean_relative_L2 /= num

    # Make the coordinates to numpy
    coor_x = x_coor[0].detach().cpu().numpy()
    coor_y = y_coor[0].detach().cpu().numpy()

    # Function to plot u or v results
    def plot_results(u_pred_worst, u_gt_worst, u_pred_best, u_gt_best, name):
        # Compute appropriate color bar range
        max_color = np.amax([np.amax(u_gt_worst), np.amax(u_gt_best)])
        min_color = np.amin([np.amin(u_gt_worst), np.amin(u_gt_best)])

        cm = plt.cm.get_cmap('RdYlBu')
        plt.figure(figsize=(15, 8), dpi=200)
        
        plt.subplot(2, 3, 1)
        plt.scatter(coor_x, coor_y, c=u_pred_worst, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
        plt.colorbar()
        plt.title(f'Pred {name} (worst)', fontsize=15)
        
        plt.subplot(2, 3, 2)
        plt.scatter(coor_x, coor_y, c=u_gt_worst, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
        plt.title(f'GT {name} (worst)', fontsize=15)
        plt.colorbar()
        
        plt.subplot(2, 3, 3)
        plt.scatter(coor_x, coor_y, c=np.abs(u_pred_worst - u_gt_worst), cmap=cm, marker='o', s=5)
        plt.title(f'Abs Err {name} (worst)', fontsize=15)
        plt.colorbar()
        
        plt.subplot(2, 3, 4)
        plt.scatter(coor_x, coor_y, c=u_pred_best, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
        plt.colorbar()
        plt.title(f'Pred {name} (best)', fontsize=15)
        
        plt.subplot(2, 3, 5)
        plt.scatter(coor_x, coor_y, c=u_gt_best, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
        plt.title(f'GT {name} (best)', fontsize=15)
        plt.colorbar()
        
        plt.subplot(2, 3, 6)
        plt.scatter(coor_x, coor_y, c=np.abs(u_pred_best - u_gt_best), cmap=cm, marker='o', s=5)
        plt.title(f'Abs Err {name} (best)', fontsize=15)
        plt.colorbar()
        
        plot_path = r'../res/plots/sample_{}_{}_{}_sup.png'.format(args.model, args.data, name)
        # Ensure directory exists
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plt.savefig(plot_path)
        plt.close()

    if worst_u_pred is not None:
        plot_results(worst_u_pred.flatten(), worst_u_gt.flatten(), best_u_pred.flatten(), best_u_gt.flatten(), 'u')
        plot_results(worst_v_pred.flatten(), worst_v_gt.flatten(), best_v_pred.flatten(), best_v_gt.flatten(), 'v')

    return mean_relative_L2

# Run supervised training
supervised_train(args, config, model, device, (train_loader, val_loader, test_loader), coors)
