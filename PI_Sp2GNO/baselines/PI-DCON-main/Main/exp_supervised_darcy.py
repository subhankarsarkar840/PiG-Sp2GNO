import torch
import argparse
import yaml
import sys
import os

from model_geofno import FNO2d
from model_dimon_darcy_flat import opnn_darcy_flat
from model_dimon_darcy import opnn_darcy
from data import generate_darcy_dataloader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

# Set CUDA debugging flags
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

# Define arguements
parser = argparse.ArgumentParser(description='command setting')
parser.add_argument('--phase', type=str, default='train')
parser.add_argument('--data', type=str, default='Darcy_star')
parser.add_argument('--model', type=str, default='FNO', choices=['FNO', 'DIMON', 'DIMON_FLAT'])
args = parser.parse_args()
print('Model forward phase: {}'.format(args.phase))
print('Using dataset: {}'.format(args.data))
print('Using model: {}'.format(args.model))

# Extract configuration
config_path = os.path.join(os.path.dirname(__file__), 'configs', '{}_{}.yaml'.format(args.model, args.data))
with open(config_path, 'r') as stream:
    config = yaml.load(stream, yaml.FullLoader)

# Define device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Load the data first (need num_bc_nodes for DIMON model)
coors, BC_flags, num_bc_nodes, train_loader, val_loader, test_loader = generate_darcy_dataloader(config)

# Define model
if args.model == 'FNO':
    model = FNO2d(config)
elif args.model == 'DIMON':
    # DIMON: Uses per-point processing with masked max pooling for variable geometry
    # No need to set M_bc - the model handles variable-length inputs via masking
    model = opnn_darcy(config)
elif args.model == 'DIMON_FLAT':
    # DIMON_FLAT: Uses flattened inputs without masking/pooling
    # M_shape and M_par should be set in config (from loaded data if needed)
    if 'M_shape' not in config['model'] or 'M_par' not in config['model']:
        config['model']['M_shape'] = num_bc_nodes
        config['model']['M_par'] = num_bc_nodes
    model = opnn_darcy_flat(config)
else:
    raise ValueError(f"Unknown model: {args.model}")

# Move model to device
model = model.to(device)

# Print model parameters
for name, param in model.named_parameters():
    print(f"{name}: mean={param.mean().item():.6f}, std={param.std().item():.6f}")


def supervised_train(args, config, model, device, loaders, coors, BC_flags):
    """
    Supervised training function for data-driven approach
    Uses only MSE loss on solution values (no PDE residual)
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
    try:
        model.load_state_dict(torch.load(r'../res/saved_models/best_model_{}_{}_sup.pkl'.format(args.data, args.model), map_location=device))
        print('Loaded pre-trained model')
    except:
        print('No pre-trained model found.')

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
                    torch.save(model.state_dict(), r'../res/saved_models/best_model_{}_{}_sup.pkl'.format(args.data, args.model))
                    min_val_err = err

            # Train one epoch
            model.train()
            for (par, out) in train_loader:

                # Prepare data
                batch = par.shape[0]
                par = par.float().to(device)  # (B, M', 3)
                out = out.float().to(device)  # (B, M)

                # Expand coordinates for batch
                x_coor_batch = x_coor.repeat(batch, 1)  # (B, M)
                y_coor_batch = y_coor.repeat(batch, 1)  # (B, M)

                # Create par_flag (all ones since all boundary nodes are valid)
                par_flag = torch.ones((batch, par.shape[1]), device=device)  # (B, M')

                # Extract shape coordinates (boundary coordinates)
                shape_coor = par[:, :, :2]  # (B, M', 2)
                shape_flag = torch.ones((batch, par.shape[1]), device=device)  # (B, M')

                # Model forward
                if args.model == 'FNO':
                    pred = model.forward_darcy(x_coor_batch, y_coor_batch, par, par_flag, shape_coor, shape_flag)
                elif args.model == 'DIMON':
                    pred = model.forward_darcy(x_coor_batch, y_coor_batch, par, par_flag, shape_coor, shape_flag)
                elif args.model == 'DIMON_FLAT':
                    pred = model.forward_darcy(x_coor_batch, y_coor_batch, par, par_flag, shape_coor, shape_flag)

                # Compute loss
                loss = mse(pred, out)

                # Store the loss
                avg_loss += loss.detach().cpu().item()

                # Update parameters
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    # Final model test
    model.load_state_dict(torch.load(r'../res/saved_models/best_model_{}_{}_sup.pkl'.format(args.data, args.model)))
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
    for (par, out) in loader:

        # Move the batch data to device
        batch = par.shape[0]
        par = par.float().to(device)
        out = out.float().to(device)

        # Create par_flag
        par_flag = torch.ones((batch, par.shape[1]), device=device)

        # Extract shape coordinates
        shape_coor = par[:, :, :2]
        shape_flag = torch.ones((batch, par.shape[1]), device=device)

        # Model forward
        pred = model.forward_darcy(x_coor.repeat(batch, 1), y_coor.repeat(batch, 1),
                                   par, par_flag, shape_coor, shape_flag)

        L2_relative = (torch.norm(pred - out, dim=-1) / torch.norm(out, dim=-1))
        mean_relative_L2 += torch.sum(L2_relative)
        num += par.shape[0]

    mean_relative_L2 /= num
    mean_relative_L2 = mean_relative_L2.detach().cpu().item()

    return mean_relative_L2


def test(model, loader, coors, device, args):
    """
    Testing function with visualization
    """
    import matplotlib.pyplot as plt

    x_coor = coors[:, 0].unsqueeze(0).float().to(device)
    y_coor = coors[:, 1].unsqueeze(0).float().to(device)

    mean_relative_L2 = 0
    num = 0
    max_relative_err = -1
    min_relative_err = np.inf

    for (par, out) in loader:

        # Move the batch data to device
        batch = par.shape[0]
        par = par.float().to(device)
        out = out.float().to(device)

        # Create par_flag
        par_flag = torch.ones((batch, par.shape[1]), device=device)

        # Extract shape coordinates
        shape_coor = par[:, :, :2]
        shape_flag = torch.ones((batch, par.shape[1]), device=device)

        # Model forward
        pred = model.forward_darcy(x_coor.repeat(batch, 1), y_coor.repeat(batch, 1),
                                   par, par_flag, shape_coor, shape_flag)

        L2_relative = (torch.norm(pred - out, dim=-1) / torch.norm(out, dim=-1))

        # Find the max and min error sample in this batch
        max_err, max_err_idx = torch.topk(L2_relative, 1)
        if max_err > max_relative_err:
            max_relative_err = max_err
            worst_f = pred[max_err_idx, :].detach().cpu().numpy()
            worst_gt = out[max_err_idx, :].detach().cpu().numpy()
        min_err, min_err_idx = torch.topk(-L2_relative, 1)
        min_err = -min_err
        if min_err < min_relative_err:
            min_relative_err = min_err
            best_f = pred[min_err_idx, :].detach().cpu().numpy()
            best_gt = out[min_err_idx, :].detach().cpu().numpy()

        # Compute average error
        mean_relative_L2 += torch.sum(L2_relative).detach().cpu().item()
        num += par.shape[0]

    mean_relative_L2 /= num

    # Make the coordinates to numpy
    coor_x = x_coor[0].detach().cpu().numpy()
    coor_y = y_coor[0].detach().cpu().numpy()

    # Compute appropriate color bar range
    max_color = np.amax([np.amax(worst_gt), np.amax(best_gt)])
    min_color = np.amin([np.amin(worst_gt), np.amin(best_gt)])

    # Make a plot
    cm = plt.cm.get_cmap('RdYlBu')
    plt.figure(figsize=(15, 8), dpi=400)
    plt.subplot(2, 3, 1)
    plt.scatter(coor_x, coor_y, c=worst_f, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
    plt.colorbar()
    plt.title('Prediction (worst case)', fontsize=15)
    plt.subplot(2, 3, 2)
    plt.scatter(coor_x, coor_y, c=worst_gt, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
    plt.title('Ground Truth (worst case)', fontsize=15)
    plt.colorbar()
    plt.subplot(2, 3, 3)
    plt.scatter(coor_x, coor_y, c=np.abs(worst_f - worst_gt), cmap=cm, vmin=0, vmax=max_color, marker='o', s=5)
    plt.title('Absolute Error (worst case)', fontsize=15)
    plt.colorbar()
    plt.subplot(2, 3, 4)
    plt.scatter(coor_x, coor_y, c=best_f, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
    plt.colorbar()
    plt.title('Prediction (best case)', fontsize=15)
    plt.subplot(2, 3, 5)
    plt.scatter(coor_x, coor_y, c=best_gt, cmap=cm, vmin=min_color, vmax=max_color, marker='o', s=5)
    plt.title('Ground Truth (best case)', fontsize=15)
    plt.colorbar()
    plt.subplot(2, 3, 6)
    plt.scatter(coor_x, coor_y, c=np.abs(best_f - best_gt), cmap=cm, vmin=0, vmax=max_color, marker='o', s=5)
    plt.title('Absolute Error (best case)', fontsize=15)
    plt.colorbar()
    plt.savefig(r'../res/plots/sample_{}_{}_sup.png'.format(args.model, args.data))
    plt.close()

    return mean_relative_L2


# Run supervised training
supervised_train(args, config, model, device, (train_loader, val_loader, test_loader), coors, BC_flags)
