"""
Utilities for Data-driven GeoFNO on 2D Allen-Cahn Equation
"""
import os
import numpy as np
import torch
import argparse
import h5py


def ParseArgument():
    parser = argparse.ArgumentParser(description='GeoFNO for 2D Allen-Cahn')
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=100, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=12, help='batch size')
    parser.add_argument('--ntrain', type=int, default=800, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=50, help='number of test samples')
    parser.add_argument('--vis-predictions', type=int, default=1, help='visualize predictions')
    parser.add_argument('--T-in', type=int, default=10, help='number of input time steps')
    parser.add_argument('--T-out', type=int, default=50, help='number of output time steps')
    parser.add_argument('--modes', type=int, default=12, help='number of Fourier modes')
    parser.add_argument('--width', type=int, default=32, help='network width')
    parser.add_argument('--t-stride', type=int, default=1, help='time subsampling stride')
    args = parser.parse_args()
    return args


def to_numpy(input):
    if isinstance(input, torch.Tensor):
        return input.detach().cpu().numpy()
    elif isinstance(input, np.ndarray):
        return input
    else:
        raise TypeError('Unknown type of input')


def generate_allencahn_data(ntrain, ntest, data_path, T_in=10, T_out=50, t_stride=1):
    """
    Load 2D Allen-Cahn equation data from existing .mat files (HDF5 format)
    Matches the input/output structure of the physics-informed curriculum script:
    - Input: Initial condition repeated T_in times
    - Output: Solution from step 1 to T_out
    
    Data format (from h5py):
      - initial: (N_samples, 65, 65) - initial conditions
      - sol: (N_samples, 51, 65, 65) - solution over time
      - t: (1, 51) - time steps
      - x: (1, 65) - spatial coordinates
    
    Returns:
        train_x: Training input [ntrain, H, W, T_in]
        train_y: Training target [ntrain, H, W, T_out]
        test_x: Test input [ntest, H, W, T_in]
        test_y: Test target [ntest, H, W, T_out]
        x_grid: Spatial grid (1D)
        t_grid: Time grid
        spatial_shape: (H, W) tuple
    """
    
    with h5py.File(data_path, 'r') as f:
        sol = np.array(f['sol'])          # (850, 51, 65, 65)
        t = np.array(f['t']).flatten()    # (51,)
        x = np.array(f['x']).flatten()    # (65,)
    
    # sol shape: (N_samples, T, H, W) where T=51 (0 to 50)
    
    if t_stride > 1:
        t = t[::t_stride]
        sol = sol[:, ::t_stride, :, :]
    
    total_steps = sol.shape[1] - 1  # 50 prediction steps
    H, W = sol.shape[2], sol.shape[3]
    
    if T_out is None or T_out <= 0 or T_out > total_steps:
        T_out = total_steps
    
    max_samples = sol.shape[0]
    
    if ntrain + ntest > max_samples:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_samples} available.")
        ntrain = min(ntrain, max_samples - ntest)
        ntest = min(ntest, max_samples - ntrain)
    
    # sol_transposed is (N, H, W, T)
    sol_transposed = np.transpose(sol, (0, 2, 3, 1))
    
    # In physics-informed curriculum learning, input is IC repeated T_in times
    # IC is sol[:, 0, :, :] -> in sol_transposed it is sol_transposed[:, :, :, 0]
    ic = sol_transposed[:, :, :, 0:1] # [N, H, W, 1]
    input_data = np.repeat(ic, T_in, axis=-1) # [N, H, W, T_in]
    
    # Target is from step 1 to T_out
    output_data = sol_transposed[:, :, :, 1:T_out + 1] # [N, H, W, T_out]
    
    # Split into train and test
    train_x = input_data[:ntrain]
    train_y = output_data[:ntrain]
    test_x = input_data[ntrain:ntrain+ntest]
    test_y = output_data[ntrain:ntrain+ntest]
    
    return train_x, train_y, test_x, test_y, x, t[1:T_out + 1], (H, W)


def create_space_time_grid_2d(grid, t):
    """
    Create [t, x, y] coordinate grid for visualization
    
    Args:
        grid: (num_pts, 2) spatial coordinates
        t: (num_t,) time coordinates
    
    Returns:
        txy_ext: (num_t * num_pts, 3) - [t, x, y] coordinates
    """
    num_t = len(t)
    num_pts = grid.shape[0]
    
    txy_ext = np.zeros((num_t, num_pts, 3))
    for i in range(num_t):
        txy_ext[i, :, 0] = t[i]
        txy_ext[i, :, 1] = grid[:, 0]
        txy_ext[i, :, 2] = grid[:, 1]
    
    txy_ext = txy_ext.reshape(-1, 3)
    return txy_ext


class LpLoss:
    """
    Lp Loss for training
    
    Computes relative Lp norm loss: ||pred - target||_p / ||target||_p
    """
    def __init__(self, p=2, reduction=True):
        self.p = p
        self.reduction = reduction
    
    def __call__(self, pred, target):
        num_examples = pred.size(0)
        diff_norms = torch.norm(pred.view(num_examples, -1) - target.view(num_examples, -1), self.p, 1)
        target_norms = torch.norm(target.view(num_examples, -1), self.p, 1)
        
        if self.reduction:
            return torch.mean(diff_norms / target_norms)
        return diff_norms / target_norms


def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
