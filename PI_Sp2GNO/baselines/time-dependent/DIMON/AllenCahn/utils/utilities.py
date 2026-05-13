"""
Utilities for Data-driven OPNN on 2D Allen-Cahn Equation
"""
import os
import numpy as np
import torch
import argparse
import h5py

def ParseArgument():
    parser = argparse.ArgumentParser(description='OPNN for 2D Allen-Cahn')
    parser.add_argument('--epochs', type=int, default=10000, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=5000, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--ntrain', type=int, default=800, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=50, help='number of test samples')
    parser.add_argument('--vis-predictions', type=int, default=1, help='visualize predictions')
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

def generate_allencahn_data(ntrain, ntest, data_path, num_t=None, T=1.0, t_stride=1, normalize=False):
    """
    Load 2D Allen-Cahn equation data from existing .mat files (HDF5 format)
    
    Data format (from h5py):
      - initial: (N_samples, 65, 65) - initial conditions
      - sol: (N_samples, 51, 65, 65) - solution over time
      - t: (1, 51) - time steps
      - x: (1, 65) - spatial coordinates
    """
    
    with h5py.File(data_path, 'r') as f:
        initial = np.array(f['initial'])  # (850, 65, 65)
        sol = np.array(f['sol'])          # (850, 51, 65, 65)
        t = np.array(f['t']).flatten()    # (51,)
        x = np.array(f['x']).flatten()    # (65,)
    
    # Transpose to match expected format: (N_samples, T, H, W)
    # sol is already (N_samples, T, H, W) from h5py
    
    if t_stride > 1:
        t = t[::t_stride]
        sol = sol[:, ::t_stride, :, :]
    
    # Drop t0 to match t1..t50 targets
    sol = sol[:, 1:, :, :]
    t = t[1:]

    if num_t is None or num_t <= 0:
        num_t = sol.shape[1]
    
    max_samples = sol.shape[0]
    
    if ntrain + ntest > max_samples:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_samples} available.")
        ntrain = min(ntrain, max_samples - ntest)
        ntest = min(ntest, max_samples - ntrain)
    
    # Split data
    train_ic = initial[:ntrain]  # (ntrain, 65, 65)
    train_u = sol[:ntrain, :num_t]  # (ntrain, num_t, 65, 65)
    
    test_ic = initial[ntrain:ntrain+ntest]  # (ntest, 65, 65)
    test_u = sol[ntrain:ntrain+ntest, :num_t]  # (ntest, num_t, 65, 65)
    
    # Flatten spatial dimensions for OPNN: (N, T, H*W)
    train_u_flat = train_u.reshape(ntrain, num_t, -1)
    test_u_flat = test_u.reshape(ntest, num_t, -1)
    train_ic_flat = train_ic.reshape(ntrain, -1)
    test_ic_flat = test_ic.reshape(ntest, -1)
    
    if normalize:
        u_mean = train_u_flat.mean()
        u_std = train_u_flat.std()
        
        ic_mean = train_ic_flat.mean()
        ic_std = train_ic_flat.std()
        
        train_u_norm = (train_u_flat - u_mean) / u_std
        test_u_norm = (test_u_flat - u_mean) / u_std
        train_ic_norm = (train_ic_flat - ic_mean) / ic_std
        test_ic_norm = (test_ic_flat - ic_mean) / ic_std
        
        print(f"Data normalization - U Mean: {u_mean:.6f}, U Std: {u_std:.6f}")
        print(f"Data normalization - IC Mean: {ic_mean:.6f}, IC Std: {ic_std:.6f}")
    else:
        u_mean, u_std, ic_mean, ic_std = 0.0, 1.0, 0.0, 1.0
        train_u_norm = train_u_flat
        test_u_norm = test_u_flat
        train_ic_norm = train_ic_flat
        test_ic_norm = test_ic_flat
        print("Data normalization disabled (using raw values).")
    
    # Create 2D grid
    xx, yy = np.meshgrid(x, x)
    grid = np.stack([xx.flatten(), yy.flatten()], axis=-1)  # (65*65, 2)
    
    return train_ic_norm, train_u_norm, test_ic_norm, test_u_norm, grid, x, t[:num_t], (u_mean, u_std, ic_mean, ic_std)

def create_space_time_grid_2d(grid, t):
    """
    Create [t, x, y] coordinate grid for OPNN trunk network
    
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
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
