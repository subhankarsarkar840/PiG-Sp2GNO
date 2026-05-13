"""
Utilities for Data-driven OPNN on 1D Kuramoto-Sivashinsky (KS) Equation
"""
import os
import numpy as np
import torch
import argparse
import h5py

def ParseArgument():
    parser = argparse.ArgumentParser(description='OPNN for 1D Kuramoto-Sivashinsky')
    parser.add_argument('--epochs', type=int, default=50000, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=5000, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--ntrain', type=int, default=2500, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=500, help='number of test samples')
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

def generate_ks_data(ntrain, ntest, data_path, num_t=None, t_stride=1):
    """
    Load 1D Kuramoto-Sivashinsky equation data from existing .mat files (HDF5 format)
    
    Data format (from h5py):
      - tt: (53, 1) - time steps
      - ut_all: (3000, 53, 97) - solution over time for all samples
      - x: (1, 97) - spatial coordinates
      
    KS equation: ∂u/∂t + u∂u/∂x + ∂²u/∂x² + ν∂⁴u/∂x⁴ = 0
    Domain: [0, 22π], periodic BC
    """
    
    with h5py.File(data_path, 'r') as f:
        tt = np.array(f['tt']).flatten()      # (53,)
        ut_all = np.array(f['ut_all'])        # (3000, 53, 97)
        x = np.array(f['x']).flatten()        # (97,)
    
    # ut_all shape: (N_samples, T, num_x)
    
    if t_stride > 1:
        tt = tt[::t_stride]
        ut_all = ut_all[:, ::t_stride, :]
    
    if num_t is None or num_t <= 0:
        num_t = ut_all.shape[1]
    
    max_samples = ut_all.shape[0]
    
    if ntrain + ntest > max_samples:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_samples} available.")
        ntrain = min(ntrain, max_samples - ntest)
        ntest = min(ntest, max_samples - ntrain)
    
    # Split data
    train_ic = ut_all[:ntrain, 0, :]  # Initial condition: first time step
    train_u = ut_all[:ntrain, :num_t, :]  # (ntrain, num_t, num_x)
    
    test_ic = ut_all[ntrain:ntrain+ntest, 0, :]
    test_u = ut_all[ntrain:ntrain+ntest, :num_t, :]
    
    # Normalize
    u_mean = train_u.mean()
    u_std = train_u.std()
    
    ic_mean = train_ic.mean()
    ic_std = train_ic.std()
    
    train_u_norm = (train_u - u_mean) / u_std
    test_u_norm = (test_u - u_mean) / u_std
    train_ic_norm = (train_ic - ic_mean) / ic_std
    test_ic_norm = (test_ic - ic_mean) / ic_std
    
    print(f"Data normalization - U Mean: {u_mean:.6f}, U Std: {u_std:.6f}")
    print(f"Data normalization - IC Mean: {ic_mean:.6f}, IC Std: {ic_std:.6f}")
    
    return train_ic_norm, train_u_norm, test_ic_norm, test_u_norm, x, tt[:num_t], (u_mean, u_std, ic_mean, ic_std)

def create_space_time_grid(x, t):
    """
    Create [t, x] coordinate grid for OPNN trunk network
    """
    num_t = len(t)
    num_x = len(x)
    
    tx_ext = np.zeros((num_t, num_x, 2))
    for i in range(num_t):
        tx_ext[i, :, 0] = t[i]
        tx_ext[i, :, 1] = x
    
    tx_ext = tx_ext.reshape(-1, 2)
    return tx_ext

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
