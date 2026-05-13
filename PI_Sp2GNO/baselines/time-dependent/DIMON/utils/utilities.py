"""
Utilities for Data-driven OPNN on 1D Burgers Equation
"""
import os
import numpy as np
import torch
import argparse

def ParseArgument():
    parser = argparse.ArgumentParser(description='OPNN for 1D Burgers')
    parser.add_argument('--epochs', type=int, default=10000, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=5000, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--ntrain', type=int, default=150, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=50, help='number of test samples')
    parser.add_argument('--vis-predictions', type=int, default=1, help='visualize predictions')
    parser.add_argument('--t-stride', type=int, default=5, help='time subsampling stride')
    args = parser.parse_args()
    return args

def to_numpy(input):
    if isinstance(input, torch.Tensor):
        return input.detach().cpu().numpy()
    elif isinstance(input, np.ndarray):
        return input
    else:
        raise TypeError('Unknown type of input')

def generate_burgers_data(ntrain, ntest, data_path='/scratch/scai/phd/aiz228171/PI-Sp2GNO_review_1/raw_data/ArDensED/Burgers1D/validation_data', num_t=None, T=2.0, t_stride=1):
    """
    Load 1D Burgers equation data from existing .npy files
    
    Data format: u_{case_idx}.npy with shape (T_steps, X_points)
    Available cases: 0-199
    """
    
    x = np.linspace(0, 1, 512)  # match physics loader: drop periodic endpoint
    t = np.linspace(0, T, 2002)  # 2002 time steps from data (T=2.0, dt=0.001)
    if t_stride > 1:
        t = t[::t_stride]
    if num_t is None or num_t <= 0:
        num_t = len(t)
    
    max_cases = 200  # Available cases are 0-199
    
    if ntrain + ntest > max_cases:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_cases} available. Using {max_cases} samples.")
        ntrain = min(ntrain, max_cases - ntest)
        ntest = min(ntest, max_cases - ntrain)
    
    train_u = []
    train_ic = []
    test_u = []
    test_ic = []
    
    for i in range(ntrain + ntest):
        file_name = os.path.join(data_path, f"u{i}.npy")
        u_full = np.load(file_name)
        u_full = u_full[:, :-1]
        if t_stride > 1:
            u_full = u_full[::t_stride, :]
        
        u0 = u_full[0, :]  # Initial condition
        u_sliced = u_full[:num_t, :]  # [num_t, num_x]
        
        if i < ntrain:
            train_ic.append(u0.reshape(1, -1))
            train_u.append(u_sliced.reshape(1, num_t, u_full.shape[1]))
        else:
            test_ic.append(u0.reshape(1, -1))
            test_u.append(u_sliced.reshape(1, num_t, u_full.shape[1]))
    
    train_ic = np.concatenate(train_ic, axis=0)
    train_u = np.concatenate(train_u, axis=0)
    test_ic = np.concatenate(test_ic, axis=0)
    test_u = np.concatenate(test_u, axis=0)
    
    u_mean = train_u.mean()
    u_std = train_u.std()
    
    ic_mean = train_ic.mean()
    ic_std = train_ic.std()
    
    train_u = (train_u - u_mean) / u_std
    test_u = (test_u - u_mean) / u_std
    train_ic = (train_ic - ic_mean) / ic_std
    test_ic = (test_ic - ic_mean) / ic_std
    
    print(f"Data normalization - U Mean: {u_mean:.6f}, U Std: {u_std:.6f}")
    print(f"Data normalization - IC Mean: {ic_mean:.6f}, IC Std: {ic_std:.6f}")
    
    return train_ic, train_u, test_ic, test_u, x, t[:num_t], (u_mean, u_std, ic_mean, ic_std)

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
