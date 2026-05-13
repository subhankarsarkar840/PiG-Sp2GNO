"""
Utilities for Data-driven GeoFNO on 1D Burgers Equation
"""
import os
import numpy as np
import torch
import argparse


def ParseArgument():
    parser = argparse.ArgumentParser(description='GeoFNO for 1D Burgers')
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=5000, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--ntrain', type=int, default=150, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=50, help='number of test samples')
    parser.add_argument('--vis-predictions', type=int, default=1, help='visualize predictions')
    parser.add_argument('--T-in', type=int, default=10, help='number of input time steps')
    parser.add_argument('--T-out', type=int, default=10, help='number of output time steps')
    parser.add_argument('--modes', type=int, default=16, help='number of Fourier modes')
    parser.add_argument('--width', type=int, default=32, help='network width')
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


def generate_burgers_data(ntrain, ntest, data_path='../../../../raw_data/ArDensED/Burgers1D/validation_data',
                          T_in=10, T_out=400, T=2.0, t_stride=1):
    """
    Load 1D Burgers equation data from existing .npy files
    
    Data format: u_{case_idx}.npy with shape (T_steps, X_points)
    Available cases: 0-199
    
    Args:
        ntrain: Number of training samples
        ntest: Number of test samples
        data_path: Path to data directory
        num_t: Number of time steps to use
        T: Total time
    
    Returns:
        train_x: Training input [ntrain, num_pts, T_in]
        train_y: Training target [ntrain, num_pts, T_out]
        test_x: Test input [ntest, num_pts, T_in]
        test_y: Test target [ntest, num_pts, T_out]
        x_grid: Spatial grid
        t_grid: Time grid
    """
    
    x = np.linspace(0, 1, 512)  # match physics loader: drop periodic endpoint
    t = np.linspace(0, T, 2002)  # 2002 time steps from data (T=2.0, dt=0.001)
    if t_stride > 1:
        t = t[::t_stride]
    total_steps = len(t)
    if T_out is None or T_out <= 0:
        T_out = total_steps - T_in
    if T_in + T_out > total_steps:
        T_in = max(1, total_steps - T_out)
    
    max_cases = 200  # Available cases are 0-199
    
    if ntrain + ntest > max_cases:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_cases} available. Using {max_cases} samples.")
        ntrain = min(ntrain, max_cases - ntest)
        ntest = min(ntest, max_cases - ntrain)
    
    train_x = []
    train_y = []
    test_x = []
    test_y = []
    
    for i in range(ntrain + ntest):
        file_name = os.path.join(data_path, f"u{i}.npy")
        u_full = np.load(file_name)
        u_full = u_full[:, :-1]
        if t_stride > 1:
            u_full = u_full[::t_stride, :]
        
        # Use first T_in + T_out time steps
        u_sliced = u_full[:T_in + T_out, :]
        u_transposed = u_sliced.T  # [num_pts, T_in + T_out]
        
        # Split into input and output
        x_data = u_transposed[:, :T_in]  # [num_pts, T_in]
        y_data = u_transposed[:, T_in:T_in + T_out]  # [num_pts, T_out]
        
        if i < ntrain:
            train_x.append(x_data)
            train_y.append(y_data)
        else:
            test_x.append(x_data)
            test_y.append(y_data)
    
    train_x = np.stack(train_x, axis=0)  # [ntrain, num_pts, T_in]
    train_y = np.stack(train_y, axis=0)  # [ntrain, num_pts, T_out]
    test_x = np.stack(test_x, axis=0)  # [ntest, num_pts, T_in]
    test_y = np.stack(test_y, axis=0)  # [ntest, num_pts, T_out]
    
    return train_x, train_y, test_x, test_y, x, t[:T_in + T_out]


def create_space_time_grid(x, t):
    """
    Create [t, x] coordinate grid for visualization
    
    Args:
        x: Spatial grid [num_pts]
        t: Time grid [num_t]
    
    Returns:
        tx_ext: Coordinate grid [num_t, num_pts, 2]
    """
    num_t = len(t)
    num_x = len(x)
    
    tx_ext = np.zeros((num_t, num_x, 2))
    for i in range(num_t):
        tx_ext[i, :, 0] = t[i]
        tx_ext[i, :, 1] = x
    
    return tx_ext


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
