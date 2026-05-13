"""
Utilities for Data-driven GeoFNO on 1D Kuramoto-Sivashinsky Equation
"""
import os
import numpy as np
import torch
import argparse
import h5py


def ParseArgument():
    parser = argparse.ArgumentParser(description='GeoFNO for 1D Kuramoto-Sivashinsky')
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs to train')
    parser.add_argument('--device', type=str, default='cuda', help='computing device')
    parser.add_argument('--save-step', type=int, default=100, help='save checkpoint frequency')
    parser.add_argument('--test-model', type=int, default=0, help='test mode')
    parser.add_argument('--restart', type=int, default=0, help='restart from checkpoint')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size')
    parser.add_argument('--ntrain', type=int, default=2500, help='number of training samples')
    parser.add_argument('--ntest', type=int, default=500, help='number of test samples')
    parser.add_argument('--vis-predictions', type=int, default=1, help='visualize predictions')
    parser.add_argument('--T-in', type=int, default=10, help='number of input time steps')
    parser.add_argument('--T-out', type=int, default=1000, help='number of output time steps')
    parser.add_argument('--modes', type=int, default=16, help='number of Fourier modes')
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


def generate_ks_data(ntrain, ntest, data_path, T_in=10, T_out=40, t_stride=1):
    """
    Load 1D Kuramoto-Sivashinsky equation data from existing .mat files (HDF5 format)
    
    Data format (from h5py):
      - tt: (53, 1) - time steps
      - ut_all: (3000, 53, 97) - solution over time for all samples
      - x: (1, 97) - spatial coordinates
      
    KS equation: ∂u/∂t + u∂u/∂x + ∂²u/∂x² + ν∂⁴u/∂x⁴ = 0
    Domain: [0, 22π], periodic BC
    
    Returns:
        train_x: Training input [ntrain, num_pts, T_in]
        train_y: Training target [ntrain, num_pts, T_out]
        test_x: Test input [ntest, num_pts, T_in]
        test_y: Test target [ntest, num_pts, T_out]
        x_grid: Spatial grid
        t_grid: Time grid
    """
    
    with h5py.File(data_path, 'r') as f:
        tt = np.array(f['tt']).flatten()      # (53,)
        ut_all = np.array(f['ut_all'])        # (3000, 53, 97)
        x = np.array(f['x']).flatten()        # (97,)
    
    # ut_all shape: (N_samples, T, num_x)
    
    if t_stride > 1:
        tt = tt[::t_stride]
        ut_all = ut_all[:, ::t_stride, :]
    
    total_steps = ut_all.shape[1]
    num_pts = ut_all.shape[2]
    
    if T_out is None or T_out <= 0:
        T_out = total_steps - T_in
    if T_in + T_out > total_steps:
        T_in = max(1, total_steps - T_out)
    
    max_samples = ut_all.shape[0]
    
    if ntrain + ntest > max_samples:
        print(f"Warning: Requested {ntrain + ntest} samples but only {max_samples} available.")
        ntrain = min(ntrain, max_samples - ntest)
        ntest = min(ntest, max_samples - ntrain)
    
    # Prepare data: ut_all is (N, T, num_x), we need (N, num_x, T)
    ut_transposed = np.transpose(ut_all, (0, 2, 1))  # (N, num_x, T)
    
    # Split into input and output
    train_x = ut_transposed[:ntrain, :, :T_in]  # [ntrain, num_pts, T_in]
    train_y = ut_transposed[:ntrain, :, T_in:T_in + T_out]  # [ntrain, num_pts, T_out]
    
    test_x = ut_transposed[ntrain:ntrain+ntest, :, :T_in]
    test_y = ut_transposed[ntrain:ntrain+ntest, :, T_in:T_in + T_out]
    
    return train_x, train_y, test_x, test_y, x, tt[:T_in + T_out]


def generate_ks_data_dat(ntrain, ntest, data_path, T_in=10, T_out=1000, t_stride=1, dt=0.1):
    """
    Load 1D Kuramoto-Sivashinsky equation data from .dat files (from physics-informed setup)
    
    Returns:
        train_x: Training input [ntrain, num_pts, T_in]
        train_y: Training target [ntrain, num_pts, T_out]
        test_x: Test input [ntest, num_pts, T_in]
        test_y: Test target [ntest, num_pts, T_out]
        x_grid: Spatial grid
        t_grid: Time grid
    """
    all_x = []
    all_y = []
    
    # We'll use files ks_data_1.dat to ks_data_134.dat (if they exist)
    # We will slice them into windows of size T_in + T_out
    window_size = T_in + T_out
    
    # Grid info
    x_grid = np.linspace(0, 22*np.pi, 513)[:-1] # 512 points
    t_grid = None
    
    # Load up to 100 files for variety, limiting to available valid data
    for i in range(1, 101):
        file_path = os.path.join(data_path, f"ks_data_{i}.dat")
        if not os.path.exists(file_path):
            continue
            
        try:
            # Load with usecols to skip the potential last column and be robust
            u = np.loadtxt(file_path, delimiter=',', usecols=range(512), max_rows=6000)
        except Exception as e:
            print(f"Skipping {file_path} due to error: {e}")
            continue
            
        if t_stride > 1:
            u = u[::t_stride, :]
            
        if t_grid is None:
            t_grid = np.linspace(0, (u.shape[0]-1)*dt*t_stride, u.shape[0])
            
        num_t = u.shape[0]
        # Slice into windows
        # Increase stride of window selection if we have too much data
        stride = window_size // 2
        for start in range(0, num_t - window_size, stride):
            window = u[start:start + window_size, :].T # [512, window_size]
            all_x.append(window[:, :T_in])
            all_y.append(window[:, T_in:])
            
    if len(all_x) == 0:
        raise ValueError(f"No data could be loaded from {data_path}")

    all_x = np.stack(all_x, axis=0) # [N, 512, T_in]
    all_y = np.stack(all_y, axis=0) # [N, 512, T_out]
    
    # Shuffle and split
    indices = np.arange(all_x.shape[0])
    np.random.seed(0)
    np.random.shuffle(indices)
    
    all_x = all_x[indices]
    all_y = all_y[indices]
    
    total_samples = all_x.shape[0]
    if ntrain + ntest > total_samples:
        print(f"Warning: Requested {ntrain + ntest} but only {total_samples} available.")
        ntrain = int(0.8 * total_samples)
        ntest = total_samples - ntrain
        
    train_x = all_x[:ntrain]
    train_y = all_y[:ntrain]
    test_x = all_x[ntrain:ntrain+ntest]
    test_y = all_y[ntrain:ntrain+ntest]
    
    return train_x, train_y, test_x, test_y, x_grid, t_grid[:T_in + T_out]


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
