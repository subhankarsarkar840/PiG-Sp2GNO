"""
Dataset class for Darcy 3D problem.
Loads permeability and pressure data from FV-PIFNO dataset.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from .utilities3 import GaussianNormalizer


class Darcy3DDataset(Dataset):
    """
    Dataset for 3D Darcy flow problem.
    
    Data format:
        - permeability.npy: (N_samples, N_points) permeability field
        - pressure.npy: (N_samples, N_points) pressure field
    """

    def __init__(self, data_path, ntrain, ntest, normalized=True):
        
        self.normalized = normalized
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        
        # Load data
        if os.path.isfile(data_path):
            data_dir = os.path.dirname(data_path)
        else:
            data_dir = data_path
            
        perm_path = os.path.join(data_dir, 'permeability.npy')
        press_path = os.path.join(data_dir, 'pressure.npy')
        
        # Load raw flat data (F-order in memory)
        x_train_full = torch.tensor(np.load(perm_path), dtype=torch.float)
        y_train_full = torch.tensor(np.load(press_path), dtype=torch.float)
        
        # Determine Grid
        total_points = x_train_full.shape[1]
        if total_points == 12500:
            self.sx, self.sy, self.sz = 50, 50, 5
        else:
            side = int(round(total_points**(1/3)))
            self.sx, self.sy, self.sz = side, side, side
        
        self.N = self.sx * self.sy * self.sz

        # Re-order Data from F to C
        def reorder_f_to_c(data_tensor, sx, sy, sz):
            data_np = data_tensor.numpy()
            data_3d = data_np.reshape(-1, sx, sy, sz, 1, order='F')
            data_flat_c = data_3d.reshape(-1, sx*sy*sz)
            return torch.tensor(data_flat_c, dtype=torch.float)

        print("Re-ordering data from Fortran-order to C-order...")
        x_train_full = reorder_f_to_c(x_train_full, self.sx, self.sy, self.sz)
        y_train_full = reorder_f_to_c(y_train_full, self.sx, self.sy, self.sz)

        # Split Train/Test
        x_train = x_train_full[:ntrain, :]
        y_train = y_train_full[:ntrain, :]
        x_test = x_train_full[ntrain:ntrain+ntest, :]
        y_test = y_train_full[ntrain:ntrain+ntest, :]

        # Prepare for normalization
        x_train_reshaped = x_train.view(-1, self.sx, self.sy, self.sz, 1)
        x_test_reshaped = x_test.view(-1, self.sx, self.sy, self.sz, 1)

        # Normalize
        self.x_normalizer = GaussianNormalizer(x_train_reshaped)
        self.y_normalizer = GaussianNormalizer(y_train.view(-1, self.sx, self.sy, self.sz, 1))
        
        train_a_normalized = self.x_normalizer.encode(x_train_reshaped)
        test_a_normalized = self.x_normalizer.encode(x_test_reshaped)
        train_y_normalized = self.y_normalizer.encode(y_train.view(-1, self.sx, self.sy, self.sz, 1))
        test_y_normalized = self.y_normalizer.encode(y_test.view(-1, self.sx, self.sy, self.sz, 1))

        # Store data
        if self.normalized:
            self.coeffs = [train_a_normalized[i].reshape(-1, 1) for i in range(ntrain)] + \
                         [test_a_normalized[i].reshape(-1, 1) for i in range(ntest)]
            self.u = [train_y_normalized[i].reshape(-1, 1) for i in range(ntrain)] + \
                     [test_y_normalized[i].reshape(-1, 1) for i in range(ntest)]
        else:
            self.coeffs = [x_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                          [x_test[i].reshape(-1, 1) for i in range(ntest)]
            self.u = [y_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                     [y_test[i].reshape(-1, 1) for i in range(ntest)]
        
        # Store unnormalized for physics loss
        self.coeffs_unnorm = [x_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                             [x_test[i].reshape(-1, 1) for i in range(ntest)]
        self.u_unnorm = [y_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                        [y_test[i].reshape(-1, 1) for i in range(ntest)]

        # Generate grid coordinates
        self.pos = self._get_grid()
        
        print(f"Loaded Darcy 3D dataset: {ntrain} train, {ntest} test samples")
        print(f"Grid size: {self.sx} x {self.sy} x {self.sz} = {self.N} points")

    def _get_grid(self):
        """Generate 3D grid coordinates in C-order"""
        gridx = torch.linspace(0, 100, self.sx)
        gridy = torch.linspace(0, 100, self.sy)
        gridz = torch.linspace(0, 20, self.sz)
        
        # Create meshgrid in C-order (x varies slowest, z varies fastest)
        X, Y, Z = torch.meshgrid(gridx, gridy, gridz, indexing='ij')
        pos = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
        
        return pos  # (N, 3)

    def __getitem__(self, index):
        return {
            'x': self.coeffs[index],          # (N, 1) permeability
            'y': self.u[index],               # (N, 1) pressure
            'x_unnorm': self.coeffs_unnorm[index],
            'y_unnorm': self.u_unnorm[index],
            'pos': self.pos,                  # (N, 3) coordinates
        }

    def __len__(self):
        return self.N_samples
