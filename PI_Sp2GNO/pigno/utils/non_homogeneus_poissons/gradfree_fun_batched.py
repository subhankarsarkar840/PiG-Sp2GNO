"""
Batched gradient-free functions for Poisson's equation.
This version supports batch processing with vectorized operations.
"""

import torch
from torch import Tensor
import torch.nn as nn
import numpy as np

torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GradientFreeBatched(nn.Module):
    def __init__(self, x_f_train):
        """
        Initialize the gradient-free loss computation module.
        
        Args:
            x_f_train: Tensor of shape (N, 2) containing the coordinates of all points.
        """
        super(GradientFreeBatched, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 12  # Number of neighbors
        self.radius = 0.0625  # Neighbor search radius
        self.dtype = torch.float32
        
        # Precompute neighbor indices and inverse matrices
        self.n_index = self._compute_neighbour_index(x_f_train)
        self.inv_mat = self._compute_inverse_index(x_f_train, self.n_index)
        self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(x_f_train)
        
    def _compute_neighbour_index(self, X_f_train):
        """
        Compute neighbor indices for all points using vectorized operations.
        
        Args:
            X_f_train: Tensor of shape (N, 2)
            
        Returns:
            Tensor of shape (N, nr) containing neighbor indices
        """
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf')
        
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]
        
        return neighbor_indices

    def _compute_inverse_index(self, X_f_train, neighbor_indices):
        """
        Compute inverse matrices for gradient computation.
        
        Args:
            X_f_train: Tensor of shape (N, 2)
            neighbor_indices: Tensor of shape (N, nr)
            
        Returns:
            Tensor of shape (N, nr, 2, 2) containing inverse matrices
        """
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]
        
        # Gather neighbor coordinates
        x_ngr = torch.gather(
            X_f_train.unsqueeze(1).expand(-1, nr, -1),
            dim=0,
            index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1])
        )
        
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        
        md = torch.matmul(dx.transpose(-1, -2), dx)  # Shape: [N, 2, 2]
        
        # Add regularization for numerical stability
        md_inv = torch.linalg.inv(md + 1e-6 * torch.eye(2, dtype=self.dtype, device=X_f_train.device).unsqueeze(0))
        
        # Repeat for each neighbor
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1)  # Shape: [N, nr, 2, 2]
        
        return md_inv_repeated

    def _compute_del_x_Sigma_inv(self, xx):
        """
        Precompute del_x * Sigma_inv for gradient computation.
        
        Args:
            xx: Tensor of shape (N, 2)
            
        Returns:
            Tensor of shape (N, nr, 2)
        """
        n_index = self.n_index
        m = n_index.shape[1]
        
        x_ngr = torch.gather(
            xx.unsqueeze(1).expand(-1, m, -1),
            dim=0,
            index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1])
        )
        
        x_d = x_ngr - xx.unsqueeze(1)  # (N, nr, 2)
        
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        
        return x_contracted

    def _compute_gradient_batched(self, scalar_field):
        """
        Compute gradient of a scalar field using stochastic projection method.
        Batched version that processes multiple samples simultaneously.
        
        Args:
            scalar_field: Tensor of shape (B, N, 1) - scalar field values
            
        Returns:
            Tensor of shape (B, N, 2) - gradient [du/dx, du/dy]
        """
        batch_size, num_points, _ = scalar_field.shape
        nr = self.n_index.shape[1]
        
        # Expand neighbor indices for batch processing
        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1)  # (B, N, nr)
        
        # Create batch indices for advanced indexing
        batch_indices = torch.arange(batch_size, device=scalar_field.device).view(-1, 1, 1).expand(-1, num_points, nr)
        
        # Get neighbor values using advanced indexing
        U_ngr = scalar_field[batch_indices, expanded_n_index, :]  # (B, N, nr, 1)
        
        # Compute difference
        U_d = U_ngr - scalar_field.unsqueeze(2)  # (B, N, nr, 1)
        
        # Expand precomputed del_x_Sigma_inv for batch
        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1)  # (B, N, nr, 2)
        
        # Compute gradient
        grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded)  # (B, N, 2)
        
        return grad

    def _compute_second_derivative_batched(self, first_derivative):
        """
        Compute second derivative from first derivative.
        
        Args:
            first_derivative: Tensor of shape (B, N, 2) - [du/dx, du/dy]
            
        Returns:
            Tensor of shape (B, N, 4) - [d²u/dx², d²u/dxdy, d²u/dydx, d²u/dy²]
        """
        batch_size, num_points, _ = first_derivative.shape
        nr = self.n_index.shape[1]
        
        # Expand neighbor indices for batch processing
        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1)  # (B, N, nr)
        
        # Create batch indices
        batch_indices = torch.arange(batch_size, device=first_derivative.device).view(-1, 1, 1).expand(-1, num_points, nr)
        
        # Get neighbor values
        U_ngr = first_derivative[batch_indices, expanded_n_index, :]  # (B, N, nr, 2)
        
        # Compute difference
        U_d = U_ngr - first_derivative.unsqueeze(2)  # (B, N, nr, 2)
        
        # Expand precomputed del_x_Sigma_inv for batch
        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1)  # (B, N, nr, 2)
        
        # Compute second derivatives
        # u_xds shape: (B, N, 2, 2) for [d(u_x)/dx, d(u_x)/dy], [d(u_y)/dx, d(u_y)/dy]
        second_deriv = torch.einsum('bijr,bijk->bikr', U_d, del_x_Sigma_inv_expanded)  # (B, N, 2, 2)
        
        # Reshape to (B, N, 4): [u_xx, u_xy, u_yx, u_yy]
        return second_deriv.reshape(batch_size, num_points, 4)

    def loss_BC(self, up, usol):
        """
        Compute boundary condition loss.
        
        Args:
            up: Predicted boundary values (B, num_bc_points, 1)
            usol: Ground truth boundary values (B, num_bc_points, 1)
            
        Returns:
            Scalar loss value
        """
        return self.loss_function(up, usol)

    def loss_PDE(self, s_xy, u, x_to_train_f):
        """
        Compute PDE residual loss for Poisson's equation: u_xx + u_yy = s_xy
        
        Args:
            s_xy: Source term, shape (B, N, 1)
            u: Solution field, shape (B, N, 1)
            x_to_train_f: Coordinates, shape (N, 2) - not used but kept for API compatibility
            
        Returns:
            Scalar loss value
        """
        # Compute first derivatives
        u_x_y = self._compute_gradient_batched(u)  # (B, N, 2)
        
        # Compute second derivatives
        u_xx_yy = self._compute_second_derivative_batched(u_x_y)  # (B, N, 4)
        
        # Extract u_xx and u_yy
        u_xx = u_xx_yy[..., [0]]  # (B, N, 1)
        u_yy = u_xx_yy[..., [3]]  # (B, N, 1)
        
        # Poisson's equation: u_xx + u_yy - f = 0
        f = u_xx + u_yy - s_xy
        f_hat = torch.zeros_like(f)
        
        loss_f = self.loss_function(f, f_hat)
        return loss_f

    def loss(self, s_xy, up, usol, x_to_train_f, u):
        """
        Compute total physics-informed loss.
        
        Args:
            s_xy: Source term, shape (B, N, 1)
            up: Predicted boundary values, shape (B, num_bc_points, 1)
            usol: Ground truth boundary values, shape (B, num_bc_points, 1)
            x_to_train_f: Coordinates, shape (N, 2)
            u: Full solution field, shape (B, N, 1)
            
        Returns:
            Scalar total loss value
        """
        loss_u = self.loss_BC(up, usol)
        loss_f = self.loss_PDE(s_xy, u, x_to_train_f)
        
        loss_val = 1000 * loss_u + loss_f
        return loss_val
