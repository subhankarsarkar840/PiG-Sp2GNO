import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.

import numpy as np
import time
#Set default dtype to float32
torch.set_default_dtype(torch.float) # This sets the default for new tensors
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import matplotlib.pyplot as plt


class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction ='mean')
        self.nr = 16
        self.radius =  0.024

        if x_f_train.ndim == 1:
            x_f_train = x_f_train.unsqueeze(-1)
        self.D = x_f_train.shape[1]
        self.dtype = x_f_train.dtype # Store dtype from input

        # Call the new versions of the methods
        self.n_index = self.neighbour_index(x_f_train)
        self.inv_mat = self.inverse_index(x_f_train, self.n_index)
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train)

    def neighbour_index(self, X_f_train):
        # X_f_train: (num_points, D)
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)

        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf')

        sorted_distances, sorted_indices = dist_squared.sort(dim=1)

        # valid_neighbor_mask identifies entries in sorted_distances[:, :self.nr] that are actual neighbors
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')

        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)

        # Assign valid neighbor indices; PyTorch handles the advanced indexing correctly
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]

        # Fill remaining -1 with the point's own index
        row_indices_fill = torch.arange(num_rows, device=X_f_train.device).view(-1, 1).expand_as(neighbor_indices)
        neighbor_indices[neighbor_indices == -1] = row_indices_fill[neighbor_indices == -1]

        return neighbor_indices

    def inverse_index(self, X_f_train, neighbor_indices):
        # X_f_train: (num_points, D)
        # neighbor_indices: (num_points, nr)
        # self.D contains the dimensionality

        # Use direct advanced indexing for clarity and correctness
        x_ngr = X_f_train[neighbor_indices]  # Shape: [num_points, nr, D]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [num_points, nr, D]

        # md = sum_neighbors(dx_transpose * dx) over nr dimension.
        # dx.transpose(-1, -2) gives (num_points, D, nr)
        # torch.matmul((N, D, nr), (N, nr, D)) gives (N, D, D)
        md = torch.matmul(dx.transpose(-1, -2), dx) # Shape: [num_points, D, D]

        # Regularization and inversion, using self.D and X_f_train's dtype/device
        regularizer = 1e-6 * torch.eye(self.D, dtype=self.dtype, device=X_f_train.device).unsqueeze(0)
        try:
            md_inv = torch.linalg.inv(md + regularizer) # Shape: [num_points, D, D]
        except torch._C._LinAlgError: # Catch specific linalg errors
            # print(f"Warning: Singular matrix in inverse_index. Using pseudo-inverse.")
            md_inv = torch.linalg.pinv(md + regularizer)
        except RuntimeError: # Catch other runtime errors during linalg operations
            # print(f"Warning: Runtime error during inversion in inverse_index. Using pseudo-inverse.")
            md_inv = torch.linalg.pinv(md + regularizer)


        # md_inv is (num_points, D, D). Need (num_points, nr, D, D)
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, self.nr, 1, 1)
        return md_inv_repeated

    def calc_del_x_Sigma_inv(self, xx):
        # xx: (num_points, D)
        # self.n_index: (num_points, nr) stored from __init__
        # self.inv_mat: (num_points, nr, D, D) stored from __init__

        # Use direct advanced indexing
        x_ngr = xx[self.n_index] # Shape: [num_points, nr, D]
        x_d = x_ngr - xx.unsqueeze(1) # Shape: [num_points, nr, D]

        # x_d:      (i=N, j=nr, p=D)
        # inv_mat:  (i=N, j=nr, p_dummy=D, k=D) -> self.inv_mat
        # Result:   (i=N, j=nr, k=D)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        return x_contracted

    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u

    def grad1(self, scalar_field):
        # scalar_field: (B, N, 1) or (B, N) where N is num_points
        # self.n_index: (N, nr)
        # self.del_x_Sigma_inv: (N, nr, D)

        if scalar_field.ndim == 2: # If (B,N) provided
            scalar_field = scalar_field.unsqueeze(-1) # Make it (B,N,1)
        
        batch_size, num_points, _ = scalar_field.shape # Last dim should be 1
        nr_neighbors = self.n_index.shape[1]

        # Expand n_index for batch: (N, nr) -> (B, N, nr)
        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, num_points, nr_neighbors)

        # Create batch_indices for advanced indexing (B, N, nr)
        batch_idx_for_gather = torch.arange(batch_size, device=scalar_field.device).view(batch_size, 1, 1).expand(batch_size, num_points, nr_neighbors)
        
        # U_ngr will be (B, N, nr, 1)
        U_ngr = scalar_field[batch_idx_for_gather, expanded_n_index, :]

        # U_d = U_ngr - scalar_val_at_point
        U_d = U_ngr - scalar_field.unsqueeze(2) # scalar_field.unsqueeze(2) is (B, N, 1, 1) -> U_d is (B, N, nr, 1)

        # Expand del_x_Sigma_inv for batch: (N, nr, D) -> (B, N, nr, D)
        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, num_points, nr_neighbors, self.D)

        # Einsum for gradient
        # U_d: (b,i,j,n=1) where n is feature dim of U (scalar)
        # del_x_Sigma_inv_expanded: (b,i,j,k=D) where k is spatial dim
        # Result grad: (b,i,k=D) -> (B, N, D)
        grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded)
        return grad

    def grad2(self, u_x_t):
        # u_x_t is the first gradient, shape (B, N, D)
        # self.n_index: (N, nr)
        # self.del_x_Sigma_inv: (N, nr, D)

        batch_size, num_points, d_dim = u_x_t.shape
        if d_dim != self.D:
            raise ValueError(f"Input gradient dimension {d_dim} does not match model dimension {self.D}")
        nr_neighbors = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, num_points, nr_neighbors)
        
        batch_idx_for_gather = torch.arange(batch_size, device=u_x_t.device).view(batch_size, 1, 1).expand(batch_size, num_points, nr_neighbors)
        
        U_grad_ngr = u_x_t[batch_idx_for_gather, expanded_n_index, :] # Shape: (B, N, nr, D)

        U_grad_d = U_grad_ngr - u_x_t.unsqueeze(2) # u_x_t.unsqueeze(2) is (B,N,1,D) -> U_grad_d is (B,N,nr,D)

        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, num_points, nr_neighbors, self.D)

        # Einsum for Hessian (matrix of second derivatives)
        # U_grad_d: (b,i,j,n=D) where n is dimension of the gradient vector
        # del_x_Sigma_inv_expanded: (b,i,j,m=D) where m is spatial dimension of operator
        # Result hessian: (b,i,n=D,m=D) -> (B, N, D, D)
        hessian = torch.einsum('bijn,bijm->binm', U_grad_d, del_x_Sigma_inv_expanded)
        return hessian

    def loss_PDE(self,ut,x_to_train_f,ut1):
        # Add batch dimension B=1 if inputs are (N, K)
        current_batch_size = 1
        if ut.ndim == 2:
            ut_b = ut.unsqueeze(0)
        else: # Assuming already batched
            ut_b = ut
            current_batch_size = ut_b.shape[0]

        if ut1.ndim == 2:
            ut1_b = ut1.unsqueeze(0)
        else:
            ut1_b = ut1
            current_batch_size = ut1_b.shape[0] # Ensure consistent batch size

        # grad1 expects (B, N, 1), outputs (B, N, D)
        u_grad = self.grad1(ut_b)
        # grad2 expects (B, N, D), outputs (B, N, D, D)
        u_hessian = self.grad2(u_grad)
        laplacian_u = torch.diagonal(u_hessian, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) # (B,N,1)

        u_grad1 = self.grad1(ut1_b)
        u_hessian1 = self.grad2(u_grad1)
        laplacian_u1 = torch.diagonal(u_hessian1, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) # (B,N,1)

        kappa = 0.01
        dt = 0.02

        term_ut = kappa * laplacian_u + ut_b - ut_b**3
        term_ut1 = kappa * laplacian_u1 + ut1_b - ut1_b**3

        f = ut1_b - ut_b - 0.5 * dt * (term_ut + term_ut1) # f is (B,N,1)

        num_points_from_input = ut_b.shape[1]
        f_hat =  torch.zeros(current_batch_size, num_points_from_input, 1, device=ut_b.device)
        loss_f = self.loss_function(f,f_hat) # MSELoss will average over all elements if B > 1
        return  loss_f

    def loss(self,up,usol,ut,x_to_train_f,ut1):
        # x_to_train_f is not directly used by new loss_PDE after batching handling
        # but might be needed if f_hat source changes or for other reasons.
        # For now, its primary role for shape in f_hat is handled by ut's shape.

        loss_u = self.loss_BC(up,usol) # Assumes up, usol are not batched, loss_u is scalar
        loss_f = self.loss_PDE(ut,x_to_train_f,ut1) # loss_f is scalar (MSE reduction='mean')
        
        loss_val = loss_u + 6 *loss_f
        return loss_val


def plot_neighbors(X_f_train_tensor, neighbor_indices_tensor, radius, num_neighbors_to_plot=12):
    X_f_train = X_f_train_tensor.cpu().numpy()
    neighbor_indices = neighbor_indices_tensor.cpu().numpy()

    fig, ax = plt.subplots(figsize=(8,8))
    D_plot = X_f_train.shape[1] # Use D_plot to avoid conflict with class self.D if used outside
    num_points = X_f_train.shape[0]
    actual_num_to_plot = min(num_neighbors_to_plot, num_points)

    if D_plot == 1:
        ax.scatter(X_f_train[:, 0], np.zeros_like(X_f_train[:, 0]), label='Training points', marker='o', s=50, color='blue', zorder=2)
        for i in range(actual_num_to_plot):
            x_i = X_f_train[i, 0]
            current_neighbor_indices = neighbor_indices[i, :]
            # Filter out invalid indices if any (e.g. if -1 was not replaced, though it should be)
            valid_indices_mask = current_neighbor_indices < num_points 
            actual_neighbors_for_plot = current_neighbor_indices[valid_indices_mask & (current_neighbor_indices >=0) ]

            if len(actual_neighbors_for_plot) > 0:
                 valid_neighbor_coords = X_f_train[actual_neighbors_for_plot, 0]
                 for neighbor_x in valid_neighbor_coords:
                    if not np.isclose(x_i, neighbor_x) or (len(valid_neighbor_coords) == 1 and actual_neighbors_for_plot[0] == i) :
                        ax.plot([x_i, neighbor_x], [0, 0], color='gray', alpha=0.4, linestyle='-', linewidth=1, zorder=1)
        ax.set_yticks([])
        ax.set_xlabel("x-coordinate")
        ax.set_title(f'Neighbors (1D) within radius {radius}')
    elif D_plot == 2:
        ax.scatter(X_f_train[:, 0], X_f_train[:, 1], label='Training points', s=50, color='blue', zorder=2)
        for i in range(actual_num_to_plot):
            point_i = X_f_train[i]
            current_neighbor_indices = neighbor_indices[i, :]
            valid_indices_mask = current_neighbor_indices < num_points
            actual_neighbors_for_plot = current_neighbor_indices[valid_indices_mask & (current_neighbor_indices >=0) ]
            
            if len(actual_neighbors_for_plot) > 0:
                valid_neighbor_coords = X_f_train[actual_neighbors_for_plot, :]
                for neighbor_pt in valid_neighbor_coords:
                    if not np.allclose(point_i, neighbor_pt) or (len(valid_neighbor_coords) == 1 and actual_neighbors_for_plot[0] == i):
                        ax.plot([point_i[0], neighbor_pt[0]], [point_i[1], neighbor_pt[1]],
                                color='gray', alpha=0.4, linestyle='-', linewidth=1, zorder=1)
        ax.set_xlabel("x-coordinate")
        ax.set_ylabel("y-coordinate")
        ax.set_title(f'Neighbors (2D) within radius {radius}')
        ax.axis('equal')
    else:
        print(f"Plotting not implemented for D={D_plot}")
        plt.close(fig)
        return

    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(f'neighbors_D{D_plot}_radius{radius}.png')
    plt.close(fig)