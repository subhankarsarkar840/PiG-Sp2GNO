"""
Batched gradient-free class for Darcy star problem.
This version supports batch_size > 1 for faster training.
"""

import torch
from torch import Tensor
import torch.nn as nn
import numpy as np

# Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class gradientfree(nn.Module):
    """
    Batched gradient-free class for computing physics loss in Darcy star problem.
    
    The Darcy equation is: ∇²u + f = 0, where f = 10 (source term)
    
    This class precomputes neighbor indices and inverse matrices once during initialization,
    then uses them efficiently for batched gradient computation.
    """
    
    def __init__(self, coor, BC_flags, nr=16, radius=0.0625):
        """
        Initialize the gradient-free class.
        
        Args:
            coor: (N, 2) tensor of node coordinates
            BC_flags: (N,) or (N, 1) array of boundary flags (1 = boundary, 0 = interior)
            nr: number of neighbors to use
            radius: search radius for neighbors
        """
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = nr
        self.radius = radius
        self.dtype = torch.float32
        
        # Store coordinates and BC flags
        self.coor = coor.to(device)
        self.BC_flags = BC_flags.flatten() if hasattr(BC_flags, 'flatten') else BC_flags
        
        # Compute interior and boundary indices
        if isinstance(self.BC_flags, np.ndarray):
            self.interior_indices = torch.from_numpy(np.where(self.BC_flags == 0)[0]).to(device)
            self.boundary_indices = torch.from_numpy(np.where(self.BC_flags == 1)[0]).to(device)
        else:
            bc_flags_tensor = self.BC_flags if torch.is_tensor(self.BC_flags) else torch.tensor(self.BC_flags)
            self.interior_indices = torch.where(bc_flags_tensor.flatten() == 0)[0].to(device)
            self.boundary_indices = torch.where(bc_flags_tensor.flatten() == 1)[0].to(device)
        
        self.num_interior = len(self.interior_indices)
        self.num_boundary = len(self.boundary_indices)
        
        # Precompute neighbor indices and inverse matrices for ALL nodes
        self.n_index = self._compute_neighbour_index(coor).to(device)
        self.inv_mat = self._compute_inverse_index(coor, self.n_index).to(device)
        self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(coor).to(device)
        
    def _compute_neighbour_index(self, X_f_train):
        """
        Compute neighbor indices for all nodes using vectorized operations.
        
        Args:
            X_f_train: (N, 2) tensor of node coordinates
            
        Returns:
            neighbor_indices: (N, nr) tensor of neighbor indices
        """
        X_f_train = X_f_train.to(device)
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf')
        
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # Replace -1 with self-index
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices

    def _compute_inverse_index(self, X_f_train, neighbor_indices):
        """
        Compute inverse matrices for gradient computation.
        
        Args:
            X_f_train: (N, 2) tensor of node coordinates
            neighbor_indices: (N, nr) tensor of neighbor indices
            
        Returns:
            md_inv_repeated: (N, nr, 2, 2) tensor of inverse matrices
        """
        X_f_train = X_f_train.to(device)
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]

        # Gather neighbor coordinates
        x_ngr = X_f_train[neighbor_indices]  # (N, nr, 2)
        
        dx = x_ngr - X_f_train.unsqueeze(1)  # (N, nr, 2)
        
        # Compute md = dx.T @ dx for each point
        md = torch.matmul(dx.transpose(-1, -2), dx)  # (N, 2, 2)

        # Add small identity for numerical stability
        eye = torch.eye(2, dtype=self.dtype, device=X_f_train.device).unsqueeze(0)
        md_inv = torch.linalg.inv(md + 1e-6 * eye)  # (N, 2, 2)
        
        # Repeat for each neighbor
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1)  # (N, nr, 2, 2)

        return md_inv_repeated

    def _compute_del_x_Sigma_inv(self, xx):
        """
        Compute the contraction of displacement vectors with inverse matrices.
        
        Args:
            xx: (N, 2) tensor of node coordinates
            
        Returns:
            x_contracted: (N, nr, 2) tensor
        """
        xx = xx.to(device)
        n_index = self.n_index
        nr = n_index.shape[1]
        
        # Gather neighbor coordinates
        x_ngr = xx[n_index]  # (N, nr, 2)
        
        x_d = x_ngr - xx.unsqueeze(1)  # (N, nr, 2)

        # Contract with inverse matrix
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # (N, nr, 2)
        
        return x_contracted

    def _compute_gradient_batched(self, u, n_index, del_x_Sigma_inv):
        """
        Compute gradient of a scalar field using stochastic projection method.
        Supports batched input with proper indexing.
        
        Args:
            u: (B, N, 1) tensor of scalar field values
            n_index: (N, nr) tensor of neighbor indices
            del_x_Sigma_inv: (N, nr, 2) tensor
            
        Returns:
            grad: (B, N, 2) tensor of gradients
        """
        B, N, _ = u.shape
        nr = n_index.shape[1]
        
        # Get neighbor values for each sample in batch
        # u shape: (B, N, 1)
        # n_index shape: (N, nr) - same for all samples since same mesh
        
        # Expand n_index for batch dimension
        # We need to gather along dimension 1 (the N dimension)
        n_index_expanded = n_index.unsqueeze(0).expand(B, -1, -1)  # (B, N, nr)
        
        # Gather neighbor values
        # u_ngr[b, i, j, :] = u[b, n_index[i, j], :]
        u_ngr = torch.gather(
            u.expand(-1, -1, nr).reshape(B, N, nr, 1).transpose(2, 3).squeeze(-1),  # (B, N, 1) -> expand to gather
            dim=1,
            index=n_index_expanded  # (B, N, nr)
        )  # This doesn't work directly
        
        # Better approach: index directly
        # u has shape (B, N, 1), we want u[b, n_index[i,j], :] for all b,i,j
        u_ngr = u[:, n_index, :]  # (B, N, nr, 1)
        
        # Compute differences
        u_d = u_ngr - u.unsqueeze(2)  # (B, N, nr, 1)
        
        # Contract with del_x_Sigma_inv: (N, nr, 2) expanded to (B, N, nr, 2)
        del_x_exp = del_x_Sigma_inv.unsqueeze(0).expand(B, -1, -1, -1)  # (B, N, nr, 2)
        
        # grad[b, i, k] = sum_j u_d[b, i, j, 0] * del_x_exp[b, i, j, k]
        grad = torch.einsum('bijn,bijk->bik', u_d, del_x_exp)  # (B, N, 2)
        
        return grad
    
    def _compute_second_derivative_batched(self, grad_field, n_index, del_x_Sigma_inv):
        """
        Compute second derivatives from first derivatives.
        
        Args:
            grad_field: (B, N, 2) tensor of first derivatives [u_x, u_y]
            n_index: (N, nr) tensor of neighbor indices
            del_x_Sigma_inv: (N, nr, 2) tensor
            
        Returns:
            second_deriv: (B, N, 4) tensor of second derivatives [u_xx, u_xy, u_yx, u_yy]
        """
        B, N, _ = grad_field.shape
        nr = n_index.shape[1]
        
        # Get neighbor gradient values
        grad_ngr = grad_field[:, n_index, :]  # (B, N, nr, 2)
        
        # Compute differences
        grad_d = grad_ngr - grad_field.unsqueeze(2)  # (B, N, nr, 2)
        
        # Expand del_x_Sigma_inv
        del_x_exp = del_x_Sigma_inv.unsqueeze(0).expand(B, -1, -1, -1)  # (B, N, nr, 2)
        
        # Compute second derivatives for each component
        # For u_x: d(u_x)/dx, d(u_x)/dy -> grad_d[..., 0]
        grad_ux = torch.einsum('bijn,bijk->bik', grad_d[..., [0]], del_x_exp)  # (B, N, 2)
        # For u_y: d(u_y)/dx, d(u_y)/dy -> grad_d[..., 1]
        grad_uy = torch.einsum('bijn,bijk->bik', grad_d[..., [1]], del_x_exp)  # (B, N, 2)
        
        # Stack: [u_xx, u_xy, u_yx, u_yy]
        second_deriv = torch.cat([grad_ux, grad_uy], dim=-1)  # (B, N, 4)
        
        return second_deriv

    def loss_BC(self, pred_bc, gt_bc):
        """
        Compute boundary condition loss.
        
        Args:
            pred_bc: (B, N_bc, 1) predicted values at boundary nodes
            gt_bc: (B, N_bc, 1) ground truth values at boundary nodes
            
        Returns:
            loss: scalar boundary condition loss
        """
        return self.loss_function(pred_bc, gt_bc)
    
    def loss_PDE(self, u):
        """
        Compute PDE loss for Darcy equation: ∇²u + f = 0, where f = 10.
        
        Args:
            u: (B, N, 1) predicted values at all nodes (we use interior for PDE)
            
        Returns:
            loss: scalar PDE loss
        """
        B = u.shape[0]
        
        # Get interior values only
        u_int = u[:, self.interior_indices, :]  # (B, N_int, 1)
        
        # Get neighbor indices and del_x_Sigma_inv for interior nodes
        n_index_int = self.n_index[self.interior_indices, :]  # (N_int, nr)
        del_x_Sigma_inv_int = self.del_x_Sigma_inv[self.interior_indices, :, :]  # (N_int, nr, 2)
        
        # First derivatives on interior nodes
        # We need to compute gradients at interior nodes using ALL nodes (neighbors might be boundary)
        # So we pass the full u and use interior-specific n_index
        
        # Get neighbor values for interior nodes (neighbors can be any node)
        nr = n_index_int.shape[1]
        u_ngr = u[:, n_index_int, :]  # (B, N_int, nr, 1)
        u_int_expanded = u_int.unsqueeze(2)  # (B, N_int, 1, 1)
        u_d = u_ngr - u_int_expanded  # (B, N_int, nr, 1)
        
        del_x_exp = del_x_Sigma_inv_int.unsqueeze(0).expand(B, -1, -1, -1)  # (B, N_int, nr, 2)
        u_grad = torch.einsum('bijn,bijk->bik', u_d, del_x_exp)  # (B, N_int, 2)
        
        # Second derivatives
        # For second derivatives, we need gradient values at neighbors of interior nodes
        # But this is more complex - neighbors might not be interior nodes
        # Simpler approach: compute gradient on ALL nodes first, then use for second derivative
        
        # Compute gradient on ALL nodes
        u_ngr_all = u[:, self.n_index, :]  # (B, N, nr, 1)
        u_all_expanded = u.unsqueeze(2)  # (B, N, 1, 1)
        u_d_all = u_ngr_all - u_all_expanded  # (B, N, nr, 1)
        del_x_exp_all = self.del_x_Sigma_inv.unsqueeze(0).expand(B, -1, -1, -1)  # (B, N, nr, 2)
        u_grad_all = torch.einsum('bijn,bijk->bik', u_d_all, del_x_exp_all)  # (B, N, 2)
        
        # Now compute second derivatives at interior nodes
        grad_ngr = u_grad_all[:, n_index_int, :]  # (B, N_int, nr, 2)
        grad_int = u_grad_all[:, self.interior_indices, :]  # (B, N_int, 2)
        grad_d = grad_ngr - grad_int.unsqueeze(2)  # (B, N_int, nr, 2)
        
        # Compute u_xx and u_yy
        grad_ux = torch.einsum('bijn,bijk->bik', grad_d[..., [0]], del_x_exp)  # (B, N_int, 2) - derivatives of u_x
        grad_uy = torch.einsum('bijn,bijk->bik', grad_d[..., [1]], del_x_exp)  # (B, N_int, 2) - derivatives of u_y
        
        u_xx = grad_ux[..., [0]]  # (B, N_int, 1)
        u_yy = grad_uy[..., [1]]  # (B, N_int, 1)
        
        # Laplacian + source term
        laplacian = u_xx + u_yy  # (B, N_int, 1)
        f = laplacian + 10.0  # Source term is 10
        
        # Target is zero
        f_target = torch.zeros_like(f)
        loss = self.loss_function(f, f_target)
        
        return loss

    def loss(self, pred, gt, coor, BC_flags):
        """
        Compute total physics loss (BC + PDE).
        
        Args:
            pred: (B, N, 1) predicted solution
            gt: (B, N, 1) ground truth solution (only used for BC loss)
            coor: (N, 2) node coordinates (unused here, for compatibility)
            BC_flags: boundary flags (unused here, pre-computed)
            
        Returns:
            loss: scalar total physics loss
        """
        # Extract boundary predictions and ground truth
        pred_bc = pred[:, self.boundary_indices, :]  # (B, N_bc, 1)
        gt_bc = gt[:, self.boundary_indices, :]  # (B, N_bc, 1)
        
        # Compute losses
        loss_bc = self.loss_BC(pred_bc, gt_bc)
        loss_pde = self.loss_PDE(pred)  # Pass full pred, PDE loss extracts interior internally
        
        # Combine losses (coefficient 300 for BC loss as in original)
        loss_val = 300 * loss_bc + loss_pde
        
        return loss_val


if __name__ == '__main__':
    # Test the batched gradient-free class
    N = 100
    B = 4
    nr = 12
    radius = 0.2  # Larger radius for test
    
    # Create dummy data
    coor = torch.rand(N, 2)
    BC_flags = torch.zeros(N)
    BC_flags[:20] = 1  # First 20 nodes are boundary
    
    pred = torch.rand(B, N, 1).to(device)
    gt = torch.rand(B, N, 1).to(device)
    
    # Initialize gradient-free class
    gf = gradientfree(coor, BC_flags, nr=nr, radius=radius)
    print(f"Interior nodes: {gf.num_interior}, Boundary nodes: {gf.num_boundary}")
    
    # Compute loss
    loss = gf.loss(pred, gt, coor.to(device), BC_flags)
    print(f"Loss: {loss.item()}")
    
    # Test backward
    loss.backward()
    print("Backward pass successful!")
    print("Batched gradient-free class test passed!")
