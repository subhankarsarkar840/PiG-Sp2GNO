"""
Batched gradient-free physics loss for plate stress problem with variable geometry.
Supports batch processing with padding masks.
"""

import torch
from torch import Tensor
import torch.nn as nn
import torch.optim as optim
import numpy as np

torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class gradientfree_batched(nn.Module):
    def __init__(self, radius=0.5):
        super(gradientfree_batched, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 20 # nr =12 and radius=1.0 works well
        self.radius = radius
        self.dtype = torch.float32

    def _compute_neighbour_index_(self, coor, valid_mask):
        """
        Original top-k based neighbor calculation without radius constraint.
        """
        B, N, D = coor.shape
        # Pairwise distance calculation (B, N, N)
        dist = torch.cdist(coor, coor)
        
        # Mask out invalid nodes by setting their distance to a very large value
        # This ensures they are not selected as neighbors
        dist = dist.masked_fill(valid_mask.unsqueeze(1) == 0, 1e10)
        
        # Select top-k nearest neighbors
        _, neighbor_indices = torch.topk(dist, k=self.nr, largest=False)  # (B, N, nr)
        return neighbor_indices

    def _compute_neighbour_index(self, coor, valid_mask):
        """
        Batched computation of neighbor indices with radius constraint and padding support.
        
        Args:
            coor: (B, N, D)
            valid_mask: (B, N) - 1 for real nodes, 0 for padded nodes
            
        Returns:
            neighbor_indices: (B, N, nr)
        """
        B, N, D = coor.shape
        radius_squared = self.radius ** 2
        
        # 1. Compute pairwise distances (B, N, N)
        dist_squared = torch.cdist(coor, coor, p=2).pow(2)
        
        # 2. Mask out neighbors outside radius
        dist_squared[dist_squared > radius_squared] = float('inf')
        
        # 3. Mask out invalid (padded) neighbors so they aren't selected
        # valid_mask is (B, N), unsqueeze to (B, 1, N) for column masking
        dist_squared = dist_squared.masked_fill(valid_mask.unsqueeze(1) == 0, float('inf'))
        
        # 4. Sort distances to find top-k valid neighbors
        sorted_distances, sorted_indices = dist_squared.sort(dim=2)
        
        # 5. Extract top-nr indices and distances
        topk_indices = sorted_indices[:, :, :self.nr]
        topk_distances = sorted_distances[:, :, :self.nr]
        
        # 6. Identify which neighbor slots are actually valid
        valid_neighbor_mask = topk_distances < float('inf')
        
        # 7. Initialize result with -1
        neighbor_indices = torch.full((B, N, self.nr), -1, dtype=torch.long, device=coor.device)
        
        # 8. Fill in valid indices
        neighbor_indices[valid_neighbor_mask] = topk_indices[valid_neighbor_mask]
        
        # 9. Fallback: replace -1 with self-index (current node index)
        # row_indices: (B, N, 1) -> (B, N, nr)
        row_indices = torch.arange(N, device=coor.device).view(1, N, 1).expand(B, N, self.nr)
        neighbor_indices[neighbor_indices == -1] = row_indices[neighbor_indices == -1]
        
        return neighbor_indices

    def _compute_inverse_index(self, coor, neighbor_indices):
        B, N, D = coor.shape
        nr = neighbor_indices.shape[2]
        
        # Gather neighbors' coordinates
        batch_idx = torch.arange(B, device=coor.device).view(B, 1, 1).expand(-1, N, nr)
        x_ngr = coor[batch_idx, neighbor_indices]  # (B, N, nr, D)
        
        # Compute relative positions
        dx = x_ngr - coor.unsqueeze(2)  # (B, N, nr, D)
        
        # Moment matrix: md = sum_j (dx_j * dx_j^T)
        md = torch.einsum('bnjp,bnjq->bnpq', dx, dx)  # (B, N, D, D)
        
        # Add regularization for stability and invert
        eye = torch.eye(D, dtype=self.dtype, device=coor.device).view(1, 1, D, D)
        md_inv = torch.linalg.inv(md + 1e-6 * eye)  # (B, N, D, D)
        
        return md_inv, dx

    def _compute_del_x_Sigma_inv(self, dx, md_inv):
        # x_contracted = dx @ md_inv
        # (B, N, nr, D) x (B, N, D, D) -> (B, N, nr, D)
        return torch.einsum('bnjp,bnpk->bnjk', dx, md_inv)

    def _compute_gradient_stochastic_projection_scalar(self, field, neighbor_indices, del_x_Sigma_inv):
        # field: (B, N, C)
        B, N, C = field.shape
        nr = neighbor_indices.shape[2]
        
        # Gather neighbors' field values
        batch_idx = torch.arange(B, device=field.device).view(B, 1, 1).expand(-1, N, nr)
        U_ngr = field[batch_idx, neighbor_indices]  # (B, N, nr, C)
        
        # Compute relative values
        U_d = U_ngr - field.unsqueeze(2)  # (B, N, nr, C)
        
        # Compute gradient via weighted sum of differences
        # (B, N, nr, C) x (B, N, nr, D) -> (B, N, D, C)
        return torch.einsum('bnjc,bnjk->bnkc', U_d, del_x_Sigma_inv)

    def struct_loss_batched(self, u, v, params, pde_mask, neighbor_indices, del_x_Sigma_inv, valid_mask):
        E, mu = params
        G = E / 2 / (1 + mu)
        
        # Displacement gradients
        u_grad = self._compute_gradient_stochastic_projection_scalar(u, neighbor_indices, del_x_Sigma_inv)
        v_grad = self._compute_gradient_stochastic_projection_scalar(v, neighbor_indices, del_x_Sigma_inv)
        
        eps_xx = u_grad[:, :, 0, :]
        u_y = u_grad[:, :, 1, :]
        v_x = v_grad[:, :, 0, :]
        eps_yy = v_grad[:, :, 1, :]
        
        eps_xy = u_y + v_x
        
        # Constitutive equations (Elastic stress)
        sigma_xx = (E / (1 - mu ** 2)) * (eps_xx + mu * eps_yy)
        sigma_yy = (E / (1 - mu ** 2)) * (eps_yy + mu * eps_xx)
        sigma_xy = G * eps_xy
        
        # Stress gradients
        grads_sigma_xx = self._compute_gradient_stochastic_projection_scalar(sigma_xx, neighbor_indices, del_x_Sigma_inv)
        grads_sigma_yy = self._compute_gradient_stochastic_projection_scalar(sigma_yy, neighbor_indices, del_x_Sigma_inv)
        grads_sigma_xy = self._compute_gradient_stochastic_projection_scalar(sigma_xy, neighbor_indices, del_x_Sigma_inv)
        
        # Equilibrium equations: sigma_ij,j = 0
        rx = grads_sigma_xx[:, :, 0, :] + grads_sigma_xy[:, :, 1, :]
        ry = grads_sigma_xy[:, :, 0, :] + grads_sigma_yy[:, :, 1, :]
        
        # Apply masks
        pde_valid_mask = (pde_mask == 1) & (valid_mask == 1)
        pde_errors = (rx ** 2 + ry ** 2).squeeze(-1)
        num_pde_valid = pde_valid_mask.sum(dim=1)
        
        # Per-sample loss (average over PDE nodes)
        loss_pde_per_sample = (pde_errors * pde_valid_mask).sum(dim=1) / (num_pde_valid + 1e-8)
        
        return loss_pde_per_sample.mean(), sigma_yy, sigma_xy

    def loss_BC_batched(self, pred, gt, flag_BCxy, flag_BC_load, flag_BCy, valid_mask, sigma_yy, sigma_xy):
        u_pred, v_pred = pred[..., 0:1], pred[..., 1:2]
        u_gt, v_gt = gt[..., 0:1], gt[..., 1:2]
        
        # 1. Load Boundary Conditions
        load_mask = (flag_BC_load == 1) & (valid_mask == 1)
        err_load = (u_pred - u_gt)**2 + (v_pred - v_gt)**2
        num_load = load_mask.sum(dim=1)
        loss_load_per_sample = (err_load.squeeze(-1) * load_mask).sum(dim=1) / (num_load + 1e-8)
        
        # 2. Dirichlet Boundary Conditions (u=0, v=0)
        bcxy_mask = (flag_BCxy == 1) & (valid_mask == 1)
        err_bcxy = u_pred**2 + v_pred**2
        num_bcxy = bcxy_mask.sum(dim=1)
        loss_bcxy_per_sample = (err_bcxy.squeeze(-1) * bcxy_mask).sum(dim=1) / (num_bcxy + 1e-8)
        
        # 3. Neumann/Stress Boundary Conditions (sigma_yy=0, sigma_xy=0)
        bcy_mask = (flag_BCy == 1) & (valid_mask == 1)
        err_bcy = sigma_yy**2 + sigma_xy**2
        num_bcy = bcy_mask.sum(dim=1)
        loss_bcy_per_sample = (err_bcy.squeeze(-1) * bcy_mask).sum(dim=1) / (num_bcy + 1e-8)
        
        return (loss_load_per_sample + loss_bcxy_per_sample + loss_bcy_per_sample).mean()

    def loss(self, pred, gt, params, coor, flag_BCxy, flag_BC_load, flag_BCy, valid_mask, pde_mask):
        # Full vectorized batch computation
        neighbor_indices = self._compute_neighbour_index(coor, valid_mask)
        md_inv, dx = self._compute_inverse_index(coor, neighbor_indices)
        del_x_Sigma_inv = self._compute_del_x_Sigma_inv(dx, md_inv)
        
        u, v = pred[..., 0:1], pred[..., 1:2]
        
        loss_pde, sigma_yy, sigma_xy = self.struct_loss_batched(u, v, params, pde_mask, neighbor_indices, del_x_Sigma_inv, valid_mask)
        loss_bc = self.loss_BC_batched(pred, gt, flag_BCxy, flag_BC_load, flag_BCy, valid_mask, sigma_yy, sigma_xy)
        
        # Final combined loss (weight 10 for BC as per original implementation)
        return (10 * loss_bc + loss_pde).float()
