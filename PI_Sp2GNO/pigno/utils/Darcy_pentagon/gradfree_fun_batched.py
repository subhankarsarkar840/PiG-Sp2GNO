"""
Batched gradient free functions
"""

import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.
import torch.nn.functional as F           # functions e.g. ReLU, Sigmoid, etc.
import numpy as np
import time

torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class gradientfree(nn.Module):
    def __init__(self):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 12
        self.radius =  0.07

    def _compute_neighbour_index(self, coor, valid_mask):
        B, N, D = coor.shape
        dist = torch.cdist(coor, coor)  # (B, N, N)
        
        # Mask out invalid nodes to prevent them being chosen as neighbors
        dist = dist.masked_fill(valid_mask.unsqueeze(1) == 0, 1e10)
        
        # Get top-k nearest neighbors
        _, neighbor_indices = torch.topk(dist, k=self.nr, largest=False)  # (B, N, nr)
        return neighbor_indices

    def _compute_inverse_index(self, coor, neighbor_indices):
        B, N, D = coor.shape
        nr = neighbor_indices.shape[2]
        
        batch_idx = torch.arange(B, device=coor.device).view(B, 1, 1).expand(-1, N, nr)
        x_ngr = coor[batch_idx, neighbor_indices]  # (B, N, nr, D)
        
        dx = x_ngr - coor.unsqueeze(2)  # (B, N, nr, D)
        
        md = torch.einsum('bnjp,bnjq->bnpq', dx, dx)  # (B, N, D, D)
        
        eye = torch.eye(D, dtype=torch.float32, device=coor.device).view(1, 1, D, D)
        md_inv = torch.linalg.inv(md + 1e-6 * eye)  # (B, N, D, D)
        
        return md_inv, dx

    def _compute_del_x_Sigma_inv(self, dx, md_inv):
        return torch.einsum('bnjp,bnpk->bnjk', dx, md_inv)

    def grad1_batched(self, u, neighbor_indices, del_x_Sigma_inv):
        # u: (B, N, C)
        B, N, C = u.shape
        nr = neighbor_indices.shape[2]
        
        batch_idx = torch.arange(B, device=u.device).view(B, 1, 1).expand(-1, N, nr)
        u_ngr = u[batch_idx, neighbor_indices]  # (B, N, nr, C)
        u_d = u_ngr - u.unsqueeze(2)  # (B, N, nr, C)
        
        # grad: (B, N, D, C)
        return torch.einsum('bnjc,bnjk->bnkc', u_d, del_x_Sigma_inv)

    def grad2_batched(self, u_grad, neighbor_indices, del_x_Sigma_inv):
        # u_grad: (B, N, D, C)
        B, N, D, C = u_grad.shape
        nr = neighbor_indices.shape[2]
        
        # Flatten D and C to process all components at once
        u_grad_flat = u_grad.view(B, N, D*C)
        
        batch_idx = torch.arange(B, device=u_grad.device).view(B, 1, 1).expand(-1, N, nr)
        u_ngr = u_grad_flat[batch_idx, neighbor_indices]  # (B, N, nr, D*C)
        u_d = u_ngr - u_grad_flat.unsqueeze(2)  # (B, N, nr, D*C)
        
        # grad2: (B, N, D, D*C) -> reshape to (B, N, D, D, C)
        grad2_flat = torch.einsum('bnjc,bnjk->bnkc', u_d, del_x_Sigma_inv)
        return grad2_flat.view(B, N, D, D, C)

    def loss(self, up_batch, usol_batch, x_f_train_batch, BC_flags_batch, par_flags_batch=None):
        """
        Fully vectorized batched loss calculation.
        """
        B, N, _ = up_batch.shape
        BC_flags = BC_flags_batch.squeeze()
        
        valid_mask = (BC_flags != -1)
        pde_mask = (BC_flags == 0) & valid_mask
        bc_mask = (BC_flags == 1) & valid_mask
        
        # Compute neighbors and moment matrix inverse
        neighbor_indices = self._compute_neighbour_index(x_f_train_batch, valid_mask)
        md_inv, dx = self._compute_inverse_index(x_f_train_batch, neighbor_indices)
        del_x_Sigma_inv = self._compute_del_x_Sigma_inv(dx, md_inv)
        
        # PDE Loss
        u_grad = self.grad1_batched(up_batch, neighbor_indices, del_x_Sigma_inv)  # (B, N, 2, 1)
        u_grad2 = self.grad2_batched(u_grad, neighbor_indices, del_x_Sigma_inv)  # (B, N, 2, 2, 1)
        
        u_xx = u_grad2[:, :, 0, 0, 0]
        u_yy = u_grad2[:, :, 1, 1, 0]
        
        f_res = u_xx + u_yy + 10
        
        # Average PDE loss per sample
        num_pde = pde_mask.sum(dim=1)
        loss_f_per_sample = (f_res**2 * pde_mask).sum(dim=1) / (num_pde + 1e-8)
        
        # BC Loss
        # Handle both (B, N, 1) and (B, N) for usol_batch
        if len(usol_batch.shape) == 3:
            usol_flat = usol_batch.squeeze(-1)
        else:
            usol_flat = usol_batch
            
        err_u = (up_batch.squeeze(-1) - usol_flat)**2
        num_bc = bc_mask.sum(dim=1)
        loss_u_per_sample = (err_u * bc_mask).sum(dim=1) / (num_bc + 1e-8)
        
        # Combined loss
        loss_total = 200 * loss_u_per_sample + loss_f_per_sample
        
        return loss_total.mean().float()
