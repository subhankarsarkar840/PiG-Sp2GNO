"""
This code defines gradient functions for 3D Darcy flow with Dirichlet BC on ALL faces.
This follows the original 2D Poisson implementation where all boundaries have prescribed values.
"""

import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.

#from scipy.stats import qmc
import numpy as np

#Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')

class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree,self).__init__() #call __init__ from parent class 
        self.loss_function = nn.MSELoss(reduction ='mean') # THIS CAN BE lP_LOSS
        self.nr = 50 
        # Grid steps: dx = 100/49 ~ 2.04, dy = 100/49 ~ 2.04, dz = 20/4 = 5.0
        # Radius needs to cover enough points.
        # With 50 neighbors, we need a radius slightly larger than the local spacing.
        # Let's set it to capture the local cluster.
        # sqrt(2.04^2 + 2.04^2 + 5^2) approx 5.8. 
        # Let's try 8.0 to be safe and ensure connectivity.
        self.radius = 8.0
        self.x_f_train = x_f_train
        """
         x:  [0, 100]
         y:  [0, 100]
         z:  [0, 20]
         grid resolution is (50, 50, 5)
        """
        
    def neighbour_index(self,X_f_train):

        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            n = x.shape[1]
            # Use dim=1 for norm
            dists = torch.linalg.norm(X_f_train-x,dim=1)
            ngr1_d = torch.where(dists<radius)[0].tolist()
            
            # Sort by distance to get closest neighbors first
            local_dists = dists[ngr1_d]
            sorted_indices = torch.argsort(local_dists)
            ngr1_d = [ngr1_d[i] for i in sorted_indices]
            
            ngr1[0:min(len(ngr1_d), nr)] = ngr1_d[0:min(len(ngr1_d), nr)]
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 
    
    def inverse_index(self,X_f_train):

        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        for j in range(X_f_train.shape[0]): 
                ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
                x = X_f_train[j,:][None,:]
                n = x.shape[1]
                md = torch.zeros((n,n)).to(device)
                
                dists = torch.linalg.norm(X_f_train-x,dim=1)
                ngr1_d = torch.where(dists<radius)[0].tolist()
                
                local_dists = dists[ngr1_d]
                sorted_indices = torch.argsort(local_dists)
                ngr1_d = [ngr1_d[i] for i in sorted_indices]
                
                limit = min(len(ngr1_d), nr)
                ngr1[0:limit] = ngr1_d[0:limit]
                zn[j,:] = torch.tensor(ngr1)[0:nr]
                
                xd = X_f_train[ngr1[0:nr],:][None,:]-x
                md = torch.einsum('abi,abj->aij',xd,xd)
                # Regularization for inverse stability
                md = md + 1e-6 * torch.eye(n).to(device).unsqueeze(0)
                md_inv = torch.inverse(md)
                zmd[j,:,:] = md_inv
        return zmd

    def loss_BC(self, up, usol):
        """
        Dirichlet boundary condition on ALL faces.
        Simple MSE between predicted and target boundary values.
        This follows the original 2D Poisson implementation.
        """
        loss_u = self.loss_function(up, usol)
        return loss_u
    
    def grad1(self, xx, u_0, n_index, inv_mat):
        # xx: (N, 3) - Coordinates
        # u_0: (B, N, 1) - Scalar field (e.g., pressure or permeability)
        # n_index: (N, k) - Neighbor indices
        # inv_mat: (N, 3, 3) - Inverse moment matrix
        
        if u_0.dim() == 2:
             u_0 = u_0.unsqueeze(0) # Handle (N, 1) case -> (1, N, 1)
        
        B, N, _ = u_0.shape
        k = n_index.shape[1]
        D = xx.shape[1] # Dimension (3 for 3D)

        # Ensure n_index is long
        n_index = n_index.long()
             
        # Get coordinates of neighbors
        # x_ngr: (N, k, 3)
        x_ngr = xx[n_index] 
        
        # Get values of u at neighbors
        # u_0 is (B, N, 1).
        # u_ngr should be (B, N, k, 1)
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, k)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, k)
        
        # Gather u values
        u_ngr = u_0[batch_indices, expanded_n_index, :] # (B, N, k, 1)
        
        # Differences
        x_d = x_ngr - xx.unsqueeze(1) # (N, k, 3)
        u_d = u_ngr - u_0.unsqueeze(2) # (B, N, k, 1)
        
        # Result (B, N, 3)
        # sum over k (dim 2)
        u_ds = torch.sum(u_d * x_d.unsqueeze(0), dim=2) 
        
        # zd = inv_mat * u_ds
        # inv_mat (N, 3, 3). u_ds (B, N, 3).
        # einsum 'nij, bnj -> bni'
        zd = torch.einsum('nij, bnj -> bni', inv_mat, u_ds)
        return zd
    
    def grad2(self, xx, u_x_t, n_index, inv_mat):
        # u_x_t: (B, N, 3) - Gradient field
        
        if u_x_t.dim() == 2:
            u_x_t = u_x_t.unsqueeze(0)

        B, N, D = u_x_t.shape
        k = n_index.shape[1]
        n_index = n_index.long()
        
        # Gather neighbor gradients
        # u_xngr: (B, N, k, 3)
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, k)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, k)
        u_xngr = u_x_t[batch_indices, expanded_n_index, :]
        
        # Gradient difference
        u_xd = u_xngr - u_x_t.unsqueeze(2) # (B, N, k, 3)
        
        # Coordinate difference
        x_ngr = xx[n_index] # (N, k, 3)
        x_d = x_ngr - xx.unsqueeze(1) # (N, k, 3)
        
        # Outer product and sum
        prod = u_xd.unsqueeze(-1) * x_d.unsqueeze(0).unsqueeze(-2) 
        
        # Sum over neighbors k
        u_xds = torch.sum(prod, dim=2) # (B, N, 3, 3)
        
        # Multiply by inv_mat to get derivatives of gradients
        zdd = torch.einsum('bnij, njl -> bnil', u_xds, inv_mat)
        
        return zdd
    
    def loss_PDE(self,s_xy,x_to_train_f,u,n_index,inv_mat):

        # s_xy is the permeability field 'a' (B, N, 1)
        # u is the pressure field 'p' (B, N, 1)
        
        # Compute gradients of u
        u_grad = self.grad1(x_to_train_f,u,n_index,inv_mat) # (B, N, 3) -> u_x, u_y, u_z
        
        # Compute gradients of a (permeability)
        a_grad = self.grad1(x_to_train_f,s_xy,n_index,inv_mat) # (B, N, 3) -> a_x, a_y, a_z
        
        # Compute second derivatives of u (Hessian)
        u_hess = self.grad2(x_to_train_f,u_grad,n_index,inv_mat) # (B, N, 3, 3)
        
        # Extract components
        # u_grad is (B, N, 3)
        u_x, u_y, u_z = u_grad[:,:,0:1], u_grad[:,:,1:2], u_grad[:,:,2:3]
        a_x, a_y, a_z = a_grad[:,:,0:1], a_grad[:,:,1:2], a_grad[:,:,2:3]
        
        # u_hess is (B, N, 3, 3). indices are [u_component, derivative_direction]
        # We want divergence of gradient, i.e., u_xx + u_yy + u_zz
        u_xx = u_hess[:,:,0,0].unsqueeze(2)
        u_yy = u_hess[:,:,1,1].unsqueeze(2)
        u_zz = u_hess[:,:,2,2].unsqueeze(2)
        
        # Darcy equation: div(a * grad(u)) = 0
        # expanded: a * laplacian(u) + grad(a) . grad(u) = 0
        
        term1 = s_xy * (u_xx + u_yy + u_zz)
        term2 = a_x * u_x + a_y * u_y + a_z * u_z
        
        res = term1 + term2
        
        target = torch.zeros_like(res)
        loss_f = self.loss_function(res, target)
        return  loss_f     

    def loss(self, s_xy, u, u_target, x_to_train_f, n_index, inv_mat, sx=50, sy=50, sz=5):
        """
        Complete physics-informed loss for 3D Darcy flow with Dirichlet BC on ALL faces.
        This follows the original 2D Poisson implementation pattern.
        
        Args:
            s_xy: Permeability field (B, N, 1)
            u: Pressure field prediction (B, N, 1)
            u_target: Target pressure field (B, N, 1) - for Dirichlet BC
            x_to_train_f: Spatial coordinates (N, 3)
            n_index: Neighbor indices (N, nr)
            inv_mat: Inverse moment matrices (N, 3, 3)
            sx, sy, sz: Grid dimensions
            
        Returns:
            Total physics loss combining PDE and Dirichlet BC on all boundaries
        """
        B = u.shape[0]
        N = u.shape[1]
        
        # ============ PDE Loss (Interior) ============
        pde_loss = self.loss_PDE(s_xy, x_to_train_f, u, n_index, inv_mat)
        
        # ============ Dirichlet BC Loss (ALL 6 faces) ============
        # Reshape to 3D grid for boundary extraction
        u_grid = u.view(B, sx, sy, sz)
        u_target_grid = u_target.view(B, sx, sy, sz)
        
        # Extract all 6 boundary faces
        # X-faces
        bc_x0 = u_grid[:, 0, :, :]   # (B, sy, sz)
        bc_x1 = u_grid[:, -1, :, :]  # (B, sy, sz)
        sol_x0 = u_target_grid[:, 0, :, :]
        sol_x1 = u_target_grid[:, -1, :, :]
        
        # Y-faces
        bc_y0 = u_grid[:, :, 0, :]   # (B, sx, sz)
        bc_y1 = u_grid[:, :, -1, :]  # (B, sx, sz)
        sol_y0 = u_target_grid[:, :, 0, :]
        sol_y1 = u_target_grid[:, :, -1, :]
        
        # Z-faces
        bc_z0 = u_grid[:, :, :, 0]   # (B, sx, sy)
        bc_z1 = u_grid[:, :, :, -1]  # (B, sx, sy)
        sol_z0 = u_target_grid[:, :, :, 0]
        sol_z1 = u_target_grid[:, :, :, -1]
        
        # Flatten and concatenate ALL boundaries
        all_u_pred = torch.cat([
            bc_x0.reshape(B, -1),
            bc_x1.reshape(B, -1),
            bc_y0.reshape(B, -1),
            bc_y1.reshape(B, -1),
            bc_z0.reshape(B, -1),
            bc_z1.reshape(B, -1)
        ], dim=1).unsqueeze(-1)  # (B, Total_BC_points, 1)
        
        all_u_target = torch.cat([
            sol_x0.reshape(B, -1),
            sol_x1.reshape(B, -1),
            sol_y0.reshape(B, -1),
            sol_y1.reshape(B, -1),
            sol_z0.reshape(B, -1),
            sol_z1.reshape(B, -1)
        ], dim=1).unsqueeze(-1)  # (B, Total_BC_points, 1)
        
        # Compute Dirichlet BC loss on all boundaries
        bc_loss = self.loss_BC(all_u_pred, all_u_target)
        
        # ============ Combined Loss (Original Pattern) ============
        # Weight: 1000 for BC (as in original), 1 for PDE
        total_loss = 1000.0 * bc_loss + pde_loss
        
        return total_loss, {
            'pde_loss': pde_loss.item(),
            'bc_loss': bc_loss.item()
        }
   

