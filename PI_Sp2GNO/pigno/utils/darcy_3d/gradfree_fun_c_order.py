"""
This code defines gradient-free physics loss functions for 3D Darcy Flow.
Corrected for X-Direction Flow (Inlet at X=0, Outlet at X=100).
"""

import torch
import torch.nn as nn
import numpy as np

#Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree,self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 30  
        self.radius = 0.15 # Adjusted based on domain scaling (usually 0-1 or 0-100)
        self.x_f_train = x_f_train
        
    def neighbour_index(self, X_f_train):
        # [Same as your original code]
        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            dists = torch.linalg.norm(X_f_train-x,dim=1)
            ngr1_d = torch.where(dists<radius)[0].tolist()
            local_dists = dists[ngr1_d]
            sorted_indices = torch.argsort(local_dists)
            ngr1_d = [ngr1_d[i] for i in sorted_indices]
            ngr1[0:min(len(ngr1_d), nr)] = ngr1_d[0:min(len(ngr1_d), nr)]
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 
    
    def inverse_index(self, X_f_train):
        # [Same as your original code]
        nr = self.nr
        radius = self.radius
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        zn = self.neighbour_index(X_f_train) # Re-use or pass in if optimization needed
        
        # Note: Re-implementing logic briefly for completeness as per provided snippet
        for j in range(X_f_train.shape[0]): 
            ngr1 = zn[j].tolist()
            x = X_f_train[j,:][None,:]
            n = x.shape[1]
            
            xd = X_f_train[ngr1,:][None,:]-x
            md = torch.einsum('abi,abj->aij',xd,xd)
            md = md + 1e-6 * torch.eye(n).to(device).unsqueeze(0)
            md_inv = torch.inverse(md)
            zmd[j,:,:] = md_inv
        return zmd

    # [grad1 and grad2 functions remain exactly the same]
    def grad1(self, xx, u_0, n_index, inv_mat):
        if u_0.dim() == 2: u_0 = u_0.unsqueeze(0)
        B, N, _ = u_0.shape
        n_index = n_index.long()
        x_ngr = xx[n_index] 
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, self.nr)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, self.nr)
        u_ngr = u_0[batch_indices, expanded_n_index, :] 
        x_d = x_ngr - xx.unsqueeze(1) 
        u_d = u_ngr - u_0.unsqueeze(2) 
        u_ds = torch.sum(u_d * x_d.unsqueeze(0), dim=2) 
        zd = torch.einsum('nij, bnj -> bni', inv_mat, u_ds)
        return zd
    
    def grad2(self, xx, u_x_t, n_index, inv_mat):
        if u_x_t.dim() == 2: u_x_t = u_x_t.unsqueeze(0)
        B, N, D = u_x_t.shape
        n_index = n_index.long()
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, self.nr)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, self.nr)
        u_xngr = u_x_t[batch_indices, expanded_n_index, :]
        u_xd = u_xngr - u_x_t.unsqueeze(2) 
        x_ngr = xx[n_index] 
        x_d = x_ngr - xx.unsqueeze(1) 
        prod = u_xd.unsqueeze(-1) * x_d.unsqueeze(0).unsqueeze(-2) 
        u_xds = torch.sum(prod, dim=2) 
        zdd = torch.einsum('bnij, njl -> bnil', u_xds, inv_mat)
        return zdd
    
    def loss_PDE(self, s_xy, x_to_train_f, u, n_index, inv_mat):
        # [Same as your original code]
        u_grad = self.grad1(x_to_train_f, u, n_index, inv_mat) 
        a_grad = self.grad1(x_to_train_f, s_xy, n_index, inv_mat) 
        u_hess = self.grad2(x_to_train_f, u_grad, n_index, inv_mat) 
        
        u_x, u_y, u_z = u_grad[:,:,0:1], u_grad[:,:,1:2], u_grad[:,:,2:3]
        a_x, a_y, a_z = a_grad[:,:,0:1], a_grad[:,:,1:2], a_grad[:,:,2:3]
        
        u_xx = u_hess[:,:,0,0].unsqueeze(2)
        u_yy = u_hess[:,:,1,1].unsqueeze(2)
        u_zz = u_hess[:,:,2,2].unsqueeze(2)
        
        # div(K grad(u)) = K*Laplacian(u) + grad(K).grad(u)
        term1 = s_xy * (u_xx + u_yy + u_zz)
        term2 = a_x * u_x + a_y * u_y + a_z * u_z
        res = term1 + term2
        
        target = torch.zeros_like(res)
        return self.loss_function(res, target)     

    def loss(self, s_xy, u, u_target, x_to_train_f, n_index, inv_mat, sx=50, sy=50, sz=5):
        """
        CORRECTED LOSS FOR X-DIRECTION FLOW
        Inlet: X=0 (Index 0 in dimension 1)
        Outlet: X=Max (Index -1 in dimension 1)
        """
        B = u.shape[0]
        N = u.shape[1]
        
        # ============ 1. PDE Loss (Interior) ============
        pde_loss = self.loss_PDE(s_xy, x_to_train_f, u, n_index, inv_mat)
        
        # Reshape to 3D grid: (B, sx, sy, sz)
        # Assuming flattened input is C-ordered (row-major) matching (sx, sy, sz)
        u_grid = u.view(B, sx, sy, sz)
        u_target_grid = u_target.view(B, sx, sy, sz)
        k_grid = s_xy.view(B, sx, sy, sz)
        
        # ============ 2. Dirichlet BC Loss (X-FACES) ============
        # Inlet at X=0 -> P=1 (Indices: [:, 0, :, :])
        # Outlet at X=end -> P=0 (Indices: [:, -1, :, :])
        
        bc_inlet_pred = u_grid[:, 0, :, :]   # (B, sy, sz)
        bc_outlet_pred = u_grid[:, -1, :, :] # (B, sy, sz)
        
        bc_inlet_target = u_target_grid[:, 0, :, :]
        bc_outlet_target = u_target_grid[:, -1, :, :]
        
        # Flatten
        dirichlet_pred = torch.cat([
            bc_inlet_pred.reshape(B, -1),
            bc_outlet_pred.reshape(B, -1)
        ], dim=1).unsqueeze(-1)
        
        dirichlet_target = torch.cat([
            bc_inlet_target.reshape(B, -1),
            bc_outlet_target.reshape(B, -1)
        ], dim=1).unsqueeze(-1)
        
        dirichlet_loss = self.loss_function(dirichlet_pred, dirichlet_target)
        
        # ============ 3. Neumann BC Loss (Y and Z FACES) ============
        # Zero flux on Y=0, Y=end, Z=0, Z=end
        # q = -k * grad(p) . n
        
        # Compute gradients
        u_grad = self.grad1(x_to_train_f, u, n_index, inv_mat) # (B, N, 3)
        u_grad_grid = u_grad.view(B, sx, sy, sz, 3)
        
        # Y-Face Gradients (Normal is +/- Y-axis)
        grad_y = u_grad_grid[..., 1] # Component 1 is Y-deriv
        # Z-Face Gradients (Normal is +/- Z-axis)
        grad_z = u_grad_grid[..., 2] # Component 2 is Z-deriv
        
        # Fluxes (q = -k * du/dn)
        # Note: We minimize squared flux, so sign of normal doesn't matter for MSE(flux, 0)
        
        # Y=0 Face
        flux_y0 = k_grid[:, :, 0, :] * grad_y[:, :, 0, :]
        # Y=end Face
        flux_y1 = k_grid[:, :, -1, :] * grad_y[:, :, -1, :]
        
        # Z=0 Face
        flux_z0 = k_grid[:, :, :, 0] * grad_z[:, :, :, 0]
        # Z=end Face
        flux_z1 = k_grid[:, :, :, -1] * grad_z[:, :, :, -1]
        
        neumann_fluxes = torch.cat([
            flux_y0.reshape(B, -1),
            flux_y1.reshape(B, -1),
            flux_z0.reshape(B, -1),
            flux_z1.reshape(B, -1)
        ], dim=1).unsqueeze(-1)
        
        neumann_target = torch.zeros_like(neumann_fluxes)
        neumann_loss = self.loss_function(neumann_fluxes, neumann_target)
        
        # ============ 4. Total Loss ============
        # Strong weighting on Dirichlet to enforce flow direction
        total_loss = 1.0 * pde_loss + 1.0 * neumann_loss + 15000.0 * dirichlet_loss # [6k, 8k, 10k]
        
        return total_loss, {
            'pde_loss': pde_loss.item(),
            'neumann_loss': neumann_loss.item(),
            'dirichlet_loss': dirichlet_loss.item()
        }