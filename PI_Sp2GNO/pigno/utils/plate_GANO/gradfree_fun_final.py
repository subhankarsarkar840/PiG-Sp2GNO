"""
This code defines grident functions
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

import torch
import torch.nn as nn

class gradientfree(nn.Module):
    def __init__(self):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 12 
        self.radius = 1.0
        self.dtype = torch.float32
        # self.n_index = self._compute_neighbour_index(x_f_train)
        # self.inv_mat = self._compute_inverse_index(x_f_train, self.n_index)
        # self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(x_f_train)
        

    def _compute_neighbour_index(self, X_f_train):
        # breakpoint()
        # X_f_train: (num_points, 2)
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
        # X_f_train: (num_points, 2)
        # neighbor_indices: (num_points, nr)
        
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]

        x_ngr = torch.gather(X_f_train.unsqueeze(1).expand(-1, nr, -1), # Input: (N, 1, D) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1])) # Index: (N, nr, D)
        
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        
        md = torch.matmul(dx.transpose(-1, -2), dx) 

        md_inv = torch.linalg.inv(md + 1e-6 * torch.eye(2, dtype=self.dtype, device=X_f_train.device).unsqueeze(0)) # Shape: [N, 2, 2]
        
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1) # Shape: [N, nr, 2, 2]

        return md_inv_repeated

    def _compute_del_x_Sigma_inv(self, xx):
        # xx: (num_points, 2)
        n_index = self.n_index # (num_points, nr)
        m = n_index.shape[1] # nr
        
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, m, -1), # Input: (N, 1, 2) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1])) # Index: (N, nr, D)
        
        x_d = x_ngr - xx.unsqueeze(1) # (num_points, nr, 2)

        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        
        return x_contracted # Return on CPU, move to device in __call__

    def _compute_gradient_stochastic_projection_scalar(self, scalar_field_reshaped):
        # scalar_field_reshaped: (batch_size, num_points, 1)
        batch_size, num_points, _ = scalar_field_reshaped.shape
        nr = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

        # Use advanced indexing to get neighbor values
        # Create batch_indices for advanced indexing
        batch_indices = torch.arange(batch_size, device=scalar_field_reshaped.device).view(-1, 1, 1).expand(-1, num_points, nr)
        
        # Use advanced indexing to get neighbor values
        U_ngr = scalar_field_reshaped[batch_indices, expanded_n_index, :] # (B, N, nr, 1)

        U_d = U_ngr - scalar_field_reshaped.unsqueeze(2) # (B, N, nr, 1)

        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 2)

        grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded) # (B, N, 2)
        
        return grad

    def loss_BC(self, pred, gt, coors,params, flag_BCxy, flag_BC_load, flag_BCy, n_index, inv_mat):
        # breakpoint()

        u_pred = pred[...,0].unsqueeze(-1)
        v_pred = pred[...,1].unsqueeze(-1)
        
        u_gt = gt[...,0].unsqueeze(-1)
        v_gt = gt[...,1].unsqueeze(-1)
        
        u_load_pred = u_pred[np.where(flag_BC_load.flatten()==1)[0],:]
        v_load_pred = v_pred[np.where(flag_BC_load.flatten()==1)[0],:]
        
        u_load_gt = u_gt[np.where(flag_BC_load.flatten()==1)[0],:]
        v_load_gt = v_gt[np.where(flag_BC_load.flatten()==1)[0],:]
        
        u_BCxy_pred= u_pred[np.where(flag_BCxy.flatten()==1)[0], :]
        v_BCxy_pred= v_pred[np.where(flag_BCxy.flatten()==1)[0], :]
        
                            
        bc_loss1 = self.loss_function(u_load_pred, u_load_gt) # left and right edges u
        bc_loss2 = self.loss_function(v_load_pred, v_load_gt) # left and right edges v
        bc_loss3 = torch.mean(u_BCxy_pred**2) + torch.mean(v_BCxy_pred**2) # hole boundaries
        
    
        
        bc_loss4 = self.bc_edgeY_loss(flag_BCy)
        bc_loss = bc_loss1 + bc_loss2 + bc_loss3 + bc_loss4
        
        
        return bc_loss
    
    def struct_loss(self, u, v, x_coor, y_coor, params,mask, n_index, inv_mat):
        

        E, mu = params
        G = E / 2 / (1+mu)
        # breakpoint()
        u_x_u_y = self._compute_gradient_stochastic_projection_scalar(u.unsqueeze(0)).squeeze(0)
        v_x_v_y = self._compute_gradient_stochastic_projection_scalar(v.unsqueeze(0)).squeeze(0)
        
        
        eps_xx = u_x_u_y[:,[0]]
        eps_yy = v_x_v_y[:,[1]]
    
        u_y = u_x_u_y[:,[1]]
        v_x = v_x_v_y[:,[0]]
        

        self.eps_xy = (u_y + v_x)

        self.sigma_xx = (E / (1-mu**2)) * (eps_xx + mu*(eps_yy))
        self.sigma_yy = (E / (1-mu**2)) * (eps_yy + mu*(eps_xx))
        self.sigma_xy = G * self.eps_xy
        
        grads_sigma_xx = self._compute_gradient_stochastic_projection_scalar(self.sigma_xx.unsqueeze(0)).squeeze(0)
        grads_sigma_yy = self._compute_gradient_stochastic_projection_scalar(self.sigma_yy.unsqueeze(0)).squeeze(0)
        grads_sigma_xy = self._compute_gradient_stochastic_projection_scalar(self.sigma_xy.unsqueeze(0)).squeeze(0)
            
            
        rx = grads_sigma_xx[:,[0]] + grads_sigma_xy[:,[1]]   
        ry = grads_sigma_xy[:,[0]] + grads_sigma_yy[:,[1]]

        loss = torch.mean(rx**2) +torch.mean(ry**2)
        return loss

    # Neumann Boundation condition loss
    def bc_edgeY_loss(self, flag_BCy):
        # breakpoint()
        loss = torch.mean(self.sigma_yy[np.where(flag_BCy.flatten()==1)[0], :]**2) + torch.mean(self.sigma_xy[np.where(flag_BCy.flatten()==1)[0], :]**2)

        return loss
    

    def loss(self,pred, gt, params, coor, flag_BCxy, flag_BC_load, flag_BCy):
        
        # breakpoint()
        
        self.n_index = self._compute_neighbour_index(coor)

        self.inv_mat = self._compute_inverse_index(coor, self.n_index)

        self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(coor)

        u = pred[...,0].unsqueeze(-1)
        v = pred[...,1].unsqueeze(-1)
        
        x_coor = coor[...,0].unsqueeze(-1)
        y_coor = coor[...,1].unsqueeze(-1)
        
        loss_pde = self.struct_loss(u, v, x_coor, y_coor, params,1 -(flag_BCxy+flag_BC_load+flag_BCy), self.n_index, self.inv_mat)
        loss_bc = self.loss_BC(pred, gt, coor,params,flag_BCxy, flag_BC_load,flag_BCy, self.n_index, self.inv_mat)
        

        # loss_val = loss_bc + 0.00001* loss_pde # optimal value is arround 10 or 0.00001
        loss_val = 10* loss_bc + loss_pde # optimal value of coefficient of loss_bc is arround 25.0 with encoder
        # experiment order: [25, 5, 10, 50,100, 200, 500, 1000, 2000, 5000]; Result: value lies between 5 to 10 or 5 to 25 without encoder
        return loss_val.float()
   
 