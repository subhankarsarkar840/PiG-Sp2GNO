"""
This code defines grident functions
"""

import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.

#from scipy.stats import qmc
import numpy as np
import time
#Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')
import matplotlib.pyplot as plt



class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 16
        self.radius =  0.024  # 0.034 for the smoothest ChatGPT one
        self.nu = 1.0
        # self.n_index = self.neighbour_index(x_f_train)
        # self.inv_mat = self.inverse_index(x_f_train,self.n_index)

        self.n_index = self.compute_neighbour_index(x_f_train)
        self.inv_mat = self.compute_inverse_index(x_f_train, self.n_index)
        self.del_x_Sigma_inv = self.compute_del_x_Sigma_inv(x_f_train)

    def compute_neighbour_index(self, X_f_train):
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

    def compute_inverse_index(self, X_f_train, neighbor_indices):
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

    def compute_del_x_Sigma_inv(self, xx):
        # xx: (num_points, 2)
        n_index = self.n_index # (num_points, nr)
        m = n_index.shape[1] # nr
        
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, m, -1), # Input: (N, 1, 2) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1])) # Index: (N, nr, D)
        
        x_d = x_ngr - xx.unsqueeze(1) # (num_points, nr, 2)

        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        
        return x_contracted # Return on CPU, move to device in __call__

    def grad1(self, scalar_field_reshaped):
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
    

    def loss_PDE(self,ut,x_to_train_f,ut1):
        
        
        fluxdx = self.grad1(ut**2)
        udx2 = self.grad1(self.grad1(ut))
        udx4 = self.grad1(self.grad1(udx2))

        fluxdx0 = self.grad1(ut1**2)
        udx20 = self.grad1(self.grad1(ut1))
        udx40 = self.grad1(self.grad1(udx2))

        f = ut1 - ut - 0.5*0.1*((0.5*fluxdx + udx2 + self.nu *udx4) + (0.5*fluxdx0 + udx20 + self.nu *udx40))
        
        f_hat =  torch.zeros(x_to_train_f.shape[0],1).to(device)
        loss_f = self.loss_function(f,f_hat)
        
        return  loss_f
    
    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u
    
    def loss(self,up,usol,ut,x_to_train_f,ut1):

        loss_u = self.loss_BC(up,usol)
        loss_f = self.loss_PDE(ut,x_to_train_f,ut1)
        
        loss_val = loss_u + 6 *loss_f
        # experiment order [7, 8, 9]
        return loss_val
 




def plot_neighbors(X_f_train, neighbor_indices, radius, num_neighbors_to_plot=12):
    fig, ax = plt.subplots()
    ax.scatter(X_f_train[:, 0], X_f_train[:, 1], label='Training points')
    for i in range(num_neighbors_to_plot):
        x = X_f_train[i]
        neighbors = X_f_train[neighbor_indices[i]]
        for neighbor in neighbors:
            ax.plot([x[0], neighbor[0]], [x[1], neighbor[1]], color='gray', alpha=0.5)
    ax.set_title(f'Neighbors with radius {radius}')
    # plt.show()
    plt.savefig('neighbors_new_algo_.png')
    plt.close()