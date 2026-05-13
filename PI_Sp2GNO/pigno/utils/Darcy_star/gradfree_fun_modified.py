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

class gradientfree(nn.Module):
    def __init__(self):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 12
        # self.radius =  0.0825   
        self.radius =  0.0625
    
 
    
    def neighbour_index_optimized_2(self, X_f_train):
        
        dist_matrix = torch.cdist(X_f_train, X_f_train)
        dist_matrix[dist_matrix > self.radius] = float('inf')
        _, indices = torch.topk(dist_matrix, self.nr, largest=False, sorted=False)
        breakpoint()
        return indices
    
    def neighbour_index_optimized_1(self, X_f_train):

        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2) 
        neighbor_mask = (dist_squared <= radius_squared)
        breakpoint()
        neighbor_indices = neighbor_mask.argsort(dim=1, descending=True)[:, :self.nr]

        return neighbor_indices

    def inverse_index_optimized(self, X_f_train,neighbor_indices):
        N = X_f_train.shape[0]
        x_ngr = X_f_train[neighbor_indices]  # Shape: [N, nr, 2]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        md = torch.einsum('ijk,ijl->ikl', dx, dx)  # Shape: [N, nr, nr]
        
        # identity = torch.eye(2, device=X_f_train.device).unsqueeze(0).unsqueeze(0).repeat(N, self.nr, 1, 1)
        md_inv = torch.linalg.inv(md) # + 1e-8 * identity)
        
        md_inv = md_inv.unsqueeze(1).repeat(1,self.nr,1,1)

        return md_inv
    
    # def neighbour_index_optimized_3(self, X_f_train):
    #     # Calculate squared radius and distances
    #     radius_squared = self.radius ** 2
    #     dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
    #     # Mask to identify neighbors within the radius
    #     neighbor_mask = dist_squared <= radius_squared
        
    #     # Replace distances of non-neighbors with a large value (infinity)
    #     dist_squared[~neighbor_mask] = float('inf')
        
    #     # Sort distances and get sorted indices
    #     sorted_distances, sorted_indices = dist_squared.sort(dim=1)
    #     num_rows = X_f_train.size(0)
        
    #     # Mask invalid neighbors (those with `inf` distance) after sorting
    #     valid_neighbor_mask = sorted_distances[:, :self.nr] < radius_squared
        
    #     # Prepare output tensor and fill valid neighbor indices
    #     # neighbor_indices = torch.zeros((X_f_train.size(0), self.nr), dtype=torch.long, device=X_f_train.device)
    #     neighbor_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1).expand(num_rows, self.nr)
    #     breakpoint()
    #     neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
    #     breakpoint()
    #     return neighbor_indices


    # def neighbour_index_optimized_4(self, X_f_train):
    #     # Calculate squared radius and distances
    #     radius_squared = self.radius ** 2
    #     dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
    #     # Mask to identify neighbors within the radius
    #     neighbor_mask = dist_squared <= radius_squared
        
    #     # Replace distances of non-neighbors with a large value (infinity)
    #     dist_squared[~neighbor_mask] = float('inf')
        
    #     # Sort distances and get sorted indices
    #     sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
    #     # Initialize neighbor indices with row numbers
    #     num_rows = X_f_train.size(0)
    #     neighbor_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1).expand(num_rows, self.nr)
        
    #     # Assign valid neighbors
    #     valid_neighbor_mask = sorted_distances[:, :self.nr] < radius_squared
    #     neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
    #     breakpoint()
    #     return neighbor_indices

    def neighbour_index_optimized_4(self, X_f_train):
        # Calculate squared radius and distances
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        # Mask to identify neighbors within the radius
        neighbor_mask = dist_squared <= radius_squared
        
        # Replace distances of non-neighbors with a large value (infinity)
        dist_squared[~neighbor_mask] = float('inf')
        
        # Sort distances and get sorted indices
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        # Mask invalid neighbors (those with `inf` distance) after sorting
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        # Prepare output tensor
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        # Assign valid neighbors
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # Fill remaining positions with row numbers
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices


    def inverse_index_original(self,X_f_train):

        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        for j in range(X_f_train.shape[0]): 
                ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
                x = X_f_train[j,:][None,:]
                n = x.shape[1]
                md = torch.zeros((n,n)).to(device)
                ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()
                ngr1[0:len(ngr1_d)] = ngr1_d
                zn[j,:] = torch.tensor(ngr1)[0:nr]
                xd = X_f_train[ngr1_d[0:nr],:][None,:]-x
                md = torch.einsum('abi,abj->aij',xd,xd)
                md_inv = torch.inverse(md)
                zmd[j,:,:] = md_inv
        return zmd
    
    def calc_del_x_Sigma_inv(self, xx):
        # breakpoint()
        n_index = self.n_index
        m = n_index.shape[1] 
        x_ngr = xx[n_index.tolist(), :]

        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # Change here: 'ijk' instead of 'ik'
        return x_contracted

    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u
    
    
    def grad1_modified(self,u_0):
        # breakpoint()
        n_index = self.n_index
        m = n_index.shape[1]
        u_ngr = u_0[n_index.tolist(),:]

        # u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,2)
        u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,1)
        grad = torch.einsum('ijp,ijk->ik', u_d, self.del_x_Sigma_inv)
        return grad
    
    def grad2_modified(self, u_x_t):
        # breakpoint()
        
        n_index = self.n_index
        m = n_index.shape[1]
        n = u_x_t.shape[0] # Get the batch size

        u_ngr = u_x_t[n_index.tolist(), :]

        x_eq = self.del_x_Sigma_inv[:, :, 0:1]  # Shape: [N, m, 1]
        y_eq = self.del_x_Sigma_inv[:, :, 1:2]  # Shape:self.del_x_Sigma_inv, 1]

        # Repeat each dimension twice and concatenate
        repeated_x_y_eq = torch.cat([x_eq, x_eq, y_eq, y_eq], dim=2)  
 
        u_d = u_ngr.repeat(1, 1, 2) - u_x_t.unsqueeze(1).repeat(1, m, 2)
        zdd = torch.einsum('ijp,ijk->ik', u_d, repeated_x_y_eq).reshape(n, 4)
        
        return zdd
    
    def grad2_modified_1(self, u_x_t):
        # breakpoint()
        
        n_index = self.n_index
        m = n_index.shape[1]
        n = u_x_t.shape[0] # Get the batch size

        u_ngr = u_x_t[n_index.tolist(), :]
 
        u_d = u_ngr - u_x_t.unsqueeze(1).repeat(1, m, 1)
        zdd = torch.einsum('ijp,ijk->ipk', u_d, self.del_x_Sigma_inv).reshape(n, 4)
        
        return zdd

    def loss_PDE(self,x_to_train_f,u):

        
        nu = 0.01/np.pi
                                
        u_x_y = self.grad1_modified(u)                                        
        u_xx_yy = self.grad2_modified_1(u_x_y)                                                                                                              
        # u_x = u_x_y[:,[0]]
        # u_y = u_x_y[:,[1]]
      
        # u_x = u_x_y[:,[0]]
        # u_y = u_x_y[:,[1]]
        #u_xx = u_xx_xy[:,[0]]
        #u_yy = u_xy_yy[:,[1]]
        #u_xx = u_xx_yy[:,[0]]
        u_xx = u_xx_yy[:,[0]]
        u_yy = u_xx_yy[:,[3]]
        
        f = u_xx + u_yy + 10
        f_hat =  torch.zeros(x_to_train_f.shape[0],1).to(device)
        loss_f = self.loss_function(f,f_hat)
        return  loss_f     

    def loss(self,up,usol,x_f_train, BC_flags):

        x_f_train_int = x_f_train[np.where(BC_flags == 0)[0], :][:,:]

        up_int = up[np.where(BC_flags == 0)[0], :][:,:]

        up_bc = up[np.where(BC_flags == 1)[0], :]
        usol_bc = usol[np.where(BC_flags == 1)[0], :]

        # n_index and inv_matrix is taking a lot time .
        t1 = time.perf_counter()
        self.n_index = self.neighbour_index_optimized_4(x_f_train_int)
        t2 = time.perf_counter()
        # print(f"Time taken to get neighbour index: {t2-t1}")
        # self.n_index = self.neighbour_index_optimized_2(x_f_train_int)

        self.inv_mat = self.inverse_index_optimized(x_f_train_int, self.n_index)

        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train_int)

        loss_u = self.loss_BC(up_bc,usol_bc)

        loss_f = self.loss_PDE(x_f_train_int, up_int)

        
        loss_val = 300*loss_u + loss_f  # optimal value is arround 300
        return loss_val
 