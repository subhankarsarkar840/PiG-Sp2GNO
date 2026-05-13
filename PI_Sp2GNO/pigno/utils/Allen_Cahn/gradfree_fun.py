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
        # self.n_index = self.neighbour_index(x_f_train)
        # self.inv_mat = self.inverse_index(x_f_train,self.n_index)

        self.n_index = self.neighbour_index_old(x_f_train)
        self.inv_mat = self.inverse_index_old(x_f_train)
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train)

    def neighbour_index_old(self,X_f_train):
        nr = self.nr
        r = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            n = x.shape[1]
            ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)< r)[0].tolist()
            ngr1[0:len(ngr1_d)] = ngr1_d
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 
    
    def inverse_index_old(self,X_f_train):
        nr = self.nr
        r = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        for j in range(X_f_train.shape[0]): 
                ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
                x = X_f_train[j,:][None,:]
                n = x.shape[1]
                md = torch.zeros((n,n)).to(device);
                ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)< r)[0].tolist()
                ngr1[0:len(ngr1_d)] = ngr1_d
                zn[j,:] = torch.tensor(ngr1)[0:nr]
                xd = X_f_train[ngr1_d[0:nr],:][None,:]-x;
                md = torch.einsum('abi,abj->aij',xd,xd)
                md_inv = torch.inverse(md)
                zmd[j,:,:] = md_inv

        return zmd.unsqueeze(1).repeat(1,self.nr,1,1)
    
    def inverse_index(self, X_f_train,neighbor_indices):
        x_ngr = X_f_train[neighbor_indices]  # Shape: [N, nr, 2]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        md = torch.einsum('ijk,ijl->ikl', dx, dx)  # Shape: [N, nr, nr]
        md_inv = torch.linalg.inv(md)
        md_inv = md_inv.unsqueeze(1).repeat(1,self.nr,1,1)

        return md_inv
    

    def neighbour_index(self, X_f_train):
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

    
    def calc_del_x_Sigma_inv(self, xx):

        n_index = self.n_index
        m = n_index.shape[1] 
        x_ngr = xx[n_index.tolist(), :]

        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)

        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # Change here: 'ijk' instead of 'ik'
        return x_contracted

    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u
    
    
    def grad1(self, u_0):
        if u_0.dim() == 2:
            n_index = self.n_index.long()
            m = n_index.shape[1]
            u_ngr = u_0[n_index, :]
            u_d = u_ngr - u_0.unsqueeze(1)
            grad = torch.einsum('nik,nij->nj', u_d, self.del_x_Sigma_inv)
            return grad
        else:
            B, N, _ = u_0.shape
            n_index = self.n_index.long()
            u_ngr = u_0[:, n_index, :] # [B, N, nr, 1]
            u_d = u_ngr - u_0.unsqueeze(2) # [B, N, nr, 1]
            grad = torch.einsum('bnik,nij->bnj', u_d, self.del_x_Sigma_inv) # [B, N, 2]
            return grad

    
    def grad2(self, u_x_t):
        if u_x_t.dim() == 2:
            n_index = self.n_index.long()
            u_ngr = u_x_t[n_index, :]
            u_d = u_ngr - u_x_t.unsqueeze(1)
            zdd = torch.einsum('nik,nij->nkj', u_d, self.del_x_Sigma_inv).reshape(-1, 4)
            return zdd
        else:
            B, N, _ = u_x_t.shape
            n_index = self.n_index.long()
            u_ngr = u_x_t[:, n_index, :] # [B, N, nr, 2]
            u_d = u_ngr - u_x_t.unsqueeze(2) # [B, N, nr, 2]
            zdd = torch.einsum('bnik,nij->bnkj', u_d, self.del_x_Sigma_inv) # [B, N, 2, 2]
            return zdd.reshape(B, N, 4)
    

    def loss_PDE1(self,ut,x_to_train_f,ut1,n_index,inv_mat):
        
        
        nu = 0.01/np.pi
                                
        u_x_y = self.grad1(x_to_train_f,ut,n_index,inv_mat)                                        
        u_xx_yy = self.grad2(x_to_train_f,u_x_y,n_index,inv_mat)                                                                                                              
        # u_x = u_x_y[:,[0]]
        # u_y = u_x_y[:,[1]]
      
        u_xx = u_xx_yy[:,[0]]
        u_yy = u_xx_yy[:,[3]]
        
                                  
        u_x_y1 = self.grad1(x_to_train_f,ut1,n_index,inv_mat)                                        
        u_xx_yy1 = self.grad2(x_to_train_f,u_x_y1,n_index,inv_mat)                                                                                                              
        # u_x = u_x_y[:,[0]]
        # u_y = u_x_y[:,[1]]
      
        u_xx1 = u_xx_yy1[:,[0]]
        u_yy1 = u_xx_yy1[:,[3]]
        
        
        f = ut1-ut - 0.5*0.02*((0.01*(u_xx+u_yy) + ut-ut**3)+(0.01*(u_xx1+u_yy1) + ut1-ut1**3))
        
        f_hat =  torch.zeros(x_to_train_f.shape[0],1).to(device)
        loss_f = self.loss_function(f,f_hat)
        
        return  loss_f
    
    def loss_PDE(self, ut, x_to_train_f, ut1):
        u_x_y = self.grad1(ut)                                        
        u_xx_yy = self.grad2(u_x_y)                                                                                                              
        
        u_x_y1 = self.grad1(ut1)                                        
        u_xx_yy1 = self.grad2(u_x_y1)

        if ut.dim() == 2:
            u_xx = u_xx_yy[:, [0]]
            u_yy = u_xx_yy[:, [3]]
            u_xx1 = u_xx_yy1[:, [0]]
            u_yy1 = u_xx_yy1[:, [3]]
            f_hat = torch.zeros(x_to_train_f.shape[0], 1).to(device)
        else:
            u_xx = u_xx_yy[:, :, [0]]
            u_yy = u_xx_yy[:, :, [3]]
            u_xx1 = u_xx_yy1[:, :, [0]]
            u_yy1 = u_xx_yy1[:, :, [3]]
            f_hat = torch.zeros_like(ut).to(device)
        
        f = ut1 - ut - 0.5 * 0.02 * ((0.01 * (u_xx + u_yy) + ut - ut**3) + (0.01 * (u_xx1 + u_yy1) + ut1 - ut1**3))
        loss_f = self.loss_function(f, f_hat)
        return loss_f     

    # def loss(self,up,usol,x_f_train, BC_flags):

    #     x_f_train_int = x_f_train[np.where(BC_flags == 0)[0], :][:,:]

    #     up_int = up[np.where(BC_flags == 0)[0], :][:,:]

    #     up_bc = up[np.where(BC_flags == 1)[0], :]
    #     usol_bc = usol[np.where(BC_flags == 1)[0], :]

    #     self.n_index = self.neighbour_index(x_f_train_int)

    #     self.inv_mat = self.inverse_index(x_f_train_int, self.n_index)

    #     self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train_int)

    #     loss_u = self.loss_BC(up_bc,usol_bc)

    #     loss_f = self.loss_PDE(x_f_train_int, up_int)

        
    #     loss_val = 500*loss_u + loss_f  # optimal value is arround 300
    #     return loss_val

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