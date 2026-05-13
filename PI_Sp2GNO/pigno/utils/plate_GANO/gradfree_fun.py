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

import torch
import torch.nn as nn

class gradientfree(nn.Module):
    def __init__(self):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 12
        # self.radius =  0.0825   
        self.radius =  0.0425
    
    def neighbour_index(self, X_f_train):
        radius = self.radius
        nr = self.nr
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()
            ngr1[0:len(ngr1_d)] = ngr1_d
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 

    def inverse_index(self,X_f_train):
        radius = self.radius
        nr = self.nr
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],nr,2,2]).to(device) 
        for j in range(X_f_train.shape[0]):
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()
            ngr1[0:len(ngr1_d)] = ngr1_d
            zn[j,:] = torch.tensor(ngr1)[0:nr]
            xd = X_f_train[ngr1_d[0:nr],:][None,:]-x
            md = torch.einsum('abi,abj->aij',xd,xd)
            md_inv = torch.inverse(md) 
            zmd[j,:,:,:] = md_inv.unsqueeze(1)  
        return zmd
    

    def neighbour_index_optimized_1(self, X_f_train):

        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2) 
        neighbor_mask = (dist_squared <= radius_squared)
        neighbor_indices = neighbor_mask.argsort(dim=1, descending=True)[:, :self.nr]

        return neighbor_indices
    
    def neighbour_index_optimized_2(self, X_f_train):
        
        dist_matrix = torch.cdist(X_f_train, X_f_train)
        dist_matrix[dist_matrix > self.radius] = float('inf')
        _, indices = torch.topk(dist_matrix, self.nr, largest=False, sorted=False)

        return indices

    def inverse_index_optimized(self, X_f_train,neighbor_indices):
        N = X_f_train.shape[0]
        x_ngr = X_f_train[neighbor_indices]  # Shape: [N, nr, 2]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        md = torch.einsum('ijk,ijl->ijkl', dx, dx)  # Shape: [N, nr, nr]
        identity = torch.eye(2, device=X_f_train.device).unsqueeze(0).unsqueeze(0).repeat(N, self.nr, 1, 1)
        # breakpoint()

        md_inv = torch.linalg.inv(md)#+ 1e-6 * identity)
        
        return md_inv
    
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
        n_index = self.n_index
        m = n_index.shape[1] 
        x_ngr = xx[n_index.tolist(), :]  
        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # Change here: 'ijk' instead of 'ik'
        return x_contracted

    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u
    
    def grad1(self,xx,u_0,n_index,inv_mat):

        zd = torch.zeros(xx.shape, dtype=torch.float)
        m = n_index.shape[1]
        x_ngr = xx[n_index.tolist(),:]
        u_ngr = u_0[n_index.tolist(),:]
        x_d  = x_ngr-xx.unsqueeze(1).repeat(1,m,1)
        u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,1)
        u_ds = torch.sum(torch.einsum('ijp,ikp->ikp',(u_d.permute(0,2,1)),(x_d.permute(0,2,1))),dim=2)
        zd = torch.einsum('kj,kji->ki',u_ds,inv_mat)
        return zd
    
    def grad2(self,xx,u_x_t,n_index,inv_mat):

        zdd = torch.zeros(u_x_t.shape[0], 2*u_x_t.shape[1],dtype=torch.float)
        n = u_x_t.shape[0]
        m = n_index.shape[1]
        x_ngr = xx[n_index.tolist(),:]
        u_xngr = u_x_t[n_index.tolist(),:]
        x_d  = x_ngr-xx.unsqueeze(1).repeat(1,m,1)
        u_xd = u_xngr-u_x_t.unsqueeze(1).repeat(1,m,1)
        u_xds = torch.sum(torch.einsum('ijr,ipr->ijpr',(u_xd.permute(0,2,1)),(x_d.permute(0,2,1))),dim=3)
        zdd = torch.einsum('kij,kjl->kil',u_xds,inv_mat).reshape([n,4])
        return zdd
    
    def grad1_modified(self,u_0):
        n_index = self.n_index
        m = n_index.shape[1]
        u_ngr = u_0[n_index.tolist(),:]

        u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,2)
        grad = torch.einsum('ijp,ijk->ik', u_d, self.del_x_Sigma_inv)
        return grad
    
    def grad2_modified(self, u_x_t):
        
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

    def loss_PDE(self,x_to_train_f,u):

        
        nu = 0.01/np.pi
                                
        u_x_y = self.grad1_modified(u)                                        
        u_xx_yy = self.grad2_modified(u_x_y)                                                                                                              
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

        # BC_flags = BC_flags.unsqueeze(1)

        # breakpoint()

        x_f_train_int = x_f_train[np.where(BC_flags == 0)[0], :][:,:]
        # breakpoint()
        # x_f_train_int = x_f_train_int[(x_f_train_int != 0).any(dim=1)]


        up_int = up[np.where(BC_flags == 0)[0], :][:,:]

        up_bc = up[np.where(BC_flags == 1)[0], :]
        usol_bc = usol[np.where(BC_flags == 1)[0], :]

        t1 = time.perf_counter()
        
        # n_index and inv_matrix is taking a lot time .
        self.n_index = self.neighbour_index_optimized_2(x_f_train_int)
        t2 = time.perf_counter()
        
        # print("time for n_index", t2-t1)

        t1 = time.perf_counter()
        self.inv_mat = self.inverse_index_optimized(x_f_train_int, self.n_index)
        t2 = time.perf_counter()
        # print("time for inv_mat", t2-t1)

        t1 = time.perf_counter()
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train_int)
        t2 = time.perf_counter()
        # print("time for del_x_Sigma_inv", t2-t1)

        t1 = time.perf_counter()
        loss_u = self.loss_BC(up_bc,usol_bc)
        t2 = time.perf_counter()
        # print("time for loss_BC", t2-t1)

        t1 = time.perf_counter()
        loss_f = self.loss_PDE(x_f_train_int, up_int)
        t2 = time.perf_counter()
        # print("time for loss_PDE", t2-t1)
        
        loss_val = 30*loss_u + loss_f  # optimal value is arround 300
        return loss_val
 