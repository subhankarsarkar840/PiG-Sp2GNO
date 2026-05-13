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
    def __init__(self, x_f_train):
        super(gradientfree, self).__init__() 
        self.loss_function = nn.MSELoss(reduction ='mean') 
        self.nr = 12 
        self.radius = 1.0   
        self.x_f_train = x_f_train
        self.n_index = self.neighbour_index(x_f_train, self.radius, self.nr)
        self.inv_mat = self.inverse_index(x_f_train, self.radius, self.nr)
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train)
        
    def neighbour_index(self, X_f_train, radius = 1.0, nr = 12):
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()
            ngr1[0:len(ngr1_d)] = ngr1_d
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 
                                                                                     #   doubt  #    #
    def inverse_index(self,X_f_train, radius = 1.0, nr = 12): # order of the runs [1.0 , 2.0, 1.5, 1.25]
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
    
    def calc_del_x_Sigma_inv(self, xx):
        n_index = self.n_index
        m = n_index.shape[1] 
        x_ngr = xx[n_index.tolist(), :]  
        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # Change here: 'ijk' instead of 'ik'
        return x_contracted

    def grad1(self,u_0):
        n_index = self.n_index
        m = n_index.shape[1]
        u_ngr = u_0[n_index.tolist(),:]
        u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,2)

        grad = torch.einsum('ijp,ijk->ik', u_d, self.del_x_Sigma_inv)
        return grad

    def loss_BC(self, pred, gt, coors,params, flag_BCxy, flag_BC_load, flag_BCy, n_index, inv_mat):

        u_pred = pred[...,0].unsqueeze(-1)
        v_pred = pred[...,1].unsqueeze(-1)
        
        u_gt = gt[...,0].unsqueeze(-1)
        v_gt = gt[...,1].unsqueeze(-1)
        
        u_load_pred = u_pred[np.where(flag_BC_load==1)[0],:]
        v_load_pred = v_pred[np.where(flag_BC_load==1)[0],:]
        
        u_load_gt = u_gt[np.where(flag_BC_load==1)[0],:]
        v_load_gt = v_gt[np.where(flag_BC_load==1)[0],:]
        
        u_BCxy_pred= u_pred[np.where(flag_BCxy==1)[0], :]
        v_BCxy_pred= v_pred[np.where(flag_BCxy==1)[0], :]
        
                            
        bc_loss1 = self.loss_function(u_load_pred, u_load_gt) # left and right edges u
        bc_loss2 = self.loss_function(v_load_pred, v_load_gt) # left and right edges v
        bc_loss3 = torch.mean(u_BCxy_pred**2) + torch.mean(v_BCxy_pred**2) # hole boundaries
        
    
        
        bc_loss4 = self.bc_edgeY_loss(flag_BCy)
        bc_loss = bc_loss1 + bc_loss2 + bc_loss3 + bc_loss4
        
        
        return bc_loss
    
    def struct_loss(self, u, v, x_coor, y_coor, params,mask, n_index, inv_mat):

        E, mu = params
        G = E / 2 / (1+mu)

        u_x_u_y = self.grad1(u)
        v_x_v_y = self.grad1(v)
        
        
        eps_xx = u_x_u_y[:,[0]]
        eps_yy = v_x_v_y[:,[1]]
    
        u_y = u_x_u_y[:,[1]]
        v_x = v_x_v_y[:,[0]]
        

        self.eps_xy = (u_y + v_x)

        self.sigma_xx = (E / (1-mu**2)) * (eps_xx + mu*(eps_yy))
        self.sigma_yy = (E / (1-mu**2)) * (eps_yy + mu*(eps_xx))
        self.sigma_xy = G * self.eps_xy
        
        grads_sigma_xx = self.grad1(self.sigma_xx)
        grads_sigma_yy = self.grad1(self.sigma_yy)
        grads_sigma_xy = self.grad1(self.sigma_xy)
            
            
        rx = grads_sigma_xx[:,[0]] + grads_sigma_xy[:,[1]]   
        ry = grads_sigma_xy[:,[0]] + grads_sigma_yy[:,[1]]

        loss = torch.mean(rx**2) +torch.mean(ry**2)
        return loss

    # Neumann Boundation condition loss
    def bc_edgeY_loss(self, flag_BCy):

        loss = torch.mean(self.sigma_yy[np.where(flag_BCy==1)[0], :]**2) + torch.mean(self.sigma_xy[np.where(flag_BCy==1)[0], :]**2)

        return loss
    

    def loss(self,pred, gt, params, coor, flag_BCxy, flag_BC_load, flag_BCy,n_index,inv_mat):

        u = pred[...,0].unsqueeze(-1)
        v = pred[...,1].unsqueeze(-1)
        
        x_coor = coor[...,0].unsqueeze(-1)
        y_coor = coor[...,1].unsqueeze(-1)
        
        loss_pde = self.struct_loss(u, v, x_coor, y_coor, params,1 -(flag_BCxy+flag_BC_load+flag_BCy), n_index, inv_mat)
        loss_bc = self.loss_BC(pred, gt, coor,params,flag_BCxy, flag_BC_load,flag_BCy, n_index, inv_mat)
        

        # loss_val = loss_bc + 0.00001* loss_pde # optimal value is arround 10 or 0.00001
        loss_val = 10.0* loss_bc + loss_pde # optimal value of coefficient of loss_bc is arround 25.0 with encoder
        # experiment order: [25, 5, 10, 50,100, 200, 500, 1000, 2000, 5000]; Result: value lies between 5 to 10 or 5 to 25 without encoder
        return loss_val.float()
   
 