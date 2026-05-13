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

class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree,self).__init__() #call __init__ from parent class 
        self.loss_function = nn.MSELoss(reduction ='mean') # THIS CAN BE lP_LOSS
        self.nr = 12 # THIS NEEDS TO BE ADJUSTED
        self.radius = 2.5   # THIS NEEDS TO BE ADJUSTED
        self.x_f_train = x_f_train
        self.n_index = self.neighbour_index(x_f_train, self.radius, self.nr)
        self.inv_mat = self.inverse_index(x_f_train, self.radius, self.nr)
        
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(x_f_train)
        
    def neighbour_index(self, X_f_train, radius = 1.0, nr = 12):
        # breakpoint()

        nr = nr
        radius = radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            n = x.shape[1]
            ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()
            ngr1[0:len(ngr1_d)] = ngr1_d
            zn[j,:] = torch.tensor(ngr1)[0:nr]
            # print(f'neighbor_index for node {j}', zn[j,:])
        return zn 
    
    def inverse_index(self,X_f_train, radius = 1.0, nr = 12):
        
        # breakpoint()

        nr = nr
        radius = radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        for j in range(X_f_train.shape[0]):
                # print(f'node {j}')
                # if X_f_train.shape[0] <1000:
                #     breakpoint()
                #     import matplotlib.pyplot as plt
                #     plt.figure()
                #     plt.scatter(X_f_train[:,0].cpu(),X_f_train[:,1].cpu())
                #     plt.scatter(X_f_train[j,0].cpu(),X_f_train[j,1].cpu())
                #     plt.savefig(f'node_{j}_Bc.png') 
            
                ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
                x = X_f_train[j,:][None,:]
                n = x.shape[1]
                md = torch.zeros((n,n)).to(device)
                ngr1_d= torch.where(torch.linalg.norm(X_f_train-x,axis=1)<radius)[0].tolist()

                # if X_f_train.shape[0] <1000:
                #     breakpoint()
                ngr1[0:len(ngr1_d)] = ngr1_d
                zn[j,:] = torch.tensor(ngr1)[0:nr]
                xd = X_f_train[ngr1_d[0:nr],:][None,:]-x
                md = torch.einsum('abi,abj->aij',xd,xd)
                md_inv = torch.inverse(md)
                zmd[j,:,:] = md_inv
                # print(f'inverse_neighbor_index for node {j}', zmd[j, :, :])
                
        return zmd
    
    def loss_BC(self, pred, gt, coors,params, flag_BCxy, flag_BC_load, flag_BCy, n_index, inv_mat):

        u_pred = pred[...,0].unsqueeze(-1)
        v_pred = pred[...,1].unsqueeze(-1)
        
        u_gt = gt[...,0].unsqueeze(-1)
        v_gt = gt[...,1].unsqueeze(-1)
        
        # x_coor = coors[...,0].unsqueeze(-1)
        # y_coor = coors[...,1].unsqueeze(-1)
        

        u_load_pred = u_pred[np.where(flag_BC_load==1)[0],:]
        v_load_pred = v_pred[np.where(flag_BC_load==1)[0],:]
        
        u_load_gt = u_gt[np.where(flag_BC_load==1)[0],:]
        v_load_gt = v_gt[np.where(flag_BC_load==1)[0],:]
        
        # xy_BC_coors = coors[np.where(flag_BCxy==1)[0],:]
        # y_BC_coors = coors[np.where(flag_BCy==1)[0],:]
        # load_BC_coors = coors[np.where(flag_BC_load==1)[0],:]

        
        u_BCxy_pred= u_pred[np.where(flag_BCxy==1)[0], :]
        v_BCxy_pred= v_pred[np.where(flag_BCxy==1)[0], :]
        
        # u_BCy_pred = u_pred[np.where(flag_BCy==1)[0], :]
        # v_BCy_pred = u_pred[np.where(flag_BCy==1)[0], :]
        
        # x_coor_BCy = x_coor[np.where(flag_BCy==1)[0], :]
        # y_coor_BCy = y_coor[np.where(flag_BCy==1)[0], :]
                            
        bc_loss1 = self.loss_function(u_load_pred, u_load_gt) # left and right edges u
        bc_loss2 = self.loss_function(v_load_pred, v_load_gt) # left and right edges v
        bc_loss3 = torch.mean(u_BCxy_pred**2) + torch.mean(v_BCxy_pred**2) # hole boundaries
        
        
        # coors_bcy = coors[np.where(flag_BCy==1)[0],:]
        # breakpoint()
        # n_index_bcy = n_index[np.where(flag_BCy==1)[0],:]
        # inv_mat_bcy = inv_mat[np.where(flag_BCy==1)[0],:,:]
        
        bc_loss4 = self.bc_edgeY_loss(flag_BCy)
        bc_loss = bc_loss1 + bc_loss2 + bc_loss3 + bc_loss4
        
        
        return bc_loss
    
    def grad1(self,u_0):
        
        # breakpoint()
        
        n_index = self.n_index
        # zd = torch.zeros(xx.shape, dtype=torch.float)
        m = n_index.shape[1]
        # x_ngr = xx[n_index.tolist(),:]
        u_ngr = u_0[n_index.tolist(),:]
        # # x_d  = x_ngr-xx.unsqueeze(1).repeat(1,m,1)
        # # u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,1)
        # x_d  = x_ngr-xx[np.where(mask==1)[0],:].unsqueeze(1).repeat(1,m,1)
        u_d = u_ngr-u_0.unsqueeze(1).repeat(1,m,1)
        # breakpoint()
        # u_ds = torch.sum(torch.einsum('ijp,ikp->ikp',(u_d.permute(0,2,1)),(x_d.permute(0,2,1))),dim=2)
        
        grad = torch.einsum('ijp,jpk->ik', u_d, self.del_x_Sigma_inv)
        return grad
    
    
    def calc_del_x_Sigma_inv(self, xx):
        
        """
        Computes gradients or related quantities by contracting tensors with optimizations.
        
        Parameters:
            xx (torch.Tensor): Input tensor of shape [n, p].
            n_index (torch.Tensor): Neighbor indices tensor of shape [n, m].
            inv_mat (torch.Tensor): Inverse matrix tensor of shape [n, p, p].
        
        Returns:
            torch.Tensor: Resultant tensor of shape [n, p].
        """
        # # Initialize the output tensor
        # zd = torch.zeros_like(xx, dtype=torch.float)
        n_index = self.n_index
        inv_mat = self.inv_mat
        # Number of neighbors for each sample
        m = n_index.shape[1]
        
        # Gather neighbor elements for xx and u_0
        x_ngr = xx[n_index.tolist(), :]  # Shape: [n, m, p]
        # u_ngr = u_0[n_index.tolist(), :]  # Shape: [n, m, p]
        
        # Filter active indices using the mask
        # Shape: [n_active]
        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        # u_d = u_ngr - u_0.unsqueeze(1).expand(-1, m, -1)
        
        # Pre-compute the contraction of x_d with inv_mat
        print(f"x_d shape: {x_d.shape}")
        print(f"inv_mat shape: {inv_mat.shape}")
        breakpoint()
        x_contracted = torch.einsum('ijp,jpk->ik', x_d, inv_mat)  # Shape: [n_active, p, m]
        
        # Compute u_d multiplied by the pre-computed contraction
        # u_ds = torch.einsum('ijp,jpk->ik', u_d, x_contracted)  # Shape: [n_active, p]
        
        # Store the result in zd
        # zd[active_indices] = u_ds
        
        return x_contracted

    # def grad2(self,xx,u_x_t, mask, n_index,inv_mat):
       

    #     zdd = torch.zeros(u_x_t.shape[0], 2*u_x_t.shape[1],dtype=torch.float)
    #     n = u_x_t.shape[0]
    #     m = n_index.shape[1]
    #     x_ngr = xx[n_index.tolist(),:]
    #     u_xngr = u_x_t[n_index.tolist(),:]
    #     # x_d  = x_ngr-xx.unsqueeze(1).repeat(1,m,1)
    #     # u_xd = u_xngr-u_x_t.unsqueeze(1).repeat(1,m,1)
    #     x_d  = x_ngr-xx[np.where(mask==1)[0],:].unsqueeze(1).repeat(1,m,1)
    #     u_xd = u_xngr-u_x_t[np.where(mask==1)[0],:].unsqueeze(1).repeat(1,m,1)
    #     u_xds = torch.sum(torch.einsum('ijr,ipr->ijpr',(u_xd.permute(0,2,1)),(x_d.permute(0,2,1))),dim=3)
    #     # breakpoint()
    #     zdd = torch.einsum('kij,kjl->kil',u_xds,inv_mat).reshape([n,4])
    #     return zdd
    
    def struct_loss(self, u, v, x_coor, y_coor, params,mask, n_index, inv_mat):
        # breakpoint()

        # extract parameters
        E, mu = params
        G = E / 2 / (1+mu)
        # coor = torch.cat((x_coor, y_coor), 1).to(device)
        # compute strain
        # mask_all = torch.tensor(np.ones_like(mask, dtype=int), dtype=torch.int32).cpu()
        
        # breakpoint()
        
        u_x_u_y = self.grad1(u)
        v_x_v_y = self.grad1(v)
        
        
        eps_xx = u_x_u_y[:,[0]]
        eps_yy = v_x_v_y[:,[1]]
    
        u_y = u_x_u_y[:,[1]]
        v_x = v_x_v_y[:,[0]]
        
        # eps_xx_full = self.grad1(coor,u,mask,n_index,inv_mat)[:,[0]]
        # eps_yy = self.grad1(coor,v,mask,n_index,inv_mat)[:,[1]]

        # eps_xx = torch.autograd.grad(outputs=u, inputs=x_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        # eps_yy = torch.autograd.grad(outputs=v, inputs=y_coor, grad_outputs=torch.ones_like(v),create_graph=True)[0]
        # u_y = torch.autograd.grad(outputs=u, inputs=y_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        # v_x = torch.autograd.grad(outputs=v, inputs=x_coor, grad_outputs=torch.ones_like(v),create_graph=True)[0]
        self.eps_xy = (u_y + v_x)

        # compute stress
        # sigma_xx = 2 * G * eps_xx + (E * mu / (1+mu)/ (1-2*mu)) * (eps_xx + eps_yy + eps_zz)
        # sigma_yy = 2 * G * eps_yy + (E * mu / (1+mu)/ (1-2*mu)) * (eps_xx + eps_yy + eps_zz)  # E * (eps_yy + mu * (eps_xx + eps_zz))
        # sigma_zz = 2 * G * eps_zz + (E * mu / (1+mu)/ (1-2*mu)) * (eps_xx + eps_yy + eps_zz)  # E * (eps_zz + mu * (eps_xx + eps_yy))
        self.sigma_xx = (E / (1-mu**2)) * (eps_xx + mu*(eps_yy))
        self.sigma_yy = (E / (1-mu**2)) * (eps_yy + mu*(eps_xx))
        self.sigma_xy = G * self.eps_xy
        
        grads_sigma_xx = self.grad1(self.sigma_xx)
        grads_sigma_yy = self.grad1(self.sigma_yy)
        grads_sigma_xy = self.grad1(self.sigma_xy)

        # compute residual
        # rx = torch.autograd.grad(outputs=sigma_xx, inputs=x_coor, grad_outputs=torch.ones_like(sigma_xx),create_graph=True)[0] +\
        #     torch.autograd.grad(outputs=sigma_xy, inputs=y_coor, grad_outputs=torch.ones_like(sigma_xy),create_graph=True)[0]
            
            
        rx = grads_sigma_xx[:,[0]] + grads_sigma_xy[:,[1]]   
        ry = grads_sigma_xy[:,[0]] + grads_sigma_yy[:,[1]]
        # breakpoint()
        # rx_pde = rx[np.where(mask==1)[0],:] 
        # ry_pde = ry[np.where(mask==1)[0],:]
        
        # sampled_index = np.random.choice(np.where(mask==1)[0], 1000)
        # rx_sampled =    rx[sampled_index,:]
        # ry_sampled =    ry[sampled_index,:]
            
        # ry = torch.autograd.grad(outputs=sigma_xy, inputs=x_coor, grad_outputs=torch.ones_like(sigma_xx),create_graph=True)[0] +\
        #     torch.autograd.grad(outputs=sigma_yy, inputs=y_coor, grad_outputs=torch.ones_like(sigma_xy),create_graph=True)[0]
        # loss = torch.mean(rx_sampled**2) +torch.mean(ry_sampled**2)
        loss = torch.mean(rx**2) +torch.mean(ry**2)
        return loss

    # Neumann Boundation condition loss
    def bc_edgeY_loss(self, flag_BCy):

        # coor = torch.cat((x_coor, y_coor), 1).to(device)
        # # extract parameters
        # E, mu = params
        # G = E / 2 / (1+mu)
        # # breakpoint()
        # u_x_u_y = self.grad1(coor,u,mask,n_index,inv_mat)
        # v_x_v_y = self.grad1(coor,v,mask,n_index,inv_mat)
        
        
        # eps_xx = u_x_u_y[:,[0]]
        # eps_yy = v_x_v_y[:,[1]]
    
        # u_y = u_x_u_y[:,[1]]
        # v_x = v_x_v_y[:,[0]]
          
        # # compute strain
        # # eps_xx = torch.autograd.grad(outputs=u, inputs=x_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        # # eps_yy = torch.autograd.grad(outputs=v, inputs=y_coor, grad_outputs=torch.ones_like(v),create_graph=True)[0]
        # # u_y = torch.autograd.grad(outputs=u, inputs=y_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        # # v_x = torch.autograd.grad(outputs=v, inputs=x_coor, grad_outputs=torch.ones_like(v),create_graph=True)[0]

        # eps_xy = (u_y + v_x)
        
        # # compute stress
        # sigma_yy = (E / (1-mu**2)) * (eps_yy + mu*(eps_xx))
        # sigma_xy = G * eps_xy

        loss = torch.mean(self.sigma_yy[np.where(flag_BCy==1)[0], :]**2) + torch.mean(self.sigma_xy[np.where(flag_BCy==1)[0], :]**2)

        return loss
    
    
    # def loss_PDE(self,s_xy,x_to_train_f,u,n_index,inv_mat):

        
    #     nu = 0.01/np.pi
                                
    #     u_x_y = self.grad1(x_to_train_f,u,n_index,inv_mat)                                        
    #     u_xx_yy = self.grad2(x_to_train_f,u_x_y,n_index,inv_mat)                                                                                                              
    #     # u_x = u_x_y[:,[0]]
    #     # u_y = u_x_y[:,[1]]
      
    #     # u_x = u_x_y[:,[0]]
    #     # u_y = u_x_y[:,[1]]
    #     #u_xx = u_xx_xy[:,[0]]
    #     #u_yy = u_xy_yy[:,[1]]
    #     #u_xx = u_xx_yy[:,[0]]
    #     u_xx = u_xx_yy[:,[0]]
    #     u_yy = u_xx_yy[:,[3]]
        
    #     f = u_xx + u_yy + 10
    #     f_hat =  torch.zeros(x_to_train_f.shape[0],1).to(device)
    #     loss_f = self.loss_function(f,f_hat)
    #     return  loss_f     

    def loss(self,pred, gt, params, coor, flag_BCxy, flag_BC_load, flag_BCy,n_index,inv_mat):
        # breakpoint()
        u = pred[...,0].unsqueeze(-1)
        v = pred[...,1].unsqueeze(-1)
        # u_pde = u[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:]
        # v_pde = v[np.where(flag_BCxy+flag_BC_load+flag_BCy==0)[0],:]
        # pde_coors = coor[np.where(flag_BC_load+flag_BCxy+flag_BCy==0)[0],:]
        
        x_coor = coor[...,0].unsqueeze(-1)
        y_coor = coor[...,1].unsqueeze(-1)
        
        # n_index_pde = n_index[np.where(flag_BC_load+flag_BCxy+flag_BCy==0)[0],:]
        # inv_mat_pde = inv_mat[np.where(flag_BC_load+flag_BCxy+flag_BCy==0)[0],:,:]
        loss_pde = self.struct_loss(u, v, x_coor, y_coor, params,1 -(flag_BCxy+flag_BC_load+flag_BCy), n_index, inv_mat)
        loss_bc = self.loss_BC(pred, gt, coor,params,flag_BCxy, flag_BC_load,flag_BCy, n_index, inv_mat)
        

        loss_val = 200*loss_bc + loss_pde # optimal value is arround 300
        return loss_val.float()
   
 