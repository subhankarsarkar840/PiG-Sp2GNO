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
    def __init__(self):
        super(gradientfree,self).__init__() #call __init__ from parent class 
        self.loss_function = nn.MSELoss(reduction ='mean') # THIS CAN BE lP_LOSS
        self.nr = 12 # THIS NEEDS TO BE ADJUSTED
        self.radius = 0.0625   # THIS NEEDS TO BE ADJUSTED
        
    def loss_BC(self,up,usol):
        loss_u = self.loss_function(up,usol)
        return loss_u
    
    # def darcy_loss(u, x_coor, y_coor):
    #     '''
    #     PDE residual = u_xx + u_yy + 10, where 10 is the constant uniform forcing term
    #     '''

    #     # define loss
    #     mse = nn.MSELoss()

    #     # compute pde residual

    #     pde_residual = u_xx + u_yy + 10
    #     pde_loss = mse(pde_residual, torch.zeros_like(pde_residual))

    #     return pde_loss
    
    def loss_PDE(self,s_xy,x_coor, y_coor,u):

        
        nu = 0.01/np.pi
        x_to_train_f = torch.cat([x_coor.unsqueeze(-1),y_coor.unsqueeze(-1)],dim = -1)

        # breakpoint()                        
        u_x = torch.autograd.grad(outputs=u, inputs=x_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        u_xx = torch.autograd.grad(outputs=u_x, inputs=x_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        u_y = torch.autograd.grad(outputs=u, inputs=y_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        u_yy = torch.autograd.grad(outputs=u_y, inputs=y_coor, grad_outputs=torch.ones_like(u),create_graph=True)[0]
        assert u_xx is not None, "u_xx gradient computation failed!"
        assert u_yy is not None, "u_yy gradient computation failed!"

        
        f = u_xx + u_yy -s_xy
        f_hat =  torch.zeros(x_to_train_f.shape[0],x_to_train_f.shape[1]).to(device)
        loss_f = self.loss_function(f,f_hat)
        return  loss_f     

    def loss(self,s_xy,up,usol,x_coor, y_coor,u):

        loss_u = self.loss_BC(up,usol)
        loss_f = self.loss_PDE(s_xy,x_coor, y_coor,u)
        
        loss_val = 1000*loss_u + loss_f # 1000
        return loss_val
   
 