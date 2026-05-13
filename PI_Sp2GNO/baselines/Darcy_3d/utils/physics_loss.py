"""
Physics loss for 3D Darcy equation using PyTorch autograd.
PDE: -div(k * grad(u)) = 0  where k is permeability and u is pressure

Boundary Conditions:
- Dirichlet BC on y=0 and y=L_y faces (pressure specified)
- Neumann BC (no-flow) on x=0, x=L_x, z=0, z=L_z faces
"""

import torch
import torch.nn as nn
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Darcy3DPhysicsLoss(nn.Module):
    """
    Physics-informed loss for 3D Darcy flow using autograd.
    """
    def __init__(self, sx=50, sy=50, sz=5, Lx=100.0, Ly=100.0, Lz=20.0):
        super(Darcy3DPhysicsLoss, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.sx, self.sy, self.sz = sx, sy, sz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        
    def loss_BC_Dirichlet(self, u_pred, u_target):
        """Dirichlet boundary condition loss"""
        return self.loss_function(u_pred, u_target)
    
    def loss_PDE(self, k, u, x_coor, y_coor, z_coor):
        """
        PDE loss: -div(k * grad(u)) = 0
        Expanded: k * laplacian(u) + grad(k) · grad(u) = 0
        
        Since k is input data (not differentiable), we use:
        k * (u_xx + u_yy + u_zz) = 0 (assuming k is approximately constant locally)
        
        Args:
            k: (B, N) permeability field values
            u: (B, N) pressure field (prediction) - flattened
            x_coor, y_coor, z_coor: (B, N) coordinates with requires_grad=True
        """
        # Compute first derivatives
        u_x = torch.autograd.grad(outputs=u, inputs=x_coor, 
                                  grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        u_y = torch.autograd.grad(outputs=u, inputs=y_coor, 
                                  grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        u_z = torch.autograd.grad(outputs=u, inputs=z_coor, 
                                  grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        
        # Compute second derivatives (Laplacian components)
        u_xx = torch.autograd.grad(outputs=u_x, inputs=x_coor, 
                                   grad_outputs=torch.ones_like(u_x),
                                   create_graph=True, retain_graph=True)[0]
        u_yy = torch.autograd.grad(outputs=u_y, inputs=y_coor, 
                                   grad_outputs=torch.ones_like(u_y),
                                   create_graph=True, retain_graph=True)[0]
        u_zz = torch.autograd.grad(outputs=u_z, inputs=z_coor, 
                                   grad_outputs=torch.ones_like(u_z),
                                   create_graph=True, retain_graph=True)[0]
        
        # Laplacian
        laplacian_u = u_xx + u_yy + u_zz
        
        # PDE residual: k * laplacian(u) should be 0
        # Note: For variable k, the full PDE is -div(k*grad(u)) = 0
        # which expands to -k*lap(u) - grad(k).grad(u) = 0
        # Since k is data, we approximate with just k*lap(u)
        residual = k * laplacian_u
        
        return self.loss_function(residual, torch.zeros_like(residual))
    
    def loss_Neumann(self, u, x_coor, y_coor, z_coor, k, B, sx, sy, sz):
        """
        Neumann BC: k * du/dn = 0 on no-flow boundaries
        Applied at x=0, x=Lx, z=0, z=Lz faces
        """
        # Compute gradients
        u_x = torch.autograd.grad(outputs=u, inputs=x_coor, 
                                  grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        u_z = torch.autograd.grad(outputs=u, inputs=z_coor, 
                                  grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]
        
        # Reshape to 3D grid
        u_x_grid = u_x.view(B, sx, sy, sz)
        u_z_grid = u_z.view(B, sx, sy, sz)
        k_grid = k.view(B, sx, sy, sz)
        
        # X faces (no-flow)
        # x=0: flux = -k * u_x * (-1) = k * u_x should be 0
        flux_x0 = k_grid[:, 0, :, :] * u_x_grid[:, 0, :, :]
        # x=Lx: flux = -k * u_x * (1) = -k * u_x should be 0
        flux_x1 = k_grid[:, -1, :, :] * u_x_grid[:, -1, :, :]
        
        # Z faces (no-flow)
        # z=0: flux = -k * u_z * (-1) = k * u_z should be 0
        flux_z0 = k_grid[:, :, :, 0] * u_z_grid[:, :, :, 0]
        # z=Lz: flux = -k * u_z * (1) = -k * u_z should be 0
        flux_z1 = k_grid[:, :, :, -1] * u_z_grid[:, :, :, -1]
        
        loss = (self.loss_function(flux_x0, torch.zeros_like(flux_x0)) +
                self.loss_function(flux_x1, torch.zeros_like(flux_x1)) +
                self.loss_function(flux_z0, torch.zeros_like(flux_z0)) +
                self.loss_function(flux_z1, torch.zeros_like(flux_z1)))
        
        return loss

    def loss(self, k, u_pred, u_target, x_coor, y_coor, z_coor, sx=50, sy=50, sz=5):
        """
        Main loss function.
        
        Args:
            k: (B, N) permeability field
            u_pred: (B, N) predicted pressure
            u_target: (B, N) target pressure (for BC)
            x_coor, y_coor, z_coor: (B, N) coordinates with requires_grad=True
        """
        B = u_pred.shape[0]
        
        # PDE Loss
        pde_loss = self.loss_PDE(k, u_pred, x_coor, y_coor, z_coor)
        
        # Dirichlet BC on y=0 and y=Ly faces
        u_grid = u_pred.view(B, sx, sy, sz)
        u_target_grid = u_target.view(B, sx, sy, sz)
        
        bc_y0_pred = u_grid[:, :, 0, :]
        bc_y1_pred = u_grid[:, :, -1, :]
        bc_y0_target = u_target_grid[:, :, 0, :]
        bc_y1_target = u_target_grid[:, :, -1, :]
        
        dirichlet_loss = (self.loss_BC_Dirichlet(bc_y0_pred, bc_y0_target) + 
                          self.loss_BC_Dirichlet(bc_y1_pred, bc_y1_target)) / 2
        
        # Neumann BC
        neumann_loss = self.loss_Neumann(u_pred, x_coor, y_coor, z_coor, k, B, sx, sy, sz)
        
        # Weighted sum
        total_loss = 1.0 * pde_loss + 1.0 * neumann_loss + 100.0 * dirichlet_loss
        
        return total_loss, {
            'pde_loss': pde_loss.item(),
            'neumann_loss': neumann_loss.item(),
            'dirichlet_loss': dirichlet_loss.item()
        }


class gradientfree(nn.Module):
    """
    Alias for Darcy3DPhysicsLoss for compatibility.
    """
    def __init__(self, sx=50, sy=50, sz=5):
        super(gradientfree, self).__init__()
        self.physics_loss = Darcy3DPhysicsLoss(sx, sy, sz)
        
    def loss(self, k, u_pred, u_target, x_coor, y_coor, z_coor, sx=50, sy=50, sz=5):
        return self.physics_loss.loss(k, u_pred, u_target, x_coor, y_coor, z_coor, sx, sy, sz)
