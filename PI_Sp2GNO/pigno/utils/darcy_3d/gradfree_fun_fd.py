"""
Gradient computation using finite differences that are differentiable via autograd.
No interpolation needed - FD operations are differentiable through the computation graph.
"""

import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class gradientfree(nn.Module):
    """
    Physics-informed loss using differentiable finite differences.
    Since FD operations (slicing, subtraction, division) are all differentiable,
    torch.autograd will automatically backpropagate through them.
    """
    def __init__(self, x_f_train, sx=50, sy=50, sz=5):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.sx, self.sy, self.sz = sx, sy, sz
        
        # Physical grid spacing
        self.dx = 100.0 / (sx - 1)  # X: [0, 100]
        self.dy = 100.0 / (sy - 1)  # Y: [0, 100]
        self.dz = 20.0 / (sz - 1)   # Z: [0, 20]
        
        print(f"[Differentiable FD] Grid: {sx}x{sy}x{sz}, dx={self.dx:.4f}, dy={self.dy:.4f}, dz={self.dz:.4f}")
    
    def gradient_x(self, u):
        """du/dx using central differences (one-sided at boundaries)"""
        # u: (B, sx, sy, sz)
        dudx = torch.zeros_like(u)
        dudx[:, 1:-1, :, :] = (u[:, 2:, :, :] - u[:, :-2, :, :]) / (2 * self.dx)
        dudx[:, 0, :, :] = (u[:, 1, :, :] - u[:, 0, :, :]) / self.dx
        dudx[:, -1, :, :] = (u[:, -1, :, :] - u[:, -2, :, :]) / self.dx
        return dudx
    
    def gradient_y(self, u):
        """du/dy"""
        dudy = torch.zeros_like(u)
        dudy[:, :, 1:-1, :] = (u[:, :, 2:, :] - u[:, :, :-2, :]) / (2 * self.dy)
        dudy[:, :, 0, :] = (u[:, :, 1, :] - u[:, :, 0, :]) / self.dy
        dudy[:, :, -1, :] = (u[:, :, -1, :] - u[:, :, -2, :]) / self.dy
        return dudy
    
    def gradient_z(self, u):
        """du/dz"""
        dudz = torch.zeros_like(u)
        dudz[:, :, :, 1:-1] = (u[:, :, :, 2:] - u[:, :, :, :-2]) / (2 * self.dz)
        dudz[:, :, :, 0] = (u[:, :, :, 1] - u[:, :, :, 0]) / self.dz
        dudz[:, :, :, -1] = (u[:, :, :, -1] - u[:, :, :, -2]) / self.dz
        return dudz
    
    def laplacian(self, u):
        """d²u/dx² + d²u/dy² + d²u/dz²"""
        lap = torch.zeros_like(u)
        # Interior points only
        lap[:, 1:-1, :, :] += (u[:, 2:, :, :] - 2*u[:, 1:-1, :, :] + u[:, :-2, :, :]) / (self.dx**2)
        lap[:, :, 1:-1, :] += (u[:, :, 2:, :] - 2*u[:, :, 1:-1, :] + u[:, :, :-2, :]) / (self.dy**2)
        lap[:, :, :, 1:-1] += (u[:, :, :, 2:] - 2*u[:, :, :, 1:-1] + u[:, :, :, :-2]) / (self.dz**2)
        return lap
    
    def loss_PDE(self, k, u):
        """
        PDE: div(k * grad(u)) = k * laplacian(u) + grad(k) · grad(u) = 0
        """
        # Gradients (all differentiable operations)
        u_x = self.gradient_x(u)
        u_y = self.gradient_y(u)
        u_z = self.gradient_z(u)
        
        k_x = self.gradient_x(k)
        k_y = self.gradient_y(k)
        k_z = self.gradient_z(k)
        
        lap_u = self.laplacian(u)
        
        # PDE residual
        residual = k * lap_u + k_x * u_x + k_y * u_y + k_z * u_z
        
        # Only interior points
        interior = residual[:, 1:-1, 1:-1, 1:-1]
        return self.loss_function(interior, torch.zeros_like(interior))
    
    def loss(self, s_xy, u, u_target, x_to_train_f=None, n_index=None, inv_mat=None, sx=50, sy=50, sz=5):
        B = u.shape[0]
        
        u_grid = u.view(B, sx, sy, sz)
        u_target_grid = u_target.view(B, sx, sy, sz)
        k_grid = s_xy.view(B, sx, sy, sz)
        
        # PDE Loss
        pde_loss = self.loss_PDE(k_grid, u_grid)
        
        # Dirichlet BC (Y-faces): p=1 at Y=0, p=0 at Y=100
        dirichlet_loss = (self.loss_function(u_grid[:, :, 0, :], u_target_grid[:, :, 0, :]) +
                         self.loss_function(u_grid[:, :, -1, :], u_target_grid[:, :, -1, :])) / 2
        
        # Neumann BC: dp/dx=0 at X faces, dp/dz=0 at Z faces
        grad_x = self.gradient_x(u_grid)
        grad_z = self.gradient_z(u_grid)
        
        neumann_x = torch.cat([grad_x[:, 0, :, :].reshape(B, -1),
                               grad_x[:, -1, :, :].reshape(B, -1)], dim=1)
        neumann_z = torch.cat([grad_z[:, :, :, 0].reshape(B, -1),
                               grad_z[:, :, :, -1].reshape(B, -1)], dim=1)
        
        neumann_loss = (self.loss_function(neumann_x, torch.zeros_like(neumann_x)) +
                       self.loss_function(neumann_z, torch.zeros_like(neumann_z))) / 2
        
        total_loss = 1.0 * pde_loss + 100.0 * neumann_loss + 100.0 * dirichlet_loss
        
        return total_loss, {
            'pde_loss': pde_loss.item(),
            'neumann_loss': neumann_loss.item(),
            'dirichlet_loss': dirichlet_loss.item()
        }
    
    def neighbour_index(self, X_f_train):
        return torch.zeros([X_f_train.shape[0], 25], dtype=torch.int32).to(device)
    
    def inverse_index(self, X_f_train):
        return torch.zeros([X_f_train.shape[0], 3, 3]).to(device)
