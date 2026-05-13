import torch
import torch.nn as nn

class WeakDarcyLoss(nn.Module):
    def __init__(self, weight_energy=1.0, weight_bc=20.0):
        """
        Computes the Variational Energy Loss: 
        L = Integral(0.5 * K * |grad P|^2) + BC_Penalty
        
        This formulation DOES NOT require calculating grad(K), making it 
        stable for heterogeneous permeability.
        """
        super().__init__()
        self.weight_energy = weight_energy
        self.weight_bc = weight_bc

    def get_grad(self, y, x):
        """
        Compute gradient of y w.r.t x using PyTorch Autograd.
        x must have requires_grad=True.
        """
        grad = torch.autograd.grad(
            outputs=y,
            inputs=x,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
            retain_graph=True
        )[0]
        return grad

    def forward(self, K_field, P_pred, coords):
        """
        Args:
            K_field (Tensor): Permeability [Batch, N, 1]
            P_pred (Tensor): Predicted pressure [Batch, N, 1]
            coords (Tensor): Coordinates [Batch, N, 3]. Must have requires_grad=True
        """
        # 1. Compute Pressure Gradient (\nabla P)
        # Returns (dp/dx, dp/dy, dp/dz)
        dP_dx = self.get_grad(P_pred, coords)
        
        # 2. Compute Energy Density (Weak Form)
        # Energy = 0.5 * K * ||\nabla P||^2
        grad_sq = torch.sum(dP_dx**2, dim=-1, keepdim=True)
        energy = 0.5 * K_field * grad_sq
        
        # Mean energy over the domain
        loss_energy = torch.mean(energy)

        # 3. Dirichlet Boundary Conditions
        # Define boundaries (assuming domain is [0,100]x[0,100]x[0,20] based on your grid code)
        x = coords[..., 0]
        y = coords[..., 1]
        eps = 1e-3
        
        # Inlet (x=0) -> Pressure = 1.0
        mask_inlet = (x < (x.min() + eps))
        loss_inlet = torch.mean((P_pred[mask_inlet] - 1.0)**2) if mask_inlet.any() else 0.0

        # Outlet (x=100) -> Pressure = 0.0
        mask_outlet = (x > (x.max() - eps))
        loss_outlet = torch.mean((P_pred[mask_outlet] - 0.0)**2) if mask_outlet.any() else 0.0

        # Note: Neumann (Zero-Flux) BCs are "Natural" in this formulation.
        # Minimizing energy automatically satisfies them on boundaries where P is not fixed.

        loss_bc = loss_inlet + loss_outlet
        total_loss = (self.weight_energy * loss_energy) + (self.weight_bc * loss_bc)

        return total_loss, {'energy_loss': loss_energy.item(), 'bc_loss': float(loss_bc)}