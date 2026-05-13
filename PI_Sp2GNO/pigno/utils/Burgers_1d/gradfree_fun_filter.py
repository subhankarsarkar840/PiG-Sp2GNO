import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import numpy as np
import matplotlib.pyplot as plt

# Set default dtype to float32 and seed for reproducibility
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Finite Difference Gradient Filters ---

class GradFilter1D(object):
    """
    1st-order gradient in 1D. Assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization
        kernel_size (int): choices=[3, 5]
        device (str): PyTorch device
    """
    def __init__(self, dx, kernel_size=3, device='cpu'):
        self.dx = dx
        # Central difference (second order accurate)
        WEIGHT_3 = torch.FloatTensor([[[-1, 0, 1]]]).to(device) / 2.
        # Fourth order accurate
        WEIGHT_5 = torch.FloatTensor([[[1, -8, 0, 8, -1]]]).to(device) / 12.

        if kernel_size == 3:
            self.weight = WEIGHT_3
            self.padding = _pair(1)
        elif kernel_size == 5:
            self.weight = WEIGHT_5
            self.padding = _pair(2)
        else:
            raise ValueError("kernel_size must be 3 or 5")

    def __call__(self, u):
        """
        Args:
            u (Tensor): shape (B, C, H)
        Returns:
            grad_u (Tensor): shape (B, C, H)
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / self.dx
        return u.view(u_shape)

class LaplaceFilter1D(object):
    """
    Second order derivative in 1D, assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization
        kernel_size (int): choices=[3, 5]
        device (str): PyTorch device
    """
    def __init__(self, dx, kernel_size=3, device='cpu'):
        self.dx = dx
        # Second order accurate
        WEIGHT_3 = torch.FloatTensor([[[1, -2, 1]]]).to(device)
        # Fourth order accurate
        WEIGHT_5 = torch.FloatTensor([[[-1, 16, -30, 16, -1]]]).to(device) / 12.

        if kernel_size == 3:
            self.padding = _pair(1)
            self.weight = WEIGHT_3
        elif kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5
        else:
            raise ValueError("kernel_size must be 3 or 5")

    def __call__(self, u):
        """
        Args:
            u (Tensor): shape (B, C, H)
        Returns:
            div_u (Tensor): shape (B, C, H)
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / (self.dx**2)
        return u.view(u_shape)

class FourthOrderFilter1D(object):
    """
    Fourth order derivative in 1D, assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization
        kernel_size (int): choices=[5, 7]
        device (str): PyTorch device
    """
    def __init__(self, dx, kernel_size=5, device='cpu'):
        self.dx = dx
        # Second order accurate
        WEIGHT_5 = torch.FloatTensor([[[1, -4, 6, -4, 1]]]).to(device)
        # Fourth order accurate
        WEIGHT_7 = torch.FloatTensor([[[-1, 12, -39, 56, -39, 12, -1]]]).to(device) / 6.

        if kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5
        elif kernel_size == 7:
            self.padding = _pair(3)
            self.weight = WEIGHT_7
        else:
            raise ValueError("kernel_size must be 5 or 7")

    def __call__(self, u):
        """
        Args:
            u (Tensor): shape (B, C, H)
        Returns:
            div_u (Tensor): shape (B, C, H)
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / (self.dx**4)
        return u.view(u_shape)

class FiniteDifferenceGradient(nn.Module):
    """
    This class defines gradient functions for 1D problems using finite differences.
    """
    def __init__(self, x_f_train, nu=1.0, grad_kernels=[5, 5, 7], device='cpu'):
        super(FiniteDifferenceGradient, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nu = nu

        # Ensure x_f_train is sorted for correct dx calculation
        sorted_x, _ = torch.sort(x_f_train, dim=0)
        if not torch.allclose(x_f_train, sorted_x):
            print("Warning: x_f_train is not sorted. dx might be incorrect.")
            
        # Calculate spatial discretization dx
        self.dx = (x_f_train[1, 0] - x_f_train[0, 0]).item()
        
        # Initialize gradient filters
        self.grad1_filter = GradFilter1D(self.dx, kernel_size=grad_kernels[0], device=device)
        self.grad2_filter = LaplaceFilter1D(self.dx, kernel_size=grad_kernels[1], device=device)
        self.grad4_filter = FourthOrderFilter1D(self.dx, kernel_size=grad_kernels[2], device=device)

    def _prepare_input(self, u):
        """Prepares tensor for convolutional filters."""
        # Add batch dimension if not present, e.g., (N, 1) -> (1, N, 1)
        if u.dim() == 2:
            u = u.unsqueeze(0)
        # Permute from (B, N, C) to (B, C, N) for conv1d
        return u.permute(0, 2, 1)

    def _prepare_output(self, u_grad, original_dim):
        """Restores tensor to original shape convention."""
        # Permute back from (B, C, N) to (B, N, C)
        u_grad = u_grad.permute(0, 2, 1)
        # Squeeze batch dimension if input didn't have it
        if original_dim == 2:
            u_grad = u_grad.squeeze(0)
        return u_grad

    def grad1(self, u):
        """Calculates the 1st derivative."""
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad1_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)

    def grad2(self, u):
        """Calculates the 2nd derivative."""
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad2_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)

    def grad4(self, u):
        """Calculates the 4th derivative."""
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad4_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)

    def loss_PDE(self, ut, x_to_train_f, ut1):
        """
        Calculates the PDE loss for a Kuramoto-Sivashinsky-like equation.
        PDE: u_t + 0.5 * (u^2)_x + u_xx + nu * u_xxxx = 0
        Time discretization: f = (u(t+dt) - u(t))/dt - 0.5 * (L(u(t+dt)) + L(u(t)))
        Letting f = 0, we get: u(t+dt) - u(t) - 0.5 * dt * (L(u(t+dt)) + L(u(t))) = 0
        where L(u) = - (0.5 * (u^2)_x + u_xx + nu * u_xxxx)
        
        The code implements:
        f = ut1 - ut + 0.5 * dt * (L_ut + L_ut1)
        where L(u) = 0.5 * (u^2)_x + u_xx + nu * u_xxxx
        """
        # Ensure ut and ut1 are of shape (num_points, 1)
        ut = ut.view(-1, 1)
        ut1 = ut1.view(-1, 1)
        
        # Calculate spatial operator L(u) at time t
        flux_term_t = self.grad1(ut**2)
        udx2_t = self.grad2(ut)
        udx4_t = self.grad4(ut)
        L_ut = 0.5 * flux_term_t + udx2_t + self.nu * udx4_t
        
        # Calculate spatial operator L(u) at time t+1
        flux_term_t1 = self.grad1(ut1**2)
        udx2_t1 = self.grad2(ut1)
        udx4_t1 = self.grad4(ut1)
        L_ut1 = 0.5 * flux_term_t1 + udx2_t1 + self.nu * udx4_t1
        
        # Time step (assumed)
        dt = 0.1
        
        # Crank-Nicolson formulation for the PDE residual
        f = ut1 - ut + 0.5 * dt * (L_ut + L_ut1)
        
        f_hat = torch.zeros(x_to_train_f.shape[0], 1).to(device)
        loss_f = self.loss_function(f, f_hat)
        
        return loss_f

    def loss_BC(self, up, usol):
        """Calculates the boundary condition loss."""
        loss_u = self.loss_function(up, usol)
        return loss_u

    def loss(self, up, usol, ut, x_to_train_f, ut1):
        """Calculates the total loss."""
        loss_u = self.loss_BC(up, usol)
        loss_f = self.loss_PDE(ut, x_to_train_f, ut1)
        
        loss_val = loss_u + loss_f
        
        return loss_val


# --- Example Usage (Demonstration) ---
if __name__ == '__main__':
    # Generate 1D training points on a periodic domain [0, 2*pi]
    num_points = 500
    L = 2 * torch.pi
    x_f_train = torch.linspace(0, L, num_points + 1)[:-1].view(-1, 1).to(device) # Exclude endpoint for periodicity

    # Initialize the model with finite difference gradients
    # Using higher-order accurate kernels for better results
    model_fd = FiniteDifferenceGradient(x_f_train, nu=1.0, grad_kernels=[5, 5, 7], device=device)
    print(f"Using device: {device}")
    print(f"Spatial discretization (dx): {model_fd.dx:.5f}")

    # --- Test the gradient functions ---
    # Create a dummy scalar field u = sin(2x)
    k = 2 # Wavenumber
    dummy_u = torch.sin(k * x_f_train)

    # Calculate gradients using the finite difference model
    grad1_u = model_fd.grad1(dummy_u)
    grad2_u = model_fd.grad2(dummy_u)
    # Re-use grad2 for third derivative: d3/dx3 = d2/dx2(d/dx)
    grad3_u = model_fd.grad2(grad1_u)
    grad4_u = model_fd.grad4(dummy_u)
    
    # Calculate analytical derivatives for comparison
    analytical_grad1 = k * torch.cos(k * x_f_train)
    analytical_grad2 = -(k**2) * torch.sin(k * x_f_train)
    analytical_grad3 = -(k**3) * torch.cos(k * x_f_train)
    analytical_grad4 = (k**4) * torch.sin(k * x_f_train)

    print("\n--- Gradient Calculation Test ---")
    print("Shape of original u:", dummy_u.shape)
    print("Shape of 1st computed gradient:", grad1_u.shape)
    print("Shape of 2nd computed gradient:", grad2_u.shape)
    print("Shape of 4th computed gradient:", grad4_u.shape)

    # --- Plot the function and its derivatives ---
    plt.figure(figsize=(14, 12))
    x_np = x_f_train.cpu().numpy()

    plt.subplot(5, 1, 1)
    plt.plot(x_np, dummy_u.cpu().numpy(), label=f'u = sin({k}x)')
    plt.title('Function and its Derivatives using Finite Differences')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(x_np, grad1_u.cpu().numpy(), label="Computed u_x")
    plt.plot(x_np, analytical_grad1.cpu().numpy(), label=f"Analytical u_x = {k}cos({k}x)", linestyle='--')
    plt.ylabel("u_x")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(x_np, grad2_u.cpu().numpy(), label="Computed u_xx")
    plt.plot(x_np, analytical_grad2.cpu().numpy(), label=f"Analytical u_xx = -{k**2}sin({k}x)", linestyle='--')
    plt.ylabel("u_xx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(x_np, grad3_u.cpu().numpy(), label="Computed u_xxx")
    plt.plot(x_np, analytical_grad3.cpu().numpy(), label=f"Analytical u_xxx = -{k**3}cos({k}x)", linestyle='--')
    plt.ylabel("u_xxx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(x_np, grad4_u.cpu().numpy(), label="Computed u_xxxx")
    plt.plot(x_np, analytical_grad4.cpu().numpy(), label=f"Analytical u_xxxx = {k**4}sin({k}x)", linestyle='--')
    plt.ylabel("u_xxxx")
    plt.xlabel("x")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('function_and_gradients_FD.png')
    plt.close()
    print("\nSaved plot of function and its gradients to 'function_and_gradients_FD.png'")


    # --- Test the loss functions ---
    # Dummy values for loss calculation (replace with actual model outputs in a PINN setup)
    num_boundary_points = 2
    x_boundary = torch.tensor([x_f_train[0], x_f_train[-1]], device=device)
    dummy_up_pred = torch.randn(num_boundary_points, 1, device=device) # Model prediction at boundary
    dummy_usol_true = torch.zeros(num_boundary_points, 1, device=device) # True solution at boundary

    # For PDE loss, ut and ut1 are fields over x_f_train
    dummy_ut_field = torch.sin(x_f_train)
    dummy_ut1_field = torch.sin(x_f_train) * 1.1 # A slightly different field for t1

    # Test full loss function
    loss_val = model_fd.loss(dummy_up_pred, dummy_usol_true, dummy_ut_field, x_f_train, dummy_ut1_field)
    print(f"\n--- Loss Calculation Test ---")
    print(f"Computed total loss: {loss_val.item():.6f}")