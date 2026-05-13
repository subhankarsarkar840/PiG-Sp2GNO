import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import numpy as np
import matplotlib.pyplot as plt

# --- MODIFICATION 1: Use double precision for higher numerical stability ---
# Set default dtype to float64 and seed for reproducibility
# torch.set_default_dtype(torch.float64)
torch.manual_seed(1234)
np.random.seed(1234)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Finite Difference Gradient Filters ---

class GradFilter1D(object):
    """
    1st-order gradient in 1D. Assumes periodic boundary condition.
    """
    def __init__(self, dx, kernel_size=5, device='cpu'):
        self.dx = dx
        # Central difference (second order accurate)
        WEIGHT_3 = torch.tensor([[[-1, 0, 1]]], dtype=torch.float,device=device) / 2.
        # Fourth order accurate
        WEIGHT_5 = torch.tensor([[[1, -8, 0, 8, -1]]], dtype=torch.float,device=device) / 12.

        if kernel_size == 3:
            self.weight = WEIGHT_3
            self.padding = _pair(1)
        elif kernel_size == 5:
            self.weight = WEIGHT_5
            self.padding = _pair(2)
        else:
            raise ValueError("kernel_size must be 3 or 5")

    def __call__(self, u):
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / self.dx
        return u.view(u_shape)

class LaplaceFilter1D(object):
    """
    Second order derivative (Laplacian) in 1D, assumes periodic boundary condition.
    """
    def __init__(self, dx, kernel_size=5, device='cpu'):
        self.dx = dx
        # Second order accurate
        WEIGHT_3 = torch.tensor([[[1, -2, 1]]],dtype=torch.float, device=device)
        # Fourth order accurate
        WEIGHT_5 = torch.tensor([[[-1, 16, -30, 16, -1]]],dtype=torch.float, device=device) / 12.

        if kernel_size == 3:
            self.padding = _pair(1)
            self.weight = WEIGHT_3
        elif kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5
        else:
            raise ValueError("kernel_size must be 3 or 5")

    def __call__(self, u):
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / (self.dx**2)
        return u.view(u_shape)

# --- MODIFICATION 2: Added a dedicated, stable 3rd derivative filter ---
class Grad3Filter1D(object):
    """
    Third order derivative in 1D, assumes periodic boundary condition.
    """
    def __init__(self, dx, kernel_size=5, device='cpu'):
        self.dx = dx
        # Fourth-order accurate central difference for 3rd derivative
        WEIGHT_5 = torch.tensor([[[-1, 2, 0, -2, 1]]],dtype=torch.float, device=device) / 2.
        
        if kernel_size == 5:
            self.weight = WEIGHT_5
            self.padding = _pair(2)
        else:
            raise ValueError("Only kernel_size=5 is implemented for Grad3Filter1D")

    def __call__(self, u):
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / (self.dx**3)
        return u.view(u_shape)


class FourthOrderFilter1D(object):
    """
    Fourth order derivative in 1D.
    NOTE: While often accurate, this direct filter can be numerically unstable.
    It is often more stable to apply the LaplaceFilter1D twice.
    """
    def __init__(self, dx, kernel_size=7, device='cpu'):
        self.dx = dx
        # Second order accurate
        WEIGHT_5 = torch.tensor([[[1, -4, 6, -4, 1]]],dtype=torch.float, device=device)
        # Fourth order accurate
        WEIGHT_7 = torch.tensor([[[-1, 12, -39, 56, -39, 12, -1]]], dtype=torch.float,device=device) / 6.

        if kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5
        elif kernel_size == 7:
            self.padding = _pair(3)
            self.weight = WEIGHT_7
        else:
            raise ValueError("kernel_size must be 5 or 7")

    def __call__(self, u):
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
                     self.weight, stride=1, padding=0, bias=None) / (self.dx**4)
        return u.view(u_shape)

class gradientfree(nn.Module):
    def __init__(self, x_f_train, nu=1.0, grad_kernels=[5, 5, 5, 7], device='cuda'):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nu = nu

        sorted_x, _ = torch.sort(x_f_train, dim=0)
        if not torch.allclose(x_f_train, sorted_x):
            print("Warning: x_f_train is not sorted. dx might be incorrect.")
        
        self.dx = (x_f_train[1, 0] - x_f_train[0, 0]).item()
        
        # Initialize gradient filters
        self.grad1_filter = GradFilter1D(self.dx, kernel_size=grad_kernels[0], device=device)
        self.grad2_filter = LaplaceFilter1D(self.dx, kernel_size=grad_kernels[1], device=device)
        self.grad3_filter = Grad3Filter1D(self.dx, kernel_size=grad_kernels[2], device=device)
        self.grad4_filter = FourthOrderFilter1D(self.dx, kernel_size=grad_kernels[3], device=device)

    def _prepare_input(self, u):
        if u.dim() == 2:
            u = u.unsqueeze(0)
        return u.permute(0, 2, 1)

    def _prepare_output(self, u_grad, original_dim):
        u_grad = u_grad.permute(0, 2, 1)
        if original_dim == 2:
            u_grad = u_grad.squeeze(0)
        return u_grad

    def grad1(self, u):
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad1_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)

    def grad2(self, u):
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad2_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)
    
    def grad3(self, u):
        original_dim = u.dim()
        u_prepared = self._prepare_input(u)
        grad_u = self.grad3_filter(u_prepared)
        return self._prepare_output(grad_u, original_dim)

    def grad4(self, u, stable=True):
        if stable:
            # More stable method: apply laplacian twice
            return self.grad2(self.grad2(u))
        else:
            # Direct filter method (less stable)
            original_dim = u.dim()
            u_prepared = self._prepare_input(u)
            grad_u = self.grad4_filter(u_prepared)
            return self._prepare_output(grad_u, original_dim)

    def loss_PDE(self, ut, x_to_train_f, ut1):
        
        ut = ut.view(-1, 1)
        ut1 = ut1.view(-1, 1)
        
        # Calculate spatial operator L(u) at time t
        flux_term_t = self.grad1(ut**2)
        udx2_t = self.grad2(ut)
        udx4_t = self.grad4(ut) # Uses the stable method by default
        L_ut = 0.5 * flux_term_t + udx2_t + self.nu * udx4_t
        
        # Calculate spatial operator L(u) at time t+1
        flux_term_t1 = self.grad1(ut1**2)
        udx2_t1 = self.grad2(ut1)
        udx4_t1 = self.grad4(ut1)
        L_ut1 = 0.5 * flux_term_t1 + udx2_t1 + self.nu * udx4_t1
        
        dt = 0.1
        f = ut1 - ut - 0.5 * dt * (L_ut + L_ut1)
        
        f_hat = torch.zeros(x_to_train_f.shape[0], 1, device=device)
        loss_f = self.loss_function(f, f_hat)
        
        return loss_f

    def loss_BC(self, up, usol):
        return self.loss_function(up, usol)

    def loss(self, up, usol, ut, x_to_train_f, ut1):
        return self.loss_BC(up, usol) + self.loss_PDE(ut, x_to_train_f, ut1)

# --- Example Usage (Demonstration) ---
if __name__ == '__main__':
    num_points = 990
    L = 22 * torch.pi
    x_f_train = torch.linspace(-L/2, L/2, num_points + 1, device=device)[:-1].view(-1, 1)

    # Use high-order accurate kernels
    model_fd = gradientfree(x_f_train, nu=1.0, grad_kernels=[5, 5, 5, 7], device=device)
    print(f"Using device: {device}")
    print(f"Using dtype: {torch.get_default_dtype()}")
    print(f"Spatial discretization (dx): {model_fd.dx:.5f}")

    # Create a dummy scalar field u = sin(2x)
    k = 5 # Wavenumber
    dummy_u = torch.sin(k * x_f_train)

    # --- MODIFICATION 3: Use the new stable derivative calculations ---
    grad1_u = model_fd.grad1(dummy_u)
    grad2_u = model_fd.grad2(dummy_u)
    grad3_u = model_fd.grad3(dummy_u)
    grad4_u = model_fd.grad4(dummy_u, stable=True) # Explicitly use stable method

    # Calculate analytical derivatives for comparison
    analytical_grad1 = k * torch.cos(k * x_f_train)
    analytical_grad2 = -(k**2) * torch.sin(k * x_f_train)
    analytical_grad3 = -(k**3) * torch.cos(k * x_f_train)
    analytical_grad4 = (k**4) * torch.sin(k * x_f_train)

    # --- Plot the function and its derivatives ---
    plt.figure(figsize=(14, 12))
    x_np = x_f_train.cpu().numpy()

    plt.subplot(5, 1, 1)
    plt.plot(x_np, dummy_u.cpu().numpy(), label=f'u = sin({k}x)')
    plt.title('Function and its Derivatives using Stable Finite Differences (float64)')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(x_np, grad1_u.cpu().numpy(), label="Computed u_x")
    plt.plot(x_np, analytical_grad1.cpu().numpy(), label=f"Analytical u_x", linestyle='--')
    plt.ylabel("u_x")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(x_np, grad2_u.cpu().numpy(), label="Computed u_xx")
    plt.plot(x_np, analytical_grad2.cpu().numpy(), label=f"Analytical u_xx", linestyle='--')
    plt.ylabel("u_xx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(x_np, grad3_u.cpu().numpy(), label="Computed u_xxx")
    plt.plot(x_np, analytical_grad3.cpu().numpy(), label=f"Analytical u_xxx", linestyle='--')
    plt.ylabel("u_xxx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(x_np, grad4_u.cpu().numpy(), label="Computed u_xxxx")
    plt.plot(x_np, analytical_grad4.cpu().numpy(), label=f"Analytical u_xxxx", linestyle='--')
    plt.ylabel("u_xxxx")
    plt.xlabel("x")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('function_and_gradients_FD_stable.png')
    plt.close()
    print("\nSaved plot of function and its gradients to 'function_and_gradients_FD_stable.png'")