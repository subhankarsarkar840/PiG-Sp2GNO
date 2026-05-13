import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import numpy as np
import matplotlib.pyplot as plt

# --- Set default dtype to float64 for higher numerical stability ---
# Using double precision is a good practice for PINNs to avoid numerical issues.
# torch.set_default_dtype(torch.float64) 
torch.manual_seed(1234)
np.random.seed(1234)

# Set device
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Finite Difference Gradient Filters (Unchanged from your code) ---

# class GradFilter1D(object):
#     def __init__(self, dx, kernel_size=5, device='cpu'):
#         self.dx = dx
#         WEIGHT_5 = torch.tensor([[[1, -8, 0, 8, -1]]], dtype=torch.float,device=device) / 12.
#         self.weight = WEIGHT_5
#         self.padding = _pair(2)
#     def __call__(self, u):
#         u_shape = u.shape; u = u.view(-1, 1, *u_shape[-1:]); u = F.conv1d(F.pad(u, self.padding, mode='circular'), self.weight, stride=1, padding=0, bias=None) / self.dx; return u.view(u_shape)

# class LaplaceFilter1D(object):
#     def __init__(self, dx, kernel_size=5, device='cpu'):
#         self.dx = dx
#         WEIGHT_5 = torch.tensor([[[-1, 16, -30, 16, -1]]],dtype=torch.float, device=device) / 12.
#         self.padding = _pair(2)
#         self.weight = WEIGHT_5
#     def __call__(self, u):
#         u_shape = u.shape; u = u.view(-1, 1, *u_shape[-1:]); u = F.conv1d(F.pad(u, self.padding, mode='circular'), self.weight, stride=1, padding=0, bias=None) / (self.dx**2); return u.view(u_shape)

# class Grad3Filter1D(object):
#     def __init__(self, dx, kernel_size=5, device='cpu'):
#         self.dx = dx
#         WEIGHT_5 = torch.tensor([[[-1, 2, 0, -2, 1]]],dtype=torch.float, device=device) / 2.
#         self.weight = WEIGHT_5
#         self.padding = _pair(2)
#     def __call__(self, u):
#         u_shape = u.shape; u = u.view(-1, 1, *u_shape[-1:]); u = F.conv1d(F.pad(u, self.padding, mode='circular'), self.weight, stride=1, padding=0, bias=None) / (self.dx**3); return u.view(u_shape)

# class FourthOrderFilter1D(object):
#     def __init__(self, dx, kernel_size=5, device='cpu'):
#         self.dx = dx
#         WEIGHT_5 = torch.FloatTensor([[[1, -4, 6, -4, 1]]]).to(device)
#         WEIGHT_7 = torch.tensor([[[-1, 12, -39, 56, -39, 12, -1]]], dtype=torch.float,device=device) / 6.
#         self.padding = _pair(3)
#         self.weight = WEIGHT_7

#         if kernel_size == 5:
#             self.padding = _pair(2)
#             self.weight = WEIGHT_5
        
#         elif kernel_size == 7:
#             self.padding = _pair(3)
#             self.weight = WEIGHT_7

#     def __call__(self, u):
#         u_shape = u.shape; u = u.view(-1, 1, *u_shape[-1:]); u = F.conv1d(F.pad(u, self.padding, mode='circular'), self.weight, stride=1, padding=0, bias=None) / (self.dx**4); return u.view(u_shape)
class FourthOrderFilter1D(object):
    """
    Forth order derivative in 1D, assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization
        kernel_size (int): choices=[5, 7]
    """
    def __init__(self, dx, kernel_size=5, device='cpu'):
        super().__init__()
        self.dx = dx

        # Second order accurate
        WEIGHT_5 = torch.FloatTensor([[[1, -4, 6, -4, 1]]]).to(device)

        # Forth order accurate
        WEIGHT_7 = torch.FloatTensor([[[-1, 12, -39, 56, -39, 12, -1]]]).to(device) / 6.

        if kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5
        
        elif kernel_size == 7:
            self.padding = _pair(3)
            self.weight = WEIGHT_7

    def __call__(self, u):
        """
        Args:
            u (Tensor): (B, C, H)
        Returns:
            div_u: (B, C, H)

        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'), 
            self.weight, stride=1, padding=0, bias=None) / (self.dx**4)
        return u.view(u_shape)

class LaplaceFilter1D(object):
    """
    Second order derivative in 1D, assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization, assumes dx = dy
        kernel_size (int): choices=[3, 5]
    """
    def __init__(self, dx, kernel_size=3, device='cpu'):
        super().__init__()
        self.dx = dx
        # Second order accurate
        WEIGHT_3 = torch.FloatTensor([[[1, -2, 1]]]).to(device)

        # Forth order accurate
        WEIGHT_5 = torch.FloatTensor([[[-1, 16, -30, 16, -1]]]).to(device) / 12.

        if kernel_size == 3:
            self.padding = _pair(1)
            self.weight = WEIGHT_3

        elif kernel_size == 5:
            self.padding = _pair(2)
            self.weight = WEIGHT_5

    def __call__(self, u):
        """
        Args:
            u (Tensor): (B, C, H)
        Returns:
            div_u: (B, C, H)
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'), 
            self.weight, stride=1, padding=0, bias=None) / (self.dx**2)
        return u.view(u_shape)


class GradFilter1D(object):
    """
    1st-order gradient in 1D. Assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization
        kernel_size (int): choices=[3, 5]
    """
    def __init__(self, dx, kernel_size=3, device='cpu'):
        self.dx = dx
        # Central difference (second order accurate)
        WEIGHT_3 = torch.FloatTensor([[[-1, 0, 1]]]).to(device) / 2.

        # Forth order accurate
        WEIGHT_5 = torch.FloatTensor([[[1, -8, 0, 8, -1]]]).to(device) / 12.

        if kernel_size == 3:
            self.weight = WEIGHT_3
            self.padding = _pair(1)
        elif kernel_size == 5:
            self.weight = WEIGHT_5
            self.padding = _pair(2)        

    def __call__(self, u):
        """
        Args:
            u (Tensor): (B, C, H)
        Returns:
            grad_u: (B, C, H)
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'), 
            self.weight, stride=1, padding=0, bias=None) / (self.dx)
        return u.view(u_shape)

# ==========================================================================================
# MODIFIED CLASS: gradientfree
# ==========================================================================================
class gradientfree(nn.Module):
    def __init__(self, x_f_train, nu=0.0025, grad_kernels=[3, 3, 5], device='cpu'):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nu = nu
        self.device = device
        # Ensure x_f_train is sorted for correct dx calculation
        sorted_x, _ = torch.sort(x_f_train, dim=0)
        if not torch.allclose(x_f_train, sorted_x):
            print("Warning: x_f_train is not sorted. dx might be incorrect.")
        
        self.dx = (x_f_train[1, 0] - x_f_train[0, 0]).item()
        
        # Initialize gradient filters
        self.grad1_filter = GradFilter1D(self.dx, kernel_size=grad_kernels[0], device=device)
        self.grad2_filter = LaplaceFilter1D(self.dx, kernel_size=grad_kernels[1], device=device)
        self.grad4_filter = FourthOrderFilter1D(self.dx, kernel_size=grad_kernels[2], device=device)

    def _prepare_input(self, u):
        if u.dim() == 2: u = u.unsqueeze(0)
        return u.permute(0, 2, 1)

    def _prepare_output(self, u_grad, original_dim):
        u_grad = u_grad.permute(0, 2, 1)
        if original_dim == 2: u_grad = u_grad.squeeze(0)
        return u_grad

    def grad1(self, u):
        original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad1_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def grad2(self, u):
        original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad2_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def grad4(self, u, stable=False):
        if stable: return self.grad2(self.grad2(u))
        else: original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad4_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def loss_PDE(self, u_t, u_t1, x_f_train, dt=0.010):
        """
        Calculates the physics-based loss using a Crank-Nicolson time-stepping scheme.
        Args:
            u_t: Solution at time t
            u_t1: Solution at time t+1
            x_f_train: Spatial points (for shape consistency)
            dt: Time step size
        """

        u_t = u_t.to(self.device)
        u_t1 = u_t1.to(self.device)
        x_f_train = x_f_train.to(self.device)


        fluxdx = self.grad1(u_t1)
        udx2 = self.grad2(u_t1)

        fluxdx0 = self.grad1(u_t)
        udx20 = self.grad2(u_t)

        f = u_t1 - u_t  + 0.5*dt*((u_t1*fluxdx + u_t*fluxdx0) - self.nu*(udx2 + udx20))
        
        f_hat = torch.zeros_like(f, device=self.device)
        loss_f = self.loss_function(f, f_hat)
        
        return loss_f
    
    def loss_PDE_corrected(self, u_t, u_t1, x_f_train, dt=0.001):
        """ The corrected PDE loss function, modified to return the residual f. """
        u_t = u_t.view(-1, 1).to(self.device); u_t1 = u_t1.view(-1, 1).to(self.device)
        # Spatial operator L(u) = u*u_x + nu*u_xx = 0.5*(u^2)_x + nu*u_xx
        L_t = -0.5 * self.grad1(u_t**2) + self.nu * self.grad2(u_t)
        L_t1 = -0.5 * self.grad1(u_t1**2) + self.nu * self.grad2(u_t1)
        # Correct Crank-Nicolson formulation for u_t + L(u) = 0
        f = u_t1 - u_t - 0.5 * dt * (L_t1 + L_t)
        f_hat = torch.zeros_like(f, device=self.device)
        loss_f = self.loss_function(f, f_hat)
        return loss_f

    def loss_IC(self, u_pred_ic, u_true_ic):
        """
        Calculates the loss on the Initial Condition (at t=0).
        This is your primary data loss term.
        Args:
            u_pred_ic: The model's prediction of the solution at t=0.
            u_true_ic: The ground truth solution at t=0.
        """
        return self.loss_function(u_pred_ic, u_true_ic)

    def loss(self, u_pred_ic, u_true_ic, u_t, x_f_train, u_t1, time_step,lambda_ic=5, lambda_pde=1.0):
        """
        Calculates the total, weighted loss function.
        
        Args:
            u_pred_ic: Prediction at the initial condition (t=0).
            u_true_ic: Ground truth at the initial condition (t=0).
            u_t: Prediction at time t for PDE residual calculation.
            u_t1: Prediction at time t+1 for PDE residual calculation.
            x_f_train: Spatial collocation points.
            lambda_ic (float): Weight for the initial condition loss.
            lambda_pde (float): Weight for the PDE residual loss.
        """
        # Calculate the individual loss components
        loss_ic = self.loss_IC(u_pred_ic, u_true_ic)
        loss_f = self.loss_PDE(u_t, u_t1, x_f_train)
        
        # Apply the weights
        # if time_step ==0:
        #     total_loss = (lambda_pde * loss_f)  + (lambda_ic * loss_ic) 
        # else:
        #     total_loss = (lambda_pde * loss_f)
        total_loss = (lambda_pde * loss_f)  #+ (lambda_ic * loss_ic) 
        
        # Return total loss and individual components for monitoring
        return total_loss #, loss_ic, loss_f

# ==========================================================================================
# --- Example Usage (Demonstration of the new loss function) ---
# ==========================================================================================
# --- Example Usage (Demonstration) ---
if __name__ == '__main__':
    num_points = 97
    L = 22 * torch.pi
    device = 'cpu'
    x_f_train = torch.linspace(-L/2, L/2, num_points + 1, device=device)[:-1].view(-1, 1)

    # Use high-order accurate kernels
    model_fd = gradientfree(x_f_train, nu=1.0, grad_kernels=[5, 5, 5, 7], device=device)
    print(f"Using device: {device}")
    print(f"Using dtype: {torch.get_default_dtype()}")
    print(f"Spatial discretization (dx): {model_fd.dx:.5f}")

    # Create a dummy scalar field u = sin(2x)
    k = 2 # Wavenumber
    dummy_u = torch.sin(k * x_f_train)

    # --- MODIFICATION 3: Use the new stable derivative calculations ---
    grad1_u = model_fd.grad1(dummy_u)
    grad2_u = model_fd.grad2(dummy_u)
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
    # plt.plot(x_np, grad3_u.cpu().numpy(), label="Computed u_xxx")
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