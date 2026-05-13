"""
This code defines gradient functions for 1D problems
"""

import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.

# from scipy.stats import qmc
import numpy as np
import time
# Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.nn.modules.utils import _pair, _quadruple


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

class gradientfree(nn.Module):
    def __init__(self, x_f_train, device='cuda:0'):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 3
          # Number of neighbors (should be odd for symmetric left/right neighbors)
        self.radius = 2.90 # Radius for visualization, not used in neighbor computation anymore
        self.nu = 1.0 # A parameter, likely for a PDE
        self.device = device
        self.pos = x_f_train
        # Determine the domain length for periodic BCs.
        if x_f_train.shape[0] > 1:
            self.domain_length = (x_f_train[-1] - x_f_train[0]).item() + (x_f_train[1] - x_f_train[0]).item()

        # This line now calls the modified neighbor finding function
        self.n_index = self.compute_neighbour_index(x_f_train)
        
        self.inv_scalar_denom = self.compute_inverse_denominator(x_f_train, self.n_index)
        self.dx_times_inv_denom = self.compute_dx_times_inv_denom(x_f_train)
        self.dx = (x_f_train[1, 0] - x_f_train[0, 0]).item()
        self.grad1_filter = GradFilter1D(self.dx, kernel_size=3, device=device)
        self.grad2_filter = LaplaceFilter1D(self.dx, kernel_size=3, device=device)
        self.grad4_filter = FourthOrderFilter1D(self.dx, kernel_size=5, device=device)
        self.dtype = torch.float # Ensure dtype is defined

        plot_neighbors_1D(x_f_train.cpu(), self.n_index.cpu(), self.radius, i=20)


    def compute_neighbour_index(self, X_f_train):
        """
        Computes neighbor indices based on position (left/right) for a 1D periodic domain.
        This method assumes X_f_train is a sorted 1D array of points.
        
        The output format for each point is:
        [self_index, left_neighbor_1, left_neighbor_2, ..., right_neighbor_1, right_neighbor_2, ...]
        """
        num_points = X_f_train.size(0)
        nr = self.nr

        if nr % 2 == 0:
            print("Warning: self.nr is even. The number of left and right neighbors will be asymmetric.")

        # Number of neighbors on each side.
        num_left_neighbors = (nr - 1) // 2
        num_right_neighbors = nr - 1 - num_left_neighbors

        # Create a tensor of indices [0, 1, 2, ..., N-1]
        indices = torch.arange(num_points, device=X_f_train.device)

        # Initialize the final neighbor indices tensor
        neighbor_indices = torch.zeros((num_points, nr), dtype=torch.long, device=X_f_train.device)

        # --- Fill the columns based on the requested format ---

        # Column 0: The index of the point itself
        neighbor_indices[:, 0] = indices
        
        current_col = 1
        
        # Columns for left neighbors
        for i in range(1, num_left_neighbors + 1):
            # The i-th neighbor to the left of each point, with periodic wrap-around
            left_indices = (indices - i) % num_points
            neighbor_indices[:, current_col] = left_indices
            current_col += 1
            
        # Columns for right neighbors
        for i in range(1, num_right_neighbors + 1):
            # The i-th neighbor to the right of each point, with periodic wrap-around
            right_indices = (indices + i) % num_points
            neighbor_indices[:, current_col] = right_indices
            current_col += 1

        return neighbor_indices

    def compute_inverse_denominator(self, X_f_train, neighbor_indices):
        # This function does not need to be changed. It will work correctly with the new n_index.
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]
        x_ngr = torch.gather(X_f_train.unsqueeze(1).expand(-1, nr, -1),
                             dim=0,
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1]))
        diff = x_ngr - X_f_train.unsqueeze(1)
        domain_length_tensor = torch.tensor(self.domain_length, device=X_f_train.device)
        dx = torch.where(diff > domain_length_tensor / 2, diff - domain_length_tensor, diff)
        dx = torch.where(dx < -domain_length_tensor / 2, dx + domain_length_tensor, dx)
        dx_squared = dx.pow(2)
        denominator_sum = dx_squared.sum(dim=1)
        inv_denom = 1.0 / (denominator_sum + 1e-6)
        inv_denom_expanded = inv_denom.unsqueeze(1).repeat(1, nr, 1)
        return inv_denom_expanded

    def compute_dx_times_inv_denom(self, xx):
        # This function does not need to be changed. It will work correctly with the new n_index.
        n_index = self.n_index
        nr = n_index.shape[1]
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, nr, -1),
                             dim=0,
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1]))
        diff = x_ngr - xx.unsqueeze(1)
        domain_length_tensor = torch.tensor(self.domain_length, device=xx.device)
        dx = torch.where(diff > domain_length_tensor / 2, diff - domain_length_tensor, diff)
        dx = torch.where(dx < -domain_length_tensor / 2, dx + domain_length_tensor, dx)
        dx_inv_denom = dx * self.inv_scalar_denom
        return dx_inv_denom
    
    # ... (the rest of the class methods like grad1, loss_PDE, etc., remain unchanged) ...
    def _prepare_input(self, u):
        if u.dim() == 2: u = u.unsqueeze(0)
        return u.permute(0, 2, 1)

    def _prepare_output(self, u_grad, original_dim):
        u_grad = u_grad.permute(0, 2, 1)
        if original_dim == 2: u_grad = u_grad.squeeze(0)
        return u_grad

    def grad1_fd(self, u):
        original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad1_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def grad2_fd(self, u):
        original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad2_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def grad4_fd(self, u, stable=False):
        if stable: return self.grad2(self.grad2(u))
        else: original_dim = u.dim(); u_prepared = self._prepare_input(u); grad_u = self.grad4_filter(u_prepared); return self._prepare_output(grad_u, original_dim)

    def grad1(self, scalar_field_reshaped):
        batch_size, num_points, _ = scalar_field_reshaped.shape
        nr = self.n_index.shape[1]
        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1)
        batch_indices = torch.arange(batch_size, device=scalar_field_reshaped.device).view(-1, 1, 1).expand(-1, num_points, nr)
        U_ngr = scalar_field_reshaped[batch_indices, expanded_n_index, :]
        U_d = U_ngr - scalar_field_reshaped.unsqueeze(2)
        dx_times_inv_denom_expanded = self.dx_times_inv_denom.unsqueeze(0).expand(batch_size, -1, -1, -1)
        grad = (U_d * dx_times_inv_denom_expanded).sum(dim=2)
        return grad

    def loss_PDE_fd(self, ut, x_f_train, ut1, dt):
        u_t = ut.to(self.device)
        u_t1 = ut1.to(self.device)
        x_f_train = x_f_train.to(self.device)
        fluxdx = self.grad1_fd(ut**2)
        udx2 = self.grad2_fd(ut)
        udx4 = self.grad4_fd(ut)
        fluxdx0 = self.grad1_fd(ut1**2)
        udx20 = self.grad2_fd(ut1)
        udx40 = self.grad4_fd(ut1)
        f = ut1-ut - 0.5*dt*((0.5*fluxdx + udx2 + self.nu *udx4) + (0.5*fluxdx0 + udx20 + self.nu *udx40))
        f_hat = torch.zeros_like(f, device=self.device)
        loss_f = self.loss_function(f, f_hat)
        return loss_f
    
    def loss_PDE(self, ut, x_to_train_f, ut1, dt):
        flux_term_t = self.grad1(ut**2)
        flux_term_t1 = self.grad1(ut1**2)
        udx2_t = self.grad1(self.grad1(ut))
        udx2_t1 = self.grad1(self.grad1(ut1))
        udx4_t = self.grad1(self.grad1(udx2_t))
        udx4_t1 = self.grad1(self.grad1(udx2_t1))
        L_ut = 0.5 * flux_term_t + udx2_t + self.nu * udx4_t
        L_ut1 = 0.5 * flux_term_t1 + udx2_t1 + self.nu * udx4_t1
        f = ut1 - ut + 0.5 * dt * (L_ut + L_ut1)
        f_hat = torch.zeros_like(f, device=self.device)
        loss_f = self.loss_function(f, f_hat)
        return loss_f

    def loss_BC(self, up, usol):
        loss_u = self.loss_function(up, usol)
        return loss_u

    def loss(self, ut, x_to_train_f, ut1, dt):
        # loss_f_fd = self.loss_PDE_fd(ut, x_to_train_f, ut1, dt)
        loss_f = self.loss_PDE(ut, x_to_train_f, ut1, dt)
        loss_val = loss_f
        return loss_val
    

    def plot_1d_function(self, function_array, plot_name):
        """
        self.plot_1d_function(ut[0].detach().cpu(), 'plot_ut.png')
        self.plot_1d_function(flux_term_t[0].detach().cpu(), 'plot_flux.png')
        self.plot_1d_function(udx2_t[0].detach().cpu(), 'plot_udx2.png')
        self.plot_1d_function(udx4_t[0].detach().cpu(), 'plot_udx4.png')


        self.plot_1d_function(ut1[0].detach().cpu(), 'plot_ut1.png')
        """
        import matplotlib.pyplot as plt
        plt.plot(self.pos.detach().cpu(), function_array)
        plt.savefig(plot_name)
        plt.show()
        plt.close()



def plot_neighbors_1D(X_f_train, neighbor_indices, radius, i= 0):
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.scatter(X_f_train[:, 0], torch.zeros_like(X_f_train[:, 0]), label='Training points', alpha=0.7, s=2, color='gray')

    # for i in range(min(num_points_to_plot, X_f_train.shape[0])):

    x_central = X_f_train[i, 0]
    neighbors_1D = X_f_train[neighbor_indices[i], 0]
    
    # Plot central point
    ax.plot(x_central, 0, 'ro', markersize=4, label=f'Central point {i}' if i == 0 else "")
    
    # Plot neighbors with a line to the central point
    for neighbor in neighbors_1D:
        # ax.plot([x_central, neighbor], [0, 0], 'b-', alpha=0.3)
        ax.plot(neighbor, 0, 'go', markersize=2, label=f'Neighbors' if i == 0 and neighbor == neighbors_1D[0] else "") # Plot neighbor points
        
    # Draw the radius circle (or rather, interval in 1D)
    ax.hlines(0, x_central - radius, x_central + radius, color='purple', linestyle='--', alpha=0.5, label=f'Radius {radius} around point {i}' if i == 0 else "")

    ax.set_title(f'Neighbors in 1D with radius {radius}')
    ax.set_xlabel('x-coordinate')
    ax.set_yticks([]) # Hide y-axis ticks for 1D visualization
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('neighbors_1D_new_algo_KS_PBC.png') # Changed filename
    plt.close()



# Example Usage (Demonstration)
if __name__ == '__main__':
    # Generate some 1D training points
    num_points = 96
    # For better visualization of derivatives, especially higher-order ones,
    # a domain like [-1, 1] or [0, 2*pi] might show more features of sin/cos.
    # Using [0, 2*pi] for x_f_train to correctly test periodic BCs.
    # The domain length will be 2*pi.
    domain_min = 0.0
    domain_max = 2.0 * torch.pi
    x_f_train = torch.linspace(domain_min, domain_max, num_points + 1)[:-1].view(-1, 1).to(device) # Exclude last point to avoid duplication in periodic domain

    # Initialize the gradientfree1D model
    # Pass the actual domain length explicitly for robustness.
    # If using linspace(0, L, N+1)[:-1], then the length is L.
    model_1d = gradientfree(x_f_train) # domain_length is now computed within __init__

    print("Shape of x_f_train:", x_f_train.shape)
    print("Shape of neighbor_indices:", model_1d.n_index.shape)
    print("Shape of inverse_denominator:", model_1d.inv_scalar_denom.shape)
    print("Shape of dx_times_inv_denom:", model_1d.dx_times_inv_denom.shape)
    print("Inferred domain length:", model_1d.domain_length)

    # Test the grad1 function
    # Create a dummy scalar field (e.g., u = sin(x))
    # Analytical derivatives for u = sin(x):
    # u_x = cos(x)
    # u_xx = -sin(x)
    # u_xxx = -cos(x)
    # u_xxxx = sin(x)
    dummy_u_values = torch.sin(x_f_train)
    dummy_u_reshaped = dummy_u_values.unsqueeze(0) # Add batch dimension: (1, num_points, 1)

    # Calculate gradients
    grad1_u = model_1d.grad1(dummy_u_reshaped)
    grad2_u = model_1d.grad1(grad1_u)
    grad3_u = model_1d.grad1(grad2_u)
    grad4_u = model_1d.grad1(grad3_u)

    print("Shape of original u (reshaped):", dummy_u_reshaped.shape)
    print("Shape of 1st computed gradient (grad1_u):", grad1_u.shape)
    print("Shape of 2nd computed gradient (grad2_u):", grad2_u.shape)
    print("Shape of 3rd computed gradient (grad3_u):", grad3_u.shape)
    print("Shape of 4th computed gradient (grad4_u):", grad4_u.shape)

    # Plotting the function and its gradients
    plt.figure(figsize=(12, 12))
    x_np = x_f_train.cpu().numpy()

    plt.subplot(5, 1, 1)
    plt.plot(x_np, dummy_u_reshaped.cpu().numpy().squeeze(), label='u (sin(x))')
    plt.title('Original Function and its Derivatives (Periodic BC)')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(x_np, grad1_u.cpu().numpy().squeeze(), label="u_x (1st derivative)")
    analytical_grad1 = torch.cos(x_f_train)
    plt.plot(x_np, analytical_grad1.cpu().numpy(), label="Analytical u_x", linestyle='--')
    plt.ylabel("u_x")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(x_np, grad2_u.cpu().numpy().squeeze(), label="u_xx (2nd derivative)")
    analytical_grad2 = -torch.sin(x_f_train)
    plt.plot(x_np, analytical_grad2.cpu().numpy(), label="Analytical u_xx", linestyle='--')
    plt.ylabel("u_xx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(x_np, grad3_u.cpu().numpy().squeeze(), label="u_xxx (3rd derivative)")
    analytical_grad3 = -torch.cos(x_f_train)
    plt.plot(x_np, analytical_grad3.cpu().numpy(), label="Analytical u_xxx", linestyle='--')
    plt.ylabel("u_xxx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(x_np, grad4_u.cpu().numpy().squeeze(), label="u_xxxx (4th derivative)")
    analytical_grad4 = torch.sin(x_f_train)
    plt.plot(x_np, analytical_grad4.cpu().numpy(), label="Analytical u_xxxx", linestyle='--')
    plt.ylabel("u_xxxx")
    plt.xlabel("x")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('function_and_all_gradients_1D_PBC.png') # Changed filename
    plt.close()
    print("Saved plot of function and its gradients to 'function_and_all_gradients_1D_PBC.png'")


    # The plot_neighbors_1D is called during initialization of gradientfree for point i=20
    # If you want to plot for a different point or at a different stage:
    # plot_neighbors_1D(x_f_train.cpu(), model_1d.n_index.cpu(), model_1d.radius, i=50) # Example for point 50

    # Dummy values for loss calculation (replace with actual model outputs in a full PINN setup)
    # For PDE loss, ut and ut1 are fields over x_f_train
    # Ensure dummy_ut_field and dummy_ut1_field are (num_points, 1) as expected by loss_PDE
    dummy_ut_field = torch.sin(x_f_train)
    dummy_ut1_field = torch.cos(x_f_train) # A different field for t1
    dt_val = 0.1 # Dummy time step

    # Test loss function
    # loss expects ut, x_to_train_f, ut1, dt
    loss_val = model_1d.loss(dummy_ut_field, x_f_train, dummy_ut1_field, dt_val)
    print(f"Computed total loss: {loss_val.item()}")