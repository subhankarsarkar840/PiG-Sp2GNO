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


class LaplaceFilter1D(object):
    """
    Second order derivative in 1D, assumes periodic boundary condition.
    https://en.wikipedia.org/wiki/Finite_difference_coefficient
    Args:
        dx (float): spatial discretization, assumes dx = dy
        kernel_size (int): choices=[3, 5]
        device (PyTorch device): active device
    """
    def __init__(self, dx, kernel_size=3, device='cuda:0'):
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
            u (torch.Tensor): [B, C, H]
        Returns:
            div_u (torch.Tensor): [B, C, H]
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
        device (PyTorch device): active device
    """
    def __init__(self, dx, kernel_size=3, device='cpu'):
        self.dx = dx
        self.kernel_size = kernel_size

        # Euler (first order accurate)
        WEIGHT_2 = torch.FloatTensor([[[1, -4, 3, 0, 0]]]).to(device) / 2.
        WEIGHT_2 = torch.FloatTensor([[[-1, 1, 0]]]).to(device)

        # Central difference (second order accurate)
        WEIGHT_3 = torch.FloatTensor([[[-1, 0, 1]]]).to(device) / 2.

        # Forth order accurate
        WEIGHT_5 = torch.FloatTensor([[[1, -8, 0, 8, -1]]]).to(device) / 12.

        # Fifth order accurate
        WEIGHT_7 = torch.FloatTensor([[[-1, 9, -45, 0, 45, -9, 1]]]).to(device) / 60.

        if kernel_size == 2:
            self.weight = WEIGHT_2
            self.padding = _pair(1)
        elif kernel_size == 3:
            self.weight = WEIGHT_3
            self.padding = _pair(1)
        elif kernel_size == 5:
            self.weight = WEIGHT_5
            self.padding = _pair(2)
        elif kernel_size == 7:
            self.weight = WEIGHT_7
            self.padding = _pair(3)

    def __call__(self, u):
        """
        Args:
            u (torch.Tensor): [B, C, H]
        Returns:
            grad_u: [B, C, H]
        """
        if(self.kernel_size == 2):
            return self.conditionalUpwind(u)

        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])
        u = F.conv1d(F.pad(u, self.padding, mode='circular'),
            self.weight, stride=1, padding=0, bias=None) / (self.dx)

        return u.view(u_shape)

    def conditionalUpwind(self, u):
        """
        Upwind scheme:
        https://en.wikipedia.org/wiki/Upwind_scheme
        Args:
            u (torch.Tensor): [B, C, H]
        Returns:
            grad_u: [B, C, H]
        """
        u_shape = u.shape
        u = u.view(-1, 1, *u_shape[-1:])

        u1 = F.conv1d(F.pad(u, self.padding, mode='circular'),
            self.weight, stride=1, padding=0, bias=None) / (self.dx)

        u2 = F.conv1d(F.pad(u, self.padding, mode='circular'),
            -torch.flip(self.weight, dims=[-1]), stride=1, padding=0, bias=None) / (self.dx)

        u = torch.where(u > 0, u1, u2)

        return u2.view(u_shape)

class gradientfree(nn.Module):
    def __init__(self, x_f_train, device='cuda:0'):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 5  # Number of neighbors
        self.radius = 0.0025 # Radius for neighbor search
        self.nu = 0.0025 # A parameter, likely for a PDE
        self.device = device
        self.pos = x_f_train
        # Determine the domain length for periodic BCs. Assuming sorted points.
        # This assumes x_f_train spans the full periodic domain from its min to max.
        self.domain_length = (x_f_train.max() - x_f_train.min()).item() # Assuming a 1D domain
        if x_f_train.shape[0] > 1:
            # Adjust domain_length to include the periodic wrap-around distance
            # For a domain [a, b], where a and b are points, the length is (b-a)
            # If the last point is L and the first point is 0, the actual domain for PBC
            # is typically [0, L) so we consider the distance between the last and first point as dx
            # if points are evenly spaced, max-min should be (N-1)*dx
            # so the effective length is N*dx
            self.domain_length = (x_f_train[-1] - x_f_train[0]).item() + (x_f_train[1] - x_f_train[0]).item()
            # A more robust way might be to pass the actual domain length as a parameter
            # For example if domain is [0, 2*pi] with N points, max-min might be 2*pi - dx
            # So actual L is 2*pi

        self.n_index = self.compute_neighbour_index_1d(x_f_train)
        self.inv_scalar_denom = self.compute_inverse_denominator(x_f_train, self.n_index)
        self.dx_times_inv_denom = self.compute_dx_times_inv_denom(x_f_train)
        self.dx = (x_f_train[1, 0] - x_f_train[0, 0]).item()
        self.grad1_filter = GradFilter1D(self.dx, kernel_size=3, device=device)
        self.grad2_filter = LaplaceFilter1D(self.dx, kernel_size=3, device=device)
        self.dtype = torch.float # Ensure dtype is defined

        plot_neighbors_1D(x_f_train.cpu(), self.n_index.cpu(), self.radius, i=20)

    def compute_neighbour_index_1d(self, X_f_train):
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

    def compute_neighbour_index(self, X_f_train):
        # X_f_train: (num_points, 1)
        radius_squared = self.radius ** 2
        
        num_points = X_f_train.size(0)
        
        # Calculate absolute differences for all pairs
        # (num_points, 1) - (1, num_points) = (num_points, num_points)
        abs_diff = torch.abs(X_f_train - X_f_train.T)
        
        # Apply periodic boundary conditions to the distances
        # dist_periodic = min(abs_diff, domain_length - abs_diff)
        # This needs to be broadcasted carefully
        domain_length_tensor = torch.tensor(self.domain_length, device=X_f_train.device)
        
        # Calculate distances considering wrap-around
        dist_periodic = torch.min(abs_diff, domain_length_tensor - abs_diff)
        
        dist_squared = dist_periodic.pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf') # Mark non-neighbors with infinity
        
        # Ensure that a point is not considered its own neighbor if radius is too small
        # and also ensure that a point itself is excluded from general neighbors if it's the closest within radius
        # (unless it's filling a slot because there aren't enough actual neighbors)
        # Set diagonal to infinity so a point doesn't find itself as the closest *neighbor* initially
        # We will handle self-indexing explicitly later if a point has < nr neighbors
        diag_indices = torch.arange(num_points, device=X_f_train.device)
        dist_squared[diag_indices, diag_indices] = float('inf') # Exclude self from initial neighbor search


        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        # Ensure we only pick valid neighbors up to nr
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        neighbor_indices = torch.full((num_points, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # For points with fewer than self.nr valid neighbors, fill the remaining slots with the point's own index
        row_indices = torch.arange(num_points, device=X_f_train.device).view(-1, 1)
        # Identify rows where not all `nr` slots were filled by actual neighbors
        mask_not_fully_filled = torch.any(neighbor_indices == -1, dim=1)
        
        # For those rows, replace -1 with the row's own index
        for r_idx in torch.where(mask_not_fully_filled)[0]:
            num_actual_neighbors = (neighbor_indices[r_idx] != -1).sum()
            if num_actual_neighbors < self.nr:
                neighbor_indices[r_idx, num_actual_neighbors:] = r_idx

        return neighbor_indices

    def compute_inverse_denominator(self, X_f_train, neighbor_indices):
        # X_f_train: (num_points, 1)
        # neighbor_indices: (num_points, nr)
        
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]

        # Gather neighbor x-coordinates
        # Unsqueeze(1) -> (N, 1, 1), expand -> (N, nr, 1)
        # Gather uses index to pick from dim 0
        x_ngr = torch.gather(X_f_train.unsqueeze(1).expand(-1, nr, -1),
                             dim=0,
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1]))
        
        # Calculate dx = x_i - x_bar
        # For periodic boundaries, dx needs to be periodic difference too
        # This is more complex if dx_times_inv_denom is computed this way
        # Instead of dx = x_ngr - X_f_train, we need the "signed periodic distance"
        # The original definition of dx for the gradient-free method is (x_i - x_bar).
        # We need to make sure that (x_i - x_bar) correctly reflects the signed periodic
        # distance when points wrap around.
        
        # Initial difference
        diff = x_ngr - X_f_train.unsqueeze(1) # Shape: [N, nr, 1]
        
        # Apply periodic correction for diff
        # If diff > L/2, then the shorter path is L - diff (negative direction)
        # If diff < -L/2, then the shorter path is L + diff (positive direction)
        domain_length_tensor = torch.tensor(self.domain_length, device=X_f_train.device)
        
        # Adjust for values greater than L/2
        dx = torch.where(diff > domain_length_tensor / 2, diff - domain_length_tensor, diff)
        # Adjust for values less than -L/2
        dx = torch.where(dx < -domain_length_tensor / 2, dx + domain_length_tensor, dx)
        
        # Calculate (x_i - x_bar)^2 (using the corrected dx)
        dx_squared = dx.pow(2) # Shape: [N, nr, 1]
        
        # Sum (x_i - x_bar)^2 for each point
        # sum along the nr dimension (dim 1)
        denominator_sum = dx_squared.sum(dim=1) # Shape: [N, 1]
        
        # Calculate the inverse of the sum
        # Add a small epsilon for numerical stability
        inv_denom = 1.0 / (denominator_sum + 1e-6) # Shape: [N, 1]
        
        # We need this to be available for each neighbor later, so expand
        inv_denom_expanded = inv_denom.unsqueeze(1).repeat(1, nr, 1) # Shape: [N, nr, 1]

        return inv_denom_expanded


    def compute_dx_times_inv_denom(self, xx):
        # xx: (num_points, 1)
        n_index = self.n_index # (num_points, nr)
        nr = n_index.shape[1]
        
        # Gather neighbor x-coordinates
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, nr, -1),
                             dim=0,
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1]))
        
        # Calculate dx = x_i - x_bar
        # This dx must also be the periodic difference, consistent with compute_inverse_denominator
        diff = x_ngr - xx.unsqueeze(1) # (num_points, nr, 1)

        domain_length_tensor = torch.tensor(self.domain_length, device=xx.device)
        
        dx = torch.where(diff > domain_length_tensor / 2, diff - domain_length_tensor, diff)
        dx = torch.where(dx < -domain_length_tensor / 2, dx + domain_length_tensor, dx)

        # Multiply dx by the inverse of the denominator for each point
        # (N, nr, 1) * (N, nr, 1) element-wise
        dx_inv_denom = dx * self.inv_scalar_denom # (N, nr, 1)
        
        return dx_inv_denom
    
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


    def grad1(self, scalar_field_reshaped):
        # scalar_field_reshaped: (batch_size, num_points, 1)
        batch_size, num_points, _ = scalar_field_reshaped.shape
        nr = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

        # Create batch_indices for advanced indexing
        batch_indices = torch.arange(batch_size, device=scalar_field_reshaped.device).view(-1, 1, 1).expand(-1, num_points, nr)
        
        # Use advanced indexing to get neighbor values
        U_ngr = scalar_field_reshaped[batch_indices, expanded_n_index, :] # (B, N, nr, 1)

        # Calculate (u(x_i) - u(x_bar))
        U_d = U_ngr - scalar_field_reshaped.unsqueeze(2) # (B, N, nr, 1)

        # Expand dx_times_inv_denom for batch dimension
        dx_times_inv_denom_expanded = self.dx_times_inv_denom.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 1)

        # Perform the summation: sum_i (U_d * (dx * inv_denom))
        # This is (B, N, nr, 1) * (B, N, nr, 1) element-wise, then sum over nr (dim 2)
        grad = (U_d * dx_times_inv_denom_expanded).sum(dim=2) # (B, N, 1)
        
        return grad
    
    def loss_PDE(self, ut, x_f_train, ut1, dt):
        # Assuming a 1D PDE similar to your 2D case, for example, something like a modified KdV equation
        # with terms involving first, second, and fourth derivatives.
        # Here, I'm adapting the structure of your 2D PDE loss.

        # First derivatives
        # ut = ut.unsqueeze(0)  # Ensure ut is (num_points, 1)
        # ut1 = ut1.unsqueeze(0)  # Ensure ut1 is (num_points, 1)
        u_t = ut.to(self.device)
        u_t1 = ut1.to(self.device)
        x_f_train = x_f_train.to(self.device)
        

        # breakpoint() # Keep for debugging if needed, commenting out for direct execution
        fluxdx = self.grad1(u_t1)
        udx2 = self.grad1(fluxdx)

        fluxdx0 = self.grad1(u_t)
        udx20 = self.grad1(fluxdx0)
        # breakpoint()
        # fluxdx = self.grad1_fd(u_t1)
        # udx2 = self.grad2_fd(u_t1)

        # fluxdx0 = self.grad1_fd(u_t)
        # udx20 = self.grad2_fd(u_t)

        f = u_t1 - u_t  + 0.5*dt*((u_t1*fluxdx + u_t*fluxdx0) - self.nu*(udx2 + udx20))
        
        f_hat = torch.zeros_like(f, device=self.device)
        loss_f = self.loss_function(f, f_hat)
        
        return loss_f
    
    def loss_BC(self, up, usol):
        loss_u = self.loss_function(up, usol)
        return loss_u
    
    def loss(self, ut, x_to_train_f, ut1, dt):

        loss_f = self.loss_PDE(ut, x_to_train_f, ut1, dt)
        
        # The weighting factor (6 in your 2D code)
        loss_val = loss_f
        
        return loss_val
    

    def plot_1d_function(self, function_array, plot_name):
        """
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