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


class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 10  # Number of neighbors
        self.radius = 0.2 # Radius for neighbor search
        self.nu = 1.0 # A parameter, likely for a PDE

        self.n_index = self.compute_neighbour_index(x_f_train)
        self.inv_scalar_denom = self.compute_inverse_denominator(x_f_train, self.n_index)
        self.dx_times_inv_denom = self.compute_dx_times_inv_denom(x_f_train)
        self.dtype = torch.float # Ensure dtype is defined

        plot_neighbors_1D(x_f_train.cpu(), self.n_index.cpu(), self.radius, i=20)


    def compute_neighbour_index(self, X_f_train):
        # X_f_train: (num_points, 1)
        radius_squared = self.radius ** 2
        
        # Calculate squared distances using broadcasting
        # (num_points, 1) - (1, num_points) = (num_points, num_points)
        dist_squared = (X_f_train - X_f_train.T).pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf') # Mark non-neighbors with infinity
        
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        # Ensure we only pick valid neighbors up to nr
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # For points with fewer than self.nr neighbors, fill with self-index
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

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
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 1]
        
        # Calculate (x_i - x_bar)^2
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
        dx = x_ngr - xx.unsqueeze(1) # (num_points, nr, 1)

        # Multiply dx by the inverse of the denominator for each point
        # (N, nr, 1) * (N, nr, 1) element-wise
        dx_inv_denom = dx * self.inv_scalar_denom # (N, nr, 1)
        
        return dx_inv_denom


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
    
    def loss_PDE(self, ut, x_to_train_f, ut1):
        # Assuming a 1D PDE similar to your 2D case, for example, something like a modified KdV equation
        # with terms involving first, second, and fourth derivatives.
        # Here, I'm adapting the structure of your 2D PDE loss.

        # First derivatives
        ut = ut.unsqueeze(0)  # Ensure ut is (num_points, 1)
        ut1 = ut1.unsqueeze(0)  # Ensure ut1 is (num_points, 1)
        flux_term_t = self.grad1(ut**2)
        flux_term_t1 = self.grad1(ut1**2)

        # Second derivatives (u_xx)
        udx2_t = self.grad1(self.grad1(ut))
        udx2_t1 = self.grad1(self.grad1(ut1))

        # Fourth derivatives (u_xxxx)
        udx4_t = self.grad1(self.grad1(udx2_t))
        udx4_t1 = self.grad1(self.grad1(udx2_t1))

        # PDE residual (using Crank-Nicolson like approximation for time derivative)
        # f = u(t+dt) - u(t) - dt * 0.5 * ( L(u(t+dt)) + L(u(t)) )
        # where L(u) = 0.5*flux_term + udx2 + nu * udx4
        
        dt = 0.1 # Assuming dt from your 2D code
        
        L_ut = 0.5 * flux_term_t + udx2_t + self.nu * udx4_t
        L_ut1 = 0.5 * flux_term_t1 + udx2_t1 + self.nu * udx4_t1
        
        f = ut1 - ut - 0.5 * dt * (L_ut + L_ut1)
        
        f_hat = torch.zeros(x_to_train_f.shape[0], 1).to(device)
        loss_f = self.loss_function(f, f_hat)
        
        return loss_f
    
    def loss_BC(self, up, usol):
        loss_u = self.loss_function(up, usol)
        return loss_u
    
    def loss(self, up, usol, ut, x_to_train_f, ut1):
        loss_u = self.loss_BC(up, usol)
        loss_f = self.loss_PDE(ut, x_to_train_f, ut1)
        
        # The weighting factor (6 in your 2D code)
        loss_val = loss_u + loss_f
        
        return loss_val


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
    plt.savefig('neighbors_1D_new_algo_KS.png')
    plt.close()



# Example Usage (Demonstration)
if __name__ == '__main__':
    # Generate some 1D training points
    num_points = 990
    # For better visualization of derivatives, especially higher-order ones,
    # a domain like [-1, 1] or [0, 2*pi] might show more features of sin/cos.
    # Using [0, 2] for x_f_train to see more periods of sin(pi*x)
    x_f_train = torch.linspace(0, 22 * torch.pi, num_points).view(-1, 1).to(device) # Shape (num_points, 1)

    # Initialize the gradientfree1D model
    model_1d = gradientfree(x_f_train)

    print("Shape of x_f_train:", x_f_train.shape)
    print("Shape of neighbor_indices:", model_1d.n_index.shape)
    print("Shape of inverse_denominator:", model_1d.inv_scalar_denom.shape)
    print("Shape of dx_times_inv_denom:", model_1d.dx_times_inv_denom.shape)

    # Test the grad1 function
    # Create a dummy scalar field (e.g., u = sin(pi*x))
    # The domain is [0, 2], so sin(pi*x) will complete one full cycle.
    dummy_u_values = torch.sin(4*x_f_train)
    dummy_u_reshaped = dummy_u_values.unsqueeze(0) # Add batch dimension: (1, num_points, 1)

    # Calculate gradients
    grad1_u = model_1d.grad1(dummy_u_reshaped)
    grad2_u = model_1d.grad1(grad1_u)
    grad3_u = model_1d.grad1(grad2_u)
    grad4_u = model_1d.grad1(grad3_u)
    # breakpoint()

    print("Shape of original u (reshaped):", dummy_u_reshaped.shape)
    print("Shape of 1st computed gradient (grad1_u):", grad1_u.shape)
    print("Shape of 2nd computed gradient (grad2_u):", grad2_u.shape)
    print("Shape of 3rd computed gradient (grad3_u):", grad3_u.shape)
    print("Shape of 4th computed gradient (grad4_u):", grad4_u.shape)

    # Plotting the function and its gradients
    plt.figure(figsize=(12, 10))
    x_np = x_f_train.cpu().numpy()

    plt.subplot(5, 1, 1)
    plt.plot(x_np, dummy_u_reshaped.cpu().numpy().squeeze(), label='u (sin(πx))')
    plt.title('Original Function and its Derivatives')
    plt.ylabel('u')
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(x_np, grad1_u.cpu().numpy().squeeze(), label="u_x (1st derivative)")
    # Analytical: pi * cos(pi*x)
    # analytical_grad1 = torch.pi * torch.cos(torch.pi * x_f_train)
    # plt.plot(x_np, analytical_grad1.cpu().numpy(), label="Analytical u_x", linestyle='--')
    plt.ylabel("u_x")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(x_np, grad2_u.cpu().numpy().squeeze(), label="u_xx (2nd derivative)")
    # Analytical: -pi^2 * sin(pi*x)
    # analytical_grad2 = -torch.pi**2 * torch.sin(torch.pi * x_f_train)
    # plt.plot(x_np, analytical_grad2.cpu().numpy(), label="Analytical u_xx", linestyle='--')
    plt.ylabel("u_xx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(x_np, grad3_u.cpu().numpy().squeeze(), label="u_xxx (3rd derivative)")
    # Analytical: -pi^3 * cos(pi*x)
    # analytical_grad3 = -torch.pi**3 * torch.cos(torch.pi * x_f_train)
    # plt.plot(x_np, analytical_grad3.cpu().numpy(), label="Analytical u_xxx", linestyle='--')
    plt.ylabel("u_xxx")
    plt.legend()
    plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(x_np, grad4_u.cpu().numpy().squeeze(), label="u_xxxx (4th derivative)")
    # Analytical: pi^4 * sin(pi*x)
    # analytical_grad4 = torch.pi**4 * torch.sin(torch.pi * x_f_train)
    # plt.plot(x_np, analytical_grad4.cpu().numpy(), label="Analytical u_xxxx", linestyle='--')
    plt.ylabel("u_xxxx")
    plt.xlabel("x")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('function_and_all_gradients_1D.png')
    plt.close()
    print("Saved plot of function and its gradients to 'function_and_all_gradients_1D.png'")


    # The plot_neighbors_1D is called during initialization of gradientfree for point i=20
    # If you want to plot for a different point or at a different stage:
    # plot_neighbors_1D(x_f_train.cpu(), model_1d.n_index.cpu(), model_1d.radius, i=50) # Example for point 50

    # Dummy values for loss calculation (replace with actual model outputs in a full PINN setup)
    # Ensuring correct shapes for loss function inputs
    # loss_PDE expects ut and ut1 to be (num_points, 1) before unsqueezing inside.
    # The grad1 function which loss_PDE uses expects (batch_size, num_points, 1).
    # The loss function itself adds a batch dimension to ut and ut1.

    # To test loss, we need model outputs that are (num_points, 1) or (batch_size, num_points, 1)
    # Let's assume batch_size = 1 for this test.
    # `up` is likely a prediction at certain points, `usol` is the true solution at those points.
    # `ut` and `ut1` are solutions at different time steps, defined on x_to_train_f.

    num_boundary_points = 10 # Example
    x_boundary = torch.cat((x_f_train[0:1], x_f_train[-1:]), dim=0).repeat(num_boundary_points // 2, 1) # Dummy boundary points
    dummy_up_pred = torch.sin(torch.pi * x_boundary) # Model prediction at boundary
    dummy_usol_true = torch.sin(torch.pi * x_boundary) # True solution at boundary

    # For PDE loss, ut and ut1 are fields over x_f_train
    dummy_ut_field = torch.sin(torch.pi * x_f_train)
    dummy_ut1_field = torch.cos(torch.pi * x_f_train) # A different field for t1


    # Test loss function
    # loss_BC expects (num_points, channels) or similar, matching target.
    # loss_PDE expects (num_points, 1) for ut and ut1 as input.
    # The `loss` method then calls these.
    # `up` and `usol` for loss_BC should be of the same shape.
    # `ut`, `x_to_train_f`, `ut1` for loss_PDE. `ut` and `ut1` should be (num_points,1)

    loss_val = model_1d.loss(dummy_up_pred, dummy_usol_true, dummy_ut_field, x_f_train, dummy_ut1_field)
    print(f"Computed total loss: {loss_val.item()}")


# Example Usage (Demonstration)
# if __name__ == '__main__':
#     # Generate some 1D training points
#     num_points = 1000
#     x_f_train = torch.linspace(0, torch.pi, num_points).view(-1, 1).to(device) # Shape (num_points, 1)

#     # Initialize the gradientfree1D model
#     model_1d = gradientfree(x_f_train)

#     print("Shape of x_f_train:", x_f_train.shape)
#     print("Shape of neighbor_indices:", model_1d.n_index.shape)
#     print("Shape of inverse_denominator:", model_1d.inv_scalar_denom.shape)
#     print("Shape of dx_times_inv_denom:", model_1d.dx_times_inv_denom.shape)

#     # Test the grad1 function
#     # Create a dummy scalar field (e.g., u = sin(pi*x))
#     dummy_u = torch.sin(np.pi * x_f_train)
#     dummy_u_reshaped = dummy_u.unsqueeze(0) # Add batch dimension: (1, num_points, 1)

#     grad_u = model_1d.grad1(dummy_u_reshaped)
#     print("Shape of computed gradient (grad_u):", grad_u.shape) # Should be (1, num_points, 1)
#     plt.plot(x_f_train.cpu().numpy(), grad_u.cpu().numpy().squeeze(), label='Gradient of u')
#     plt.title('Gradient of u in 1D')
#     plt.savefig('gradient_1D.png')

#     # Plot neighbors for visualization
#     plot_neighbors_1D(x_f_train.cpu(), model_1d.n_index.cpu(), model_1d.radius)

#     # Dummy values for loss calculation (replace with actual model outputs in a full PINN setup)
#     dummy_up = torch.randn_like(x_f_train).unsqueeze(0) # (1, num_points, 1)
#     dummy_usol = torch.randn_like(x_f_train).unsqueeze(0) # (1, num_points, 1)
#     dummy_ut = torch.randn_like(x_f_train).unsqueeze(0) # (1, num_points, 1)
#     dummy_ut1 = torch.randn_like(x_f_train).unsqueeze(0) # (1, num_points, 1)

#     # Test loss function
#     loss_val = model_1d.loss(dummy_up, dummy_usol, dummy_ut, x_f_train, dummy_ut1)
#     print("Computed total loss:", loss_val.item())