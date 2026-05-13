import torch
from torch import Tensor
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import matplotlib.pyplot as plt

# Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class gradientfree(nn.Module):
    def __init__(self, x_f_train):
        super(gradientfree, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nr = 5 # Number of neighbors
        self.radius = 5.0 # Adjust radius for 1D
        self.nu = 1.0
        self.dtype = x_f_train.dtype

        # Ensure x_f_train is on the correct device
        # self.x_f_train_sorted, self.original_indices = torch.sort(x_f_train, dim=0)
        self.x_f_train = x_f_train
        # Pre-compute neighbor indices and inverse matrices
        self.n_index = self.compute_neighbour_index(self.x_f_train)
        self.inv_mat = self.compute_inverse_index(self.x_f_train, self.n_index)
        self.del_x_Sigma_inv = self.compute_del_x_Sigma_inv(self.x_f_train).to(device) # Ensure on device

    def compute_neighbour_index(self, X_f_train):
        
        # Calculate squared radius and distances
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        # Mask to identify neighbors within the radius
        neighbor_mask = dist_squared <= radius_squared
        
        # Replace distances of non-neighbors with a large value (infinity)
        dist_squared[~neighbor_mask] = float('inf')
        
        # Sort distances and get sorted indices
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        # Mask invalid neighbors (those with `inf` distance) after sorting
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        # Prepare output tensor
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        # Assign valid neighbors
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # Fill remaining positions with row numbers
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices

    def compute_inverse_index(self, X_f_train_sorted, neighbor_indices):
        num_points = X_f_train_sorted.shape[0]
        nr = neighbor_indices.shape[1]

        # Gather neighbor coordinates
        x_ngr = torch.gather(X_f_train_sorted.unsqueeze(1).expand(-1, nr, -1),
                             dim=0,
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train_sorted.shape[-1]))

        dx = x_ngr - X_f_train_sorted.unsqueeze(1)  # Shape: [N, nr, 1]

        # For 1D, md is [N, 1, 1] where md[i,0,0] = sum_j (dx_ij)^2
        md = torch.sum(dx * dx, dim=1, keepdim=True) # Shape: [N, 1, 1]

        # Explicit 1D inverse: 1 / value
        md_inv = 1.0 / (md + 1e-6) # Add epsilon for stability
        md_inv = md_inv.to(self.dtype) # Ensure dtype consistency

        # Repeat for broadcasting with dx later
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1) # Shape: [N, nr, 1, 1]

        return md_inv_repeated.to(device) # Ensure it's on device

    def compute_del_x_Sigma_inv(self, xx_sorted):
        n_index = self.n_index # (num_points, nr)
        m = n_index.shape[1] # nr
        input_dim = xx_sorted.shape[-1] # Should be 1 for 1D

        x_ngr = torch.gather(xx_sorted.unsqueeze(1).expand(-1, m, -1),
                             dim=0,
                             index=n_index.unsqueeze(-1).expand(-1, -1, input_dim))

        x_d = x_ngr - xx_sorted.unsqueeze(1) # (num_points, nr, 1)

        # Contraction: (dx_i * Sigma_inv)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)

        return x_contracted

    def grad1(self, scalar_field):
        # scalar_field: (batch_size, num_points, 1)
        batch_size, num_points, _ = scalar_field.shape
        nr = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

        batch_indices = torch.arange(batch_size, device=scalar_field.device).view(-1, 1, 1).expand(-1, num_points, nr)

        # Use advanced indexing to get neighbor values
        U_ngr = scalar_field[batch_indices, expanded_n_index, :] # (B, N, nr, 1)

        U_d = U_ngr - scalar_field.unsqueeze(2) # (B, N, nr, 1)

        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 1)

        grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded) # (B, N, 1)

        return grad

    def loss_PDE(self, ut, x_to_train_f_unused, ut1):
        # ut, ut1 should correspond to values at self.x_f_train_sorted
        dt = 0.1
        # Ensure ut, ut1 are (B, N, 1). The input to grad1 should be (B, N, 1)
        # If they come from a network, they are often (N, 1). Unsqueeze to add batch dim.
        if ut.dim() == 2: # Assuming (N, 1) input
            ut = ut.unsqueeze(0)  # Make it (1, N, 1)
        if ut1.dim() == 2: # Assuming (N, 1) input
            ut1 = ut1.unsqueeze(0) # Make it (1, N, 1)

        # First derivatives
        dut_dx1 = self.grad1(ut1) # u_x(t+1)
        dut_dx = self.grad1(ut)   # u_x(t)

        # Flux terms (u * u_x)
        flux_ut1 = ut1 * dut_dx1
        flux_ut = ut * dut_dx

        # Second derivatives (u_xx)
        uxx_ut1 = self.grad1(dut_dx1)
        uxx_ut = self.grad1(dut_dx)

        # Fourth derivatives (u_xxxx)
        uxxxx_ut1 = self.grad1(self.grad1(uxx_ut1))
        uxxxx_ut = self.grad1(self.grad1(uxx_ut))

        # Full L(u) terms for Crank-Nicolson
        L_ut1 = flux_ut1 + uxx_ut1 + self.nu * uxxxx_ut1
        L_ut = flux_ut + uxx_ut + self.nu * uxxxx_ut

        # PDE residual (should be close to zero)
        f = (ut1 - ut) + 0.5 * dt * (L_ut1 + L_ut)

        f_hat = torch.zeros_like(f).to(device)
        loss_f = self.loss_function(f, f_hat)

        return loss_f

    def loss_BC(self, up, usol):
        loss_u = self.loss_function(up, usol)
        return loss_u

    def loss(self, up, usol, ut, x_to_train_f_unused, ut1):
        loss_u = self.loss_BC(up, usol)
        loss_f = self.loss_PDE(ut, x_to_train_f_unused, ut1)

        loss_val = loss_u + 6 * loss_f
        return loss_val

def plot_neighbors_1D(X_f_train, neighbor_indices, radius, num_points_to_plot=5):
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.scatter(X_f_train.cpu().numpy(), np.zeros_like(X_f_train.cpu().numpy()), s=20, label='Training points')

    for i in range(min(num_points_to_plot, X_f_train.shape[0])):
        x_val = X_f_train[i, 0].cpu().numpy()
        neighbors_idx = neighbor_indices[i].cpu().numpy()
        neighbors = X_f_train[neighbors_idx, 0].cpu().numpy()

        ax.plot([x_val, x_val], [0, 0.1], color='red', linestyle='--', alpha=0.7)

        for neighbor in neighbors:
            ax.plot([x_val, neighbor], [0, 0], color='gray', alpha=0.5, marker='o', markersize=3)

        ax.axvline(x=x_val - radius, color='blue', linestyle=':', alpha=0.5)
        ax.axvline(x=x_val + radius, color='blue', linestyle=':', alpha=0.5)
        ax.text(x_val, 0.15, f'P{i}', fontsize=10, ha='center')

    ax.set_title(f'Neighbors for a few 1D points (radius={radius})')
    ax.set_xlabel('x-coordinate')
    ax.set_yticks([])
    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xlim(X_f_train.min().cpu().numpy() - radius * 2, X_f_train.max().cpu().numpy() + radius * 2)
    plt.savefig('neighbors_1D_optimized.png')
    plt.close()

if __name__ == '__main__':
    num_points = 1000
    x_range = 2 * np.pi
    x_train_f = torch.linspace(0, x_range, num_points).reshape(-1, 1).to(device)

    print(f"Running with {num_points} points on {device}")

    # --- Initialization Time Measurement ---
    start_time = time.time()
    grad_model_1d = gradientfree(x_train_f)
    end_time = time.time()
    print(f"Initialization time: {end_time - start_time:.4f} seconds")

    print(f"Shape of neighbor_indices: {grad_model_1d.n_index.shape}")
    print(f"Sample neighbor_indices for point 0 (in sorted order): {grad_model_1d.n_index[0]}")

    plot_neighbors_1D(grad_model_1d.x_f_train_sorted, grad_model_1d.n_index, grad_model_1d.radius)


    # --- Test PDE residual calculation time ---
    print("\n--- Testing PDE residual calculation ---")
    U_at_t = torch.sin(grad_model_1d.x_f_train_sorted).to(device) + 0.1 * torch.cos(2 * grad_model_1d.x_f_train_sorted).to(device)
    U_at_t = U_at_t # No need to reshape here, loss_PDE handles it

    U_at_t_plus_dt = torch.sin(grad_model_1d.x_f_train_sorted - 0.1).to(device) + 0.1 * torch.cos(2 * (grad_model_1d.x_f_train_sorted - 0.1)).to(device)
    U_at_t_plus_dt = U_at_t_plus_dt # No need to reshape here

    u_boundary_points = torch.cat((U_at_t[0, :], U_at_t[-1, :])).unsqueeze(0) # Ensure (1, 2) for BC loss
    target_boundary_values = torch.zeros_like(u_boundary_points).to(device)

    start_loss_time = time.time()
    for _ in range(10): # Run multiple times to average or for more realistic workload
        pde_loss = grad_model_1d.loss_PDE(U_at_t, grad_model_1d.x_f_train_sorted, U_at_t_plus_dt)
        bc_loss = grad_model_1d.loss_BC(u_boundary_points, target_boundary_values)
        total_loss = grad_model_1d.loss(u_boundary_points, target_boundary_values, U_at_t, grad_model_1d.x_f_train_sorted, U_at_t_plus_dt)
    end_loss_time = time.time()
    print(f"Average loss calculation time (10 runs): {(end_loss_time - start_loss_time)/10:.6f} seconds")

    print(f"Initial PDE Loss (U_at_t vs U_at_t_plus_dt): {pde_loss.item()}")
    print(f"Initial BC Loss: {bc_loss.item()}")
    print(f"Total Loss: {total_loss.item()}")