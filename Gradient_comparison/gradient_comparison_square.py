"""
Gradient Comparison Script for Square Domain (64x64)

This script compares gradient computation methods on a regular 64x64 square domain:
1. Stochastic Projection Method (from gradfree_fun_final.py)
2. Moving Least Squares (MLS) based Finite Difference Method

The comparison uses an analytical test function with known gradients.
"""

import sys
import os
# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ============================================================================
# Section 1: Create 64x64 Square Domain
# ============================================================================

def create_square_domain(n=64, x_range=(-2, 2), y_range=(-2, 2)):
    """Create a 64x64 square domain"""
    x = np.linspace(x_range[0], x_range[1], n)
    y = np.linspace(y_range[0], y_range[1], n)
    X, Y = np.meshgrid(x, y)
    
    # Flatten to get point cloud
    coor = np.stack([X.flatten(), Y.flatten()], axis=1)
    coor = torch.tensor(coor, dtype=torch.float32)
    
    print(f"Created {n}x{n} square domain with {coor.shape[0]} points")
    print(f"X range: [{x_range[0]}, {x_range[1]}]")
    print(f"Y range: [{y_range[0]}, {y_range[1]}]")
    
    return coor, n


def visualize_square_domain(coor, n, u_sample, save_path='square_domain_visualization.png'):
    """Visualize the square domain and a sample function"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    X = coor[:, 0].numpy().reshape(n, n)
    Y = coor[:, 1].numpy().reshape(n, n)
    U = u_sample.numpy().reshape(n, n)
    
    # Plot 1: Domain grid
    ax = axes[0]
    ax.scatter(coor[:, 0].numpy(), coor[:, 1].numpy(), c='blue', s=1, alpha=0.5)
    ax.set_title('64x64 Square Domain', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Plot 2: Sample function as image
    ax = axes[1]
    pic = ax.pcolormesh(X, Y, U, cmap='RdBu_r', shading='auto')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Test Function: sin(x)cos(y) + x² - y²', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Plot 3: Grid structure zoomed
    ax = axes[2]
    # Show a subset of points to see grid structure
    step = 4
    ax.scatter(coor[::step, 0].numpy(), coor[::step, 1].numpy(), c='blue', s=10, alpha=0.7)
    ax.set_title('Grid Structure (subsampled)', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Domain visualization saved to {save_path}")


# ============================================================================
# Section 2: Define Analytical Test Function with Known Gradients
# ============================================================================

def analytical_function(x, y):
    """
    Analytical test function: f(x,y) = sin(x) * cos(y) + x^2 - y^2
    """
    return torch.sin(x) * torch.cos(y) + x**2 - y**2


def analytical_gradient_x(x, y):
    """Analytical partial derivative: df/dx = cos(x) * cos(y) + 2x"""
    return torch.cos(x) * torch.cos(y) + 2*x


def analytical_gradient_y(x, y):
    """Analytical partial derivative: df/dy = -sin(x) * sin(y) - 2y"""
    return -torch.sin(x) * torch.sin(y) - 2*y


# ============================================================================
# Section 3: Stochastic Projection Method
# ============================================================================

class StochasticProjectionGradient:
    """
    Gradient computation using Stochastic Projection Method
    """
    
    def __init__(self, nr=12, radius=0.15):
        self.nr = nr
        self.radius = radius
        
    def neighbour_index(self, X_f_train):
        """Find k-nearest neighbors within radius"""
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf')
        
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]
        
        return neighbor_indices
    
    def inverse_index(self, X_f_train, neighbor_indices):
        """Compute inverse of the moment matrix"""
        x_ngr = X_f_train[neighbor_indices]  # Shape: [N, nr, 2]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        md = torch.einsum('ijk,ijl->ikl', dx, dx)  # Shape: [N, 2, 2]
        
        # Add small regularization for numerical stability
        md = md + 1e-8 * torch.eye(2, device=md.device).unsqueeze(0)
        
        md_inv = torch.linalg.inv(md)
        md_inv = md_inv.unsqueeze(1).repeat(1, self.nr, 1, 1)
        return md_inv
    
    def calc_del_x_Sigma_inv(self, xx, n_index, inv_mat):
        """Compute the gradient operator coefficients"""
        m = n_index.shape[1]
        x_ngr = xx[n_index, :]
        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, inv_mat)
        return x_contracted
    
    def compute_gradient(self, coor, u):
        """
        Compute gradients using stochastic projection method
        """
        # Find neighbors
        n_index = self.neighbour_index(coor)
        
        # Compute inverse moment matrix
        inv_mat = self.inverse_index(coor, n_index)
        
        # Compute gradient operator coefficients
        del_x_Sigma_inv = self.calc_del_x_Sigma_inv(coor, n_index, inv_mat)
        
        # Compute gradients
        m = n_index.shape[1]
        u_ngr = u[n_index, :]
        u_d = u_ngr - u.unsqueeze(1).repeat(1, m, 1)
        grad = torch.einsum('ijp,ijk->ik', u_d, del_x_Sigma_inv)
        
        return grad


# ============================================================================
# Section 4: Moving Least Squares (MLS) based Finite Difference Method
# ============================================================================

class MLSFiniteDifference:
    """
    Gradient computation using Moving Least Squares (MLS) based Finite Difference
    """
    
    def __init__(self, k=12):
        self.k = k
    
    def compute_gradient(self, coor, u):
        """
        Compute gradients using MLS-based finite difference
        """
        N = coor.shape[0]
        device = coor.device
        
        # Find k-nearest neighbors
        dist_matrix = torch.cdist(coor, coor, p=2)
        
        # Get k nearest neighbors for each point (excluding self)
        _, knn_indices = torch.topk(dist_matrix, k=self.k+1, largest=False, dim=1)
        knn_indices = knn_indices[:, 1:]  # Exclude self
        
        # Initialize gradient tensor
        grad = torch.zeros(N, 2, device=device)
        
        for i in range(N):
            # Get neighbor indices
            neighbors = knn_indices[i]
            
            # Get neighbor coordinates relative to point i
            x_i = coor[i, 0]
            y_i = coor[i, 1]
            
            dx = coor[neighbors, 0] - x_i
            dy = coor[neighbors, 1] - y_i
            du = u[neighbors, 0] - u[i, 0]
            
            # Compute weights (inverse distance squared)
            dist = torch.sqrt(dx**2 + dy**2 + 1e-10)
            weights = 1.0 / (dist**2 + 1e-10)
            
            # Build weighted least squares system
            W = torch.diag(weights)
            A = torch.stack([dx, dy], dim=1)
            b_vec = du
            
            # Solve weighted least squares
            AtWA = A.T @ W @ A
            AtWb = A.T @ W @ b_vec
            
            # Add regularization for stability
            AtWA = AtWA + 1e-8 * torch.eye(2, device=device)
            
            # Solve for gradient
            try:
                grad_i = torch.linalg.solve(AtWA, AtWb)
            except:
                grad_i = torch.linalg.lstsq(AtWA, AtWb.unsqueeze(1)).solution.squeeze()
            
            grad[i] = grad_i
        
        return grad


# ============================================================================
# Section 5: Main Comparison Function
# ============================================================================

def compare_gradients_square(coor, n, save_path='square_gradient_comparison.png'):
    """
    Compare gradient computation methods using an analytical test function
    """
    coor_device = coor.to(device)
    
    print(f"\nComputing gradients on {coor.shape[0]} points")
    
    # Compute analytical function values and true gradients
    x = coor_device[:, 0]
    y = coor_device[:, 1]
    
    u = analytical_function(x, y).unsqueeze(1)  # [N, 1]
    true_grad_x = analytical_gradient_x(x, y)
    true_grad_y = analytical_gradient_y(x, y)
    
    print(f"Function values range: [{u.min():.4f}, {u.max():.4f}]")
    print(f"True gradient x range: [{true_grad_x.min():.4f}, {true_grad_x.max():.4f}]")
    print(f"True gradient y range: [{true_grad_y.min():.4f}, {true_grad_y.max():.4f}]")
    
    # Method 1: Stochastic Projection
    print("\n--- Computing gradients using Stochastic Projection Method ---")
    sp_grad_computer = StochasticProjectionGradient(nr=12, radius=0.2)
    sp_grad = sp_grad_computer.compute_gradient(coor_device, u)
    sp_grad_x = sp_grad[:, 0]
    sp_grad_y = sp_grad[:, 1]
    
    sp_error_x = (sp_grad_x - true_grad_x)**2
    sp_error_y = (sp_grad_y - true_grad_y)**2
    print(f"SP Gradient x MSE: {sp_error_x.mean():.6f}")
    print(f"SP Gradient y MSE: {sp_error_y.mean():.6f}")
    
    # Method 2: MLS-based Finite Difference
    print("\n--- Computing gradients using MLS-FD Method ---")
    mls_grad_computer = MLSFiniteDifference(k=12)
    mls_grad = mls_grad_computer.compute_gradient(coor_device, u)
    mls_grad_x = mls_grad[:, 0]
    mls_grad_y = mls_grad[:, 1]
    
    mls_error_x = (mls_grad_x - true_grad_x)**2
    mls_error_y = (mls_grad_y - true_grad_y)**2
    print(f"MLS-FD Gradient x MSE: {mls_error_x.mean():.6f}")
    print(f"MLS-FD Gradient y MSE: {mls_error_y.mean():.6f}")
    
    # ========================================================================
    # Create comparison plots
    # ========================================================================
    
    # Move to CPU for plotting
    X = coor[:, 0].cpu().numpy().reshape(n, n)
    Y = coor[:, 1].cpu().numpy().reshape(n, n)
    
    u_np = u.cpu().numpy().reshape(n, n)
    true_gx = true_grad_x.cpu().numpy().reshape(n, n)
    true_gy = true_grad_y.cpu().numpy().reshape(n, n)
    sp_gx = sp_grad_x.cpu().numpy().reshape(n, n)
    sp_gy = sp_grad_y.cpu().numpy().reshape(n, n)
    mls_gx = mls_grad_x.cpu().numpy().reshape(n, n)
    mls_gy = mls_grad_y.cpu().numpy().reshape(n, n)
    sp_ex = sp_error_x.cpu().numpy().reshape(n, n)
    sp_ey = sp_error_y.cpu().numpy().reshape(n, n)
    mls_ex = mls_error_x.cpu().numpy().reshape(n, n)
    mls_ey = mls_error_y.cpu().numpy().reshape(n, n)
    
    # Get extent for proper axis labeling
    x_min, x_max = coor[:, 0].min().item(), coor[:, 0].max().item()
    y_min, y_max = coor[:, 1].min().item(), coor[:, 1].max().item()
    extent = [x_min, x_max, y_min, y_max]
    
    # Create figure for gradient_x comparison (4 columns)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    
    # Row 1: Stochastic Projection - Gradient X
    vmin_u, vmax_u = u_np.min(), u_np.max()
    vmin, vmax = true_gx.min(), true_gx.max()
    
    # Column 0: Function
    ax = axes[0, 0]
    pic = ax.imshow(u_np, cmap='RdBu_r', vmin=vmin_u, vmax=vmax_u, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=12, fontweight='bold')
    ax.set_ylabel('Stochastic Projection', fontsize=14, fontweight='bold')
    
    # Column 1: True gradient
    ax = axes[0, 1]
    pic = ax.imshow(true_gx, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂x', fontsize=12, fontweight='bold')
    
    # Column 2: Computed gradient
    ax = axes[0, 2]
    pic = ax.imshow(sp_gx, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂x (MSE: {sp_error_x.mean():.6f})', fontsize=12, fontweight='bold')
    
    # Column 3: Squared error
    ax = axes[0, 3]
    pic = ax.imshow(sp_ex, cmap='hot', extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=12, fontweight='bold')
    
    # Row 2: MLS-FD - Gradient X
    # Column 0: Function
    ax = axes[1, 0]
    pic = ax.imshow(u_np, cmap='RdBu_r', vmin=vmin_u, vmax=vmax_u, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=12, fontweight='bold')
    ax.set_ylabel('MLS-FD', fontsize=14, fontweight='bold')
    
    # Column 1: True gradient
    ax = axes[1, 1]
    pic = ax.imshow(true_gx, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂x', fontsize=12, fontweight='bold')
    
    # Column 2: Computed gradient
    ax = axes[1, 2]
    pic = ax.imshow(mls_gx, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂x (MSE: {mls_error_x.mean():.6f})', fontsize=12, fontweight='bold')
    
    # Column 3: Squared error
    ax = axes[1, 3]
    pic = ax.imshow(mls_ex, cmap='hot', extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=12, fontweight='bold')
    
    plt.suptitle('Gradient Comparison: ∂f/∂x on 64×64 Square Domain', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path_x = save_path.replace('.png', '_grad_x.png')
    plt.savefig(save_path_x, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nGradient X comparison saved to {save_path_x}")
    
    # Create figure for gradient_y comparison (4 columns)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    
    vmin, vmax = true_gy.min(), true_gy.max()
    
    # Row 1: Stochastic Projection - Gradient Y
    # Column 0: Function
    ax = axes[0, 0]
    pic = ax.imshow(u_np, cmap='RdBu_r', vmin=vmin_u, vmax=vmax_u, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=12, fontweight='bold')
    ax.set_ylabel('Stochastic Projection', fontsize=14, fontweight='bold')
    
    # Column 1: True gradient
    ax = axes[0, 1]
    pic = ax.imshow(true_gy, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂y', fontsize=12, fontweight='bold')
    
    # Column 2: Computed gradient
    ax = axes[0, 2]
    pic = ax.imshow(sp_gy, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂y (MSE: {sp_error_y.mean():.6f})', fontsize=12, fontweight='bold')
    
    # Column 3: Squared error
    ax = axes[0, 3]
    pic = ax.imshow(sp_ey, cmap='hot', extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=12, fontweight='bold')
    
    # Row 2: MLS-FD - Gradient Y
    # Column 0: Function
    ax = axes[1, 0]
    pic = ax.imshow(u_np, cmap='RdBu_r', vmin=vmin_u, vmax=vmax_u, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=12, fontweight='bold')
    ax.set_ylabel('MLS-FD', fontsize=14, fontweight='bold')
    
    # Column 1: True gradient
    ax = axes[1, 1]
    pic = ax.imshow(true_gy, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂y', fontsize=12, fontweight='bold')
    
    # Column 2: Computed gradient
    ax = axes[1, 2]
    pic = ax.imshow(mls_gy, cmap='RdBu_r', vmin=vmin, vmax=vmax, extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂y (MSE: {mls_error_y.mean():.6f})', fontsize=12, fontweight='bold')
    
    # Column 3: Squared error
    ax = axes[1, 3]
    pic = ax.imshow(mls_ey, cmap='hot', extent=extent, origin='lower', aspect='equal')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=12, fontweight='bold')
    
    plt.suptitle('Gradient Comparison: ∂f/∂y on 64×64 Square Domain', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path_y = save_path.replace('.png', '_grad_y.png')
    plt.savefig(save_path_y, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gradient Y comparison saved to {save_path_y}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"\nStochastic Projection Method:")
    print(f"  ∂f/∂x - MSE: {sp_error_x.mean():.6f}, Max Error: {sp_ex.max():.6f}")
    print(f"  ∂f/∂y - MSE: {sp_error_y.mean():.6f}, Max Error: {sp_ey.max():.6f}")
    print(f"\nMLS-based Finite Difference:")
    print(f"  ∂f/∂x - MSE: {mls_error_x.mean():.6f}, Max Error: {mls_ex.max():.6f}")
    print(f"  ∂f/∂y - MSE: {mls_error_y.mean():.6f}, Max Error: {mls_ey.max():.6f}")
    
    return {
        'sp_mse_x': sp_error_x.mean().item(),
        'sp_mse_y': sp_error_y.mean().item(),
        'mls_mse_x': mls_error_x.mean().item(),
        'mls_mse_y': mls_error_y.mean().item()
    }


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("GRADIENT COMPARISON ON 64x64 SQUARE DOMAIN")
    print("="*60)
    
    # Create 64x64 square domain
    print("\n--- Creating 64x64 Square Domain ---")
    coor, n = create_square_domain(n=64, x_range=(-2, 2), y_range=(-2, 2))
    
    # Compute analytical function values for visualization
    x = coor[:, 0]
    y = coor[:, 1]
    u_sample = analytical_function(x, y)
    
    # Visualize domain
    print("\n--- Visualizing Domain ---")
    visualize_square_domain(coor, n, u_sample, save_path='square_domain_visualization.png')
    
    # Compare gradient methods
    print("\n--- Comparing Gradient Methods ---")
    results = compare_gradients_square(coor, n, save_path='square_gradient_comparison.png')
    
    print("\n" + "="*60)
    print("DONE! Check the generated plots:")
    print("  - square_domain_visualization.png")
    print("  - square_gradient_comparison_grad_x.png")
    print("  - square_gradient_comparison_grad_y.png")
    print("="*60)
