"""
Gradient Comparison Script for Darcy Star Domain

This script compares gradient computation methods on an irregular star-shaped domain:
1. Stochastic Projection Method (from gradfree_fun_final.py)
2. Moving Least Squares (MLS) based Finite Difference Method

The comparison uses an analytical test function with known gradients.
"""

import sys
import os
# Add the project root to sys.path so PI_Sp2GNO can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Also add the pigno directory specifically if needed by the script's imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'PI_Sp2GNO/pigno')))

import numpy as np
import time
import torch
import scipy.io
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.io import loadmat
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected

# Set random seeds for reproducibility
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ============================================================================
# Section 1: Load Data and Visualize Domain
# ============================================================================

def load_darcy_star_data(data_path):
    """Load the Darcy Star dataset"""
    mat_contents = loadmat(data_path)
    f_bc = torch.tensor(mat_contents['BC_input_var'], dtype=torch.float)  # (K, N, 3)
    u = torch.tensor(mat_contents['u_field'], dtype=torch.float)  # (K, M)
    coor = torch.tensor(mat_contents['coor'], dtype=torch.float)  # (M, 2)
    BC_flags = mat_contents['IC_flag'].T  # (M, 1)
    
    print(f"Coordinates shape: {coor.shape}")
    print(f"Solution shape: {u.shape}")
    print(f"BC flags shape: {BC_flags.shape}")
    print(f"Number of boundary points: {np.sum(BC_flags == 1)}")
    print(f"Number of interior points: {np.sum(BC_flags == 0)}")
    
    return coor, u, BC_flags, f_bc


def visualize_domain(coor, u_sample, BC_flags, save_path='domain_visualization.png'):
    """Visualize the Darcy Star domain and a sample solution"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    X = coor[:, 0].numpy()
    Y = coor[:, 1].numpy()
    
    # Plot 1: Domain points colored by BC flag
    ax = axes[0]
    interior_mask = BC_flags.flatten() == 0
    boundary_mask = BC_flags.flatten() == 1
    ax.scatter(X[interior_mask], Y[interior_mask], c='blue', s=1, label='Interior', alpha=0.5)
    ax.scatter(X[boundary_mask], Y[boundary_mask], c='red', s=5, label='Boundary')
    ax.set_title('Domain Points', fontsize=14, fontweight='bold')
    ax.legend()
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Plot 2: Sample PDE solution using triangulation
    ax = axes[1]
    triang = mtri.Triangulation(X, Y)
    
    # Mask bad triangles
    flat_mask = mtri.TriAnalyzer(triang).get_flat_tri_mask()
    center_x, center_y = np.mean(X), np.mean(Y)
    radius = 1.01
    circle_mask = np.array([
        np.all(np.sqrt((X[tri] - center_x) ** 2 + (Y[tri] - center_y) ** 2) < radius)
        for tri in triang.triangles
    ])
    final_mask = flat_mask | circle_mask
    triang.set_mask(final_mask)
    
    u_np = u_sample.numpy()
    pic = ax.tripcolor(triang, u_np, cmap='RdBu_r', shading='gouraud')
    plt.colorbar(pic, ax=ax)
    ax.set_title('Sample PDE Solution', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Plot 3: Zoom into the star shape to show irregular grid
    ax = axes[2]
    ax.scatter(X, Y, c='blue', s=2, alpha=0.5)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_title('Grid Structure (zoomed)', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Domain visualization saved to {save_path}")
    
    return triang


# ============================================================================
# Section 2: Define Analytical Test Function with Known Gradients
# ============================================================================

def analytical_function(x, y):
    """
    Analytical test function: f(x,y) = sin(x) * cos(y) + x^2 - y^2
    
    This function is chosen because:
    - It has smooth, well-defined gradients everywhere
    - It captures both trigonometric and polynomial variations
    - The gradients are easy to compute analytically
    """
    return torch.sin(x) * torch.cos(y) + x**2 - y**2


def analytical_gradient_x(x, y):
    """Analytical partial derivative: df/dx = cos(x) * cos(y) + 2x"""
    return torch.cos(x) * torch.cos(y) + 2*x


def analytical_gradient_y(x, y):
    """Analytical partial derivative: df/dy = -sin(x) * sin(y) - 2y"""
    return -torch.sin(x) * torch.sin(y) - 2*y


# ============================================================================
# Section 3: Stochastic Projection Method (from gradfree_fun_final.py)
# ============================================================================

class StochasticProjectionGradient:
    """
    Gradient computation using Stochastic Projection Method
    Based on the gradientfree class from gradfree_fun_final.py
    """
    
    def __init__(self, nr=16, radius=0.0750):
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
        
        Args:
            coor: Coordinates tensor of shape [N, 2]
            u: Function values tensor of shape [N, 1]
        
        Returns:
            grad: Gradient tensor of shape [N, 2] (grad_x, grad_y)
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
    
    For irregular grids like the star-shaped domain, traditional finite differences
    don't work. MLS-FD constructs local polynomial approximations using weighted
    least squares, which naturally handles irregular point distributions.
    
    This is essentially a more general form of finite difference that:
    1. Uses k-nearest neighbors instead of structured grid neighbors
    2. Fits a local polynomial (linear for gradients)
    3. Uses distance-based weighting for better accuracy
    """
    
    def __init__(self, k=12):
        self.k = k
    
    def find_knn(self, coor):
        """Find k-nearest neighbors using torch_geometric"""
        edge_index = knn_graph(coor, k=self.k, loop=False)
        return edge_index
    
    def compute_gradient(self, coor, u):
        """
        Compute gradients using MLS-based finite difference
        
        For each point i, we solve the weighted least squares problem:
        min sum_j w_j * (u_j - (a + b*(x_j-x_i) + c*(y_j-y_i)))^2
        
        where w_j = 1/d_j^2 (inverse distance weighting)
        
        The gradient is then [b, c]
        
        Args:
            coor: Coordinates tensor of shape [N, 2]
            u: Function values tensor of shape [N, 1]
        
        Returns:
            grad: Gradient tensor of shape [N, 2] (grad_x, grad_y)
        """
        N = coor.shape[0]
        device = coor.device
        
        # Find k-nearest neighbors
        # dist_matrix: [N, N]
        dist_matrix = torch.cdist(coor, coor, p=2)
        
        # Get k nearest neighbors for each point (excluding self)
        _, knn_indices = torch.topk(dist_matrix, k=self.k+1, largest=False, dim=1)
        knn_indices = knn_indices[:, 1:]  # Exclude self (index 0 is self with dist 0)
        
        # Initialize gradient tensor
        grad = torch.zeros(N, 2, device=device)
        
        for i in range(N):
            # Get neighbor indices
            neighbors = knn_indices[i]
            
            # Get neighbor coordinates relative to point i
            x_i = coor[i, 0]
            y_i = coor[i, 1]
            
            dx = coor[neighbors, 0] - x_i  # [k]
            dy = coor[neighbors, 1] - y_i  # [k]
            du = u[neighbors, 0] - u[i, 0]  # [k]
            
            # Compute weights (inverse distance squared)
            dist = torch.sqrt(dx**2 + dy**2 + 1e-10)
            weights = 1.0 / (dist**2 + 1e-10)
            
            # Build weighted least squares system for linear fit
            # u(x,y) ≈ a + b*(x-x_i) + c*(y-y_i)
            # We want to find [b, c] (the gradient)
            
            # Weighted design matrix A and weighted RHS b
            W = torch.diag(weights)
            A = torch.stack([dx, dy], dim=1)  # [k, 2]
            b_vec = du  # [k]
            
            # Solve weighted least squares: (A^T W A) x = A^T W b
            AtWA = A.T @ W @ A  # [2, 2]
            AtWb = A.T @ W @ b_vec  # [2]
            
            # Add regularization for stability
            AtWA = AtWA + 1e-8 * torch.eye(2, device=device)
            
            # Solve for gradient
            try:
                grad_i = torch.linalg.solve(AtWA, AtWb)
            except:
                # Fallback: use pseudo-inverse
                grad_i = torch.linalg.lstsq(AtWA, AtWb.unsqueeze(1)).solution.squeeze()
            
            grad[i] = grad_i
        
        return grad


# ============================================================================
# Section 5: Main Comparison Function
# ============================================================================

def compare_gradients(coor, BC_flags, save_path='gradient_comparison.png'):
    """
    Compare gradient computation methods using an analytical test function
    """
    # Get interior points only (where gradients are computed in the training)
    interior_mask = BC_flags.flatten() == 0
    coor_int = coor[interior_mask].to(device)
    
    print(f"\nComputing gradients on {coor_int.shape[0]} interior points")
    
    # Compute analytical function values and true gradients
    x = coor_int[:, 0]
    y = coor_int[:, 1]
    
    u = analytical_function(x, y).unsqueeze(1)  # [N, 1]
    true_grad_x = analytical_gradient_x(x, y)
    true_grad_y = analytical_gradient_y(x, y)
    
    print(f"Function values range: [{u.min():.4f}, {u.max():.4f}]")
    print(f"True gradient x range: [{true_grad_x.min():.4f}, {true_grad_x.max():.4f}]")
    print(f"True gradient y range: [{true_grad_y.min():.4f}, {true_grad_y.max():.4f}]")
    
    # Method 1: Stochastic Projection
    print("\n--- Computing gradients using Stochastic Projection Method ---")
    sp_grad_computer = StochasticProjectionGradient(nr=12, radius=0.15)  # Increased radius for better coverage
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sp_start = time.perf_counter()
    sp_grad = sp_grad_computer.compute_gradient(coor_int, u)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sp_time = time.perf_counter() - sp_start
    sp_grad_x = sp_grad[:, 0]
    sp_grad_y = sp_grad[:, 1]
    
    sp_error_x = (sp_grad_x - true_grad_x)**2
    sp_error_y = (sp_grad_y - true_grad_y)**2
    print(f"SP Gradient x MSE: {sp_error_x.mean():.6f}")
    print(f"SP Gradient y MSE: {sp_error_y.mean():.6f}")
    
    # Method 2: MLS-based Finite Difference
    print("\n--- Computing gradients using MLS-FD Method ---")
    mls_grad_computer = MLSFiniteDifference(k=12)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    mls_start = time.perf_counter()
    mls_grad = mls_grad_computer.compute_gradient(coor_int, u)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    mls_time = time.perf_counter() - mls_start
    mls_grad_x = mls_grad[:, 0]
    mls_grad_y = mls_grad[:, 1]
    
    mls_error_x = (mls_grad_x - true_grad_x)**2
    mls_error_y = (mls_grad_y - true_grad_y)**2
    print(f"MLS-FD Gradient x MSE: {mls_error_x.mean():.6f}")
    print(f"MLS-FD Gradient y MSE: {mls_error_y.mean():.6f}")
    
    # ========================================================================
    # Create comparison plot
    # ========================================================================
    
    # Move to CPU for plotting
    X = coor_int[:, 0].cpu().numpy()
    Y = coor_int[:, 1].cpu().numpy()
    
    # Function values for the first column
    u_np = u.squeeze().cpu().numpy()
    
    true_gx = true_grad_x.cpu().numpy()
    true_gy = true_grad_y.cpu().numpy()
    sp_gx = sp_grad_x.cpu().numpy()
    sp_gy = sp_grad_y.cpu().numpy()
    mls_gx = mls_grad_x.cpu().numpy()
    mls_gy = mls_grad_y.cpu().numpy()
    sp_ex = sp_error_x.cpu().numpy()
    sp_ey = sp_error_y.cpu().numpy()
    mls_ex = mls_error_x.cpu().numpy()
    mls_ey = mls_error_y.cpu().numpy()
    
    # Create figure for gradient_x comparison using scatter plots
    # 4 columns: Function, True Gradient, Computed Gradient, Squared Error
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    
    # Point size for scatter plots - large enough to look like continuous image
    s = 25
    
    # Row 1: Stochastic Projection - Gradient X
    vmin_f, vmax_f = u_np.min(), u_np.max()
    vmin, vmax = true_gx.min(), true_gx.max()
    
    # Column 0: Function f(x,y)
    ax = axes[0, 0]
    pic = ax.scatter(X, Y, c=u_np, cmap='RdBu_r', s=s, vmin=vmin_f, vmax=vmax_f)
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_ylabel('Stochastic Projection', fontsize=14, fontweight='bold')
    
    # Column 1: True Gradient
    ax = axes[0, 1]
    pic = ax.scatter(X, Y, c=true_gx, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂x', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 2: Computed Gradient
    ax = axes[0, 2]
    pic = ax.scatter(X, Y, c=sp_gx, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂x (MSE: {sp_error_x.mean():.4f})', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 3: Squared Error
    ax = axes[0, 3]
    pic = ax.scatter(X, Y, c=sp_ex, cmap='hot', s=s)
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Row 2: MLS-FD - Gradient X
    # Column 0: Function f(x,y)
    ax = axes[1, 0]
    pic = ax.scatter(X, Y, c=u_np, cmap='RdBu_r', s=s, vmin=vmin_f, vmax=vmax_f)
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_ylabel('MLS-FD', fontsize=14, fontweight='bold')
    
    # Column 1: True Gradient
    ax = axes[1, 1]
    pic = ax.scatter(X, Y, c=true_gx, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂x', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 2: Computed Gradient
    ax = axes[1, 2]
    pic = ax.scatter(X, Y, c=mls_gx, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂x (MSE: {mls_error_x.mean():.4f})', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 3: Squared Error
    ax = axes[1, 3]
    pic = ax.scatter(X, Y, c=mls_ex, cmap='hot', s=s)
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    plt.suptitle('Gradient Comparison: ∂f/∂x', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path_x = save_path.replace('.png', '_grad_x.png')
    plt.savefig(save_path_x, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nGradient X comparison saved to {save_path_x}")
    
    # Create figure for gradient_y comparison using scatter plots
    # 4 columns: Function, True Gradient, Computed Gradient, Squared Error
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    
    vmin, vmax = true_gy.min(), true_gy.max()
    
    # Row 1: Stochastic Projection - Gradient Y
    # Column 0: Function f(x,y)
    ax = axes[0, 0]
    pic = ax.scatter(X, Y, c=u_np, cmap='RdBu_r', s=s, vmin=vmin_f, vmax=vmax_f)
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_ylabel('Stochastic Projection', fontsize=14, fontweight='bold')
    
    # Column 1: True Gradient
    ax = axes[0, 1]
    pic = ax.scatter(X, Y, c=true_gy, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂y', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 2: Computed Gradient
    ax = axes[0, 2]
    pic = ax.scatter(X, Y, c=sp_gy, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂y (MSE: {sp_error_y.mean():.4f})', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 3: Squared Error
    ax = axes[0, 3]
    pic = ax.scatter(X, Y, c=sp_ey, cmap='hot', s=s)
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Row 2: MLS-FD - Gradient Y
    # Column 0: Function f(x,y)
    ax = axes[1, 0]
    pic = ax.scatter(X, Y, c=u_np, cmap='RdBu_r', s=s, vmin=vmin_f, vmax=vmax_f)
    plt.colorbar(pic, ax=ax)
    ax.set_title('f(x,y) = sin(x)cos(y) + x² - y²', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.set_ylabel('MLS-FD', fontsize=14, fontweight='bold')
    
    # Column 1: True Gradient
    ax = axes[1, 1]
    pic = ax.scatter(X, Y, c=true_gy, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title('True ∂f/∂y', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 2: Computed Gradient
    ax = axes[1, 2]
    pic = ax.scatter(X, Y, c=mls_gy, cmap='RdBu_r', s=s, vmin=vmin, vmax=vmax)
    plt.colorbar(pic, ax=ax)
    ax.set_title(f'Computed ∂f/∂y (MSE: {mls_error_y.mean():.4f})', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    # Column 3: Squared Error
    ax = axes[1, 3]
    pic = ax.scatter(X, Y, c=mls_ey, cmap='hot', s=s)
    plt.colorbar(pic, ax=ax)
    ax.set_title('Squared Error', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    
    plt.suptitle('Gradient Comparison: ∂f/∂y', 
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

    sp_mse_x = sp_error_x.mean().item()
    sp_mse_y = sp_error_y.mean().item()
    mls_mse_x = mls_error_x.mean().item()
    mls_mse_y = mls_error_y.mean().item()

    print("\n" + "="*60)
    print("ACCURACY AND SPEED COMPARISON")
    print("="*60)
    header = f"{'Method':<30} {'MSE_x':>12} {'MSE_y':>12} {'MSE_mean':>12} {'Time(s)':>12}"
    print(header)
    print("-" * len(header))
    sp_mse_mean = (sp_mse_x + sp_mse_y) / 2
    mls_mse_mean = (mls_mse_x + mls_mse_y) / 2
    print(f"{'Stochastic Projection':<30} {sp_mse_x:>12.6f} {sp_mse_y:>12.6f} {sp_mse_mean:>12.6f} {sp_time:>12.4f}")
    print(f"{'MLS-FD':<30} {mls_mse_x:>12.6f} {mls_mse_y:>12.6f} {mls_mse_mean:>12.6f} {mls_time:>12.4f}")

    if sp_mse_mean > 0:
        acc_improvement_pct = ((sp_mse_mean - mls_mse_mean) / sp_mse_mean) * 100.0
    else:
        acc_improvement_pct = float('inf')
    speed_ratio = mls_time / sp_time if sp_time > 0 else float('inf')
    print(
        f"\nMLS-FD method is {acc_improvement_pct:.1f}% more accurate than "
        f"Stochastic Projection while being {speed_ratio:.2f}x slower."
    )
    
    return {
        'sp_mse_x': sp_mse_x,
        'sp_mse_y': sp_mse_y,
        'sp_time_s': sp_time,
        'mls_mse_x': mls_mse_x,
        'mls_mse_y': mls_mse_y,
        'mls_time_s': mls_time
    }


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    # Data path relative to this script's directory
    script_dir = os.path.dirname(__file__)
    data_path = os.path.abspath(os.path.join(script_dir, '..', 'raw_data/PI-DCON/Darcy_star/Darcy_star.mat'))
    
    # Check if data exists
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Please ensure the Darcy_star.mat file is in the correct location.")
        sys.exit(1)
    
    print("="*60)
    print("GRADIENT COMPARISON ON DARCY STAR DOMAIN")
    print("="*60)
    
    # Load data
    print("\n--- Loading Darcy Star Data ---")
    coor, u, BC_flags, f_bc = load_darcy_star_data(data_path)
    
    # Visualize domain with sample 0
    print("\n--- Visualizing Domain ---")
    triang = visualize_domain(coor, u[0], BC_flags, save_path='domain_visualization.png')
    
    # Compare gradient methods
    print("\n--- Comparing Gradient Methods ---")
    results = compare_gradients(coor, BC_flags, save_path='gradient_comparison.png')
    
    print("\n" + "="*60)
    print("DONE! Check the generated plots:")
    print("  - domain_visualization.png")
    print("  - gradient_comparison_grad_x.png")
    print("  - gradient_comparison_grad_y.png")
    print("="*60)
