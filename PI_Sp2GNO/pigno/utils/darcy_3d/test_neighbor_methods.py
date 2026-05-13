"""
Compare original vs isotropic neighbor computation methods.
Visualize neighbors at interior and boundary points.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

torch.set_default_dtype(torch.float)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def neighbour_index_original(X_f_train, nr=25, radius=0.0625):
    """Original method - uses raw coordinates for distance computation."""
    zn = torch.zeros([X_f_train.shape[0], nr], dtype=torch.int32).to(device)
    for j in range(X_f_train.shape[0]):
        ngr1 = [j] * nr
        x = X_f_train[j:j+1, :]
        dists = torch.linalg.norm(X_f_train - x, dim=1)
        ngr1_d = torch.where(dists < radius)[0].tolist()
        
        local_dists = dists[ngr1_d]
        sorted_indices = torch.argsort(local_dists)
        ngr1_d = [ngr1_d[i] for i in sorted_indices]
        
        limit = min(len(ngr1_d), nr)
        ngr1[0:limit] = ngr1_d[0:limit]
        zn[j, :] = torch.tensor(ngr1)[0:nr]
    return zn


def neighbour_index_isotropic(X_f_train, nr=500, radius=0.30):
    """
    Isotropic method - normalizes Z coordinate to [0,1] before distance computation.
    
    Key insight: After normalizing Z from [0, 0.2] to [0, 1]:
    - XY spacing: ~0.02
    - Z spacing: 0.25
    
    To capture Z neighbors, we need radius > 0.25.
    But with radius=0.25, there are ~500 neighbors at the same Z level
    before we reach Z neighbors.
    
    Solution: Use larger nr (500) to ensure Z neighbors are included.
    """
    # Normalize Z from [0, 0.2] to [0, 1]
    X_normalized = X_f_train.clone()
    X_normalized[:, 2] = X_f_train[:, 2] / 0.2
    
    zn = torch.zeros([X_f_train.shape[0], nr], dtype=torch.int32).to(device)
    for j in range(X_f_train.shape[0]):
        ngr1 = [j] * nr
        x = X_normalized[j:j+1, :]
        dists = torch.linalg.norm(X_normalized - x, dim=1)
        ngr1_d = torch.where(dists < radius)[0].tolist()
        
        local_dists = dists[ngr1_d]
        sorted_indices = torch.argsort(local_dists)
        ngr1_d = [ngr1_d[i] for i in sorted_indices]
        
        limit = min(len(ngr1_d), nr)
        ngr1[0:limit] = ngr1_d[0:limit]
        zn[j, :] = torch.tensor(ngr1)[0:nr]
    return zn


def visualize_neighbors_comparison(X_f_train, point_indices, point_names, save_path='neighbor_comparison.png'):
    """Visualize neighbors from both methods for given point indices."""
    X_cpu = X_f_train.detach().cpu()
    
    print("Computing original neighbors (nr=25, radius=0.0625)...")
    zn_original = neighbour_index_original(X_f_train, nr=25, radius=0.0625)
    print("Computing isotropic neighbors (nr=500, radius=0.30)...")
    zn_isotropic = neighbour_index_isotropic(X_f_train, nr=500, radius=0.30)
    
    zn_original_cpu = zn_original.detach().cpu().long()
    zn_isotropic_cpu = zn_isotropic.detach().cpu().long()
    
    n_points = len(point_indices)
    fig = plt.figure(figsize=(16, 5 * n_points))
    
    for i, (idx, name) in enumerate(zip(point_indices, point_names)):
        center = X_cpu[idx]
        
        # Original neighbors
        neighbors_orig = X_cpu[zn_original_cpu[idx]]
        unique_z_orig = neighbors_orig[:, 2].unique()
        
        # Isotropic neighbors  
        neighbors_iso = X_cpu[zn_isotropic_cpu[idx]]
        unique_z_iso = neighbors_iso[:, 2].unique()
        
        # Plot original method
        ax1 = fig.add_subplot(n_points, 2, 2*i + 1, projection='3d')
        ax1.scatter(neighbors_orig[:, 0], neighbors_orig[:, 1], neighbors_orig[:, 2], 
                   c='blue', s=30, alpha=0.6, label=f'{len(zn_original_cpu[idx].unique())} neighbors')
        ax1.scatter(center[0], center[1], center[2], c='red', s=150, marker='*', label='Center')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        ax1.set_title(f'ORIGINAL (nr=25, radius=0.0625)\n{name}\nZ levels: {len(unique_z_orig)} {unique_z_orig.numpy().round(3)}')
        ax1.legend(loc='upper left')
        
        # Plot isotropic method - show subset for clarity
        ax2 = fig.add_subplot(n_points, 2, 2*i + 2, projection='3d')
        # Color by Z level
        z_colors = neighbors_iso[:, 2].numpy()
        scatter = ax2.scatter(neighbors_iso[:, 0], neighbors_iso[:, 1], neighbors_iso[:, 2], 
                   c=z_colors, cmap='viridis', s=10, alpha=0.5, label=f'{len(zn_isotropic_cpu[idx].unique())} neighbors')
        ax2.scatter(center[0], center[1], center[2], c='red', s=150, marker='*', label='Center')
        ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
        ax2.set_title(f'ISOTROPIC (nr=500, radius=0.30)\n{name}\nZ levels: {len(unique_z_iso)} {unique_z_iso.numpy().round(3)}')
        ax2.legend(loc='upper left')
        plt.colorbar(scatter, ax=ax2, label='Z coord', shrink=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f'Saved: {save_path}')
    plt.close()


def main():
    sx, sy, sz = 50, 50, 5
    
    gridx = torch.tensor(np.linspace(0, 100, sx), dtype=torch.float)
    gridx = gridx.reshape(1, sx, 1, 1, 1).repeat([1, 1, sy, sz, 1])
    gridy = torch.tensor(np.linspace(0, 100, sy), dtype=torch.float)
    gridy = gridy.reshape(1, 1, sy, 1, 1).repeat([1, sx, 1, sz, 1])
    gridz = torch.tensor(np.linspace(0, 20, sz), dtype=torch.float)
    gridz = gridz.reshape(1, 1, 1, sz, 1).repeat([1, sx, sy, 1, 1])
    grid = torch.cat((gridx, gridy, gridz), dim=-1)
    pos = grid.flatten(1, 3)[0].to(device)
    x_f_train = pos / 100.0
    
    print("=== Grid Info (after /100 normalization) ===")
    print(f"X range: [{x_f_train[:, 0].min():.4f}, {x_f_train[:, 0].max():.4f}]")
    print(f"Y range: [{x_f_train[:, 1].min():.4f}, {x_f_train[:, 1].max():.4f}]")
    print(f"Z range: [{x_f_train[:, 2].min():.4f}, {x_f_train[:, 2].max():.4f}]")
    
    test_points = [
        (25 * 250 + 25 * 5 + 2, 'Interior (x=25, y=25, z=2)'),
        (0 * 250 + 25 * 5 + 2, 'X=0 boundary (x=0, y=25, z=2)'),
        (25 * 250 + 25 * 5 + 0, 'Z=0 boundary (x=25, y=25, z=0)'),
        (0, 'Corner (x=0, y=0, z=0)'),
    ]
    
    point_indices = [p[0] for p in test_points]
    point_names = [p[1] for p in test_points]
    
    print("\n=== Test Points ===")
    for idx, name in test_points:
        coord = x_f_train[idx].cpu().numpy()
        print(f"{name}: idx={idx}, coord=({coord[0]:.4f}, {coord[1]:.4f}, {coord[2]:.4f})")
    
    visualize_neighbors_comparison(x_f_train, point_indices, point_names,
                                   save_path='neighbor_comparison.png')
    
    print("\n=== Neighbor Statistics ===")
    zn_orig = neighbour_index_original(x_f_train, nr=25, radius=0.0625)
    zn_iso = neighbour_index_isotropic(x_f_train, nr=500, radius=0.30)
    
    for idx, name in test_points:
        orig_z_levels = x_f_train[zn_orig[idx].long(), 2].unique()
        iso_z_levels = x_f_train[zn_iso[idx].long(), 2].unique()
        
        print(f"\n{name}:")
        print(f"  Original: {len(zn_orig[idx].unique())} neighbors, Z levels: {orig_z_levels.cpu().numpy().round(4)}")
        print(f"  Isotropic: {len(zn_iso[idx].unique())} neighbors, Z levels: {iso_z_levels.cpu().numpy().round(4)}")


if __name__ == '__main__':
    main()
