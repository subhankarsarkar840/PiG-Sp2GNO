import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

def interpolate_boundary_conditions(coor, left_idx, right_idx, u):
    """
    Interpolates the function values along the left and right edges of the domain.

    Parameters:
        coor (ndarray): Coordinates of the domain, shape [N, 2].
        left_idx (ndarray): Indices of points on the left edge.
        right_idx (ndarray): Indices of points on the right edge.
        u (ndarray): Function values, shape [N,].

    Returns:
        ndarray: Concatenated interpolated tensor, shape [N, 2].
    """
    # Extract the y-coordinates and function values for each edge
    left_y = coor[left_idx, 1]
    right_y = coor[right_idx, 1]
    left_values = u[left_idx]
    right_values = u[right_idx]

    # Sort the y-coordinates and corresponding values for safe interpolation
    left_sorted_idx = np.argsort(left_y)
    right_sorted_idx = np.argsort(right_y)

    left_y = left_y[left_sorted_idx]
    left_values = left_values[left_sorted_idx]
    right_y = right_y[right_sorted_idx]
    right_values = right_values[right_sorted_idx]

    # Create 1D interpolation functions for each edge
    left_interp = interp1d(left_y, left_values, kind='linear', fill_value="extrapolate")
    right_interp = interp1d(right_y, right_values, kind='linear', fill_value="extrapolate")

    # Interpolate the values for all points in the domain
    interpolated_left = left_interp(coor[:, 1])  # Interpolate along y-axis for left edge
    interpolated_right = right_interp(coor[:, 1])  # Interpolate along y-axis for right edge

    # Combine the interpolated values into a single tensor of shape [N, 2]
    interpolated_tensor = np.column_stack((interpolated_left, interpolated_right))

    return interpolated_tensor



def plot_interpolated(coor, interpolated_tensor, index):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    # Channel 0: Interpolated values based on the left edge
    sc0 = axes[0].scatter(coor[:, 0], coor[:, 1], c=interpolated_tensor[:, 0], cmap='viridis', s=10)
    axes[0].set_title('Interpolated Tensor: Left Edge (Channel 0)')
    axes[0].set_xlabel('X-coordinate')
    axes[0].set_ylabel('Y-coordinate')
    plt.colorbar(sc0, ax=axes[0])

    # Channel 1: Interpolated values based on the right edge
    sc1 = axes[1].scatter(coor[:, 0], coor[:, 1], c=interpolated_tensor[:, 1], cmap='viridis', s=10)
    axes[1].set_title('Interpolated Tensor: Right Edge (Channel 1)')
    axes[1].set_xlabel('X-coordinate')
    axes[1].set_ylabel('Y-coordinate')
    plt.colorbar(sc1, ax=axes[1])

    plt.tight_layout()
    plt.show()
    plt.savefig(f'interpolated_tensor_{index}.png')
    plt.close()