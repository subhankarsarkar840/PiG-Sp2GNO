import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os
import sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
print("sys.path includes:", sys.path)
from PI_Sp2GNO.pigno.utils.Darcy_pentagon.darcy_penta_dataset_non_padded_interpolate import DarcyPentagonDataset




# Function to interpolate values along the edge and propagate within perpendicular bounds
def interpolate_edge_values_func(all_positions, edge_positions, edge_values):
    """
    Interpolates values along a given edge and propagates them perpendicularly
    across the domain, setting values outside the region defined by perpendiculars
    from edge endpoints to zero.

    Args:
        all_positions (np.array): Positions of all points in the domain.
        edge_positions (np.array): Positions of points belonging to the current edge.
        edge_values (np.array): Values at the edge points.

    Returns:
        np.array: Interpolated values for all points in the domain, based on the given edge (1D array, shape (N,)).
    """
    # Initialize interpolated values for all points (for a single edge)
    interpolated_values = np.zeros(len(all_positions), dtype=np.float64)

    # Get the  points of the edge and their values
    if len(edge_positions) < 2:
        return interpolated_values  # Handle edges with less than 2 points

    # Calculate the vector along the edge using the first and last sorted edge positions
    edge_vector_unsorted = edge_positions[-1] - edge_positions[0]
    edge_length_unsorted = np.linalg.norm(edge_vector_unsorted)
    edge_vector_normalized_unsorted = edge_vector_unsorted / edge_length_unsorted if edge_length_unsorted > 0 else edge_vector_unsorted

    # Compute parallel distances of boundary points ALONG THIS EDGE (using unsorted edge vector initially)
    boundary_distances_along_edge_unsorted = np.dot(edge_positions - edge_positions[0], edge_vector_normalized_unsorted)

    # Sort edge positions and values based on distances along the edge for interpolation
    sort_indices = np.argsort(boundary_distances_along_edge_unsorted)
    sorted_edge_positions = edge_positions[sort_indices] # Sort edge positions
    sorted_boundary_distances_along_edge = boundary_distances_along_edge_unsorted[sort_indices]
    sorted_edge_values = edge_values[:len(edge_positions)][sort_indices]


    edge_start_point = sorted_edge_positions[0] # Use sorted positions to define start and end points
    edge_end_point = sorted_edge_positions[-1]

    # Recalculate edge vector and length based on sorted start and end points
    edge_vector = edge_end_point - edge_start_point
    edge_length = np.linalg.norm(edge_vector)
    edge_vector_normalized = edge_vector / edge_length if edge_length > 0 else edge_vector


    # Perpendicular vector (rotate by 90 degrees)
    perp_vector = np.array([-edge_vector_normalized[1], edge_vector_normalized[0]])


    # Use interp1d to interpolate values along the parallel direction of the edge
    interpolator = interp1d(sorted_boundary_distances_along_edge, sorted_edge_values, kind='linear', fill_value="extrapolate")

    # Compute parallel distances for all positions relative to this edge
    distances_along_edge = np.dot(all_positions - edge_start_point, edge_vector_normalized)

    # Interpolate values for all points based on their parallel distance
    interpolated_parallel_values = interpolator(distances_along_edge)

    final_interpolated_values = np.zeros(len(all_positions), dtype=np.float64)
    epsilon = 0.0001  # Small tolerance

    if edge_length > 0: # Proceed only if edge has length
        for i, pos in enumerate(all_positions):
            v_point_to_start = pos - edge_start_point
            parallel_dist = np.dot(v_point_to_start, edge_vector_normalized) # Use normalized edge vector

            # Check if the point's projection falls within the edge segment [0, edge_length]
            if (-epsilon <= parallel_dist <= edge_length + epsilon):  # Relaxed condition with epsilon
                final_interpolated_values[i] = interpolated_parallel_values[i] # Interpolate using parallel distance
            else:
                final_interpolated_values[i] = 0.0  # Set to zero outside
    else: # Handle zero length edge (unlikely but for robustness)
        final_interpolated_values[:] = 0.0 # Or perhaps assign edge_values[0] if defined?

    return final_interpolated_values


# Function to sort boundary points by connectivity (Euclidean distance sorting)
def sort_boundary_points_func(boundary_positions):
    sorted_points = [boundary_positions[0]]  # Start with the first point
    remaining_points = set(range(1, len(boundary_positions)))

    sorted_indices = [0]  # Keep track of sorted indices

    while remaining_points:
        last_point = sorted_points[-1]
        distances = np.linalg.norm(boundary_positions[list(remaining_points)] - last_point, axis=1)
        closest_idx = list(remaining_points)[np.argmin(distances)]
        sorted_points.append(boundary_positions[closest_idx])
        sorted_indices.append(closest_idx)
        remaining_points.remove(closest_idx)

    return np.array(sorted_points), np.array(sorted_indices)


# Function to detect edges by tracking changes in direction
def detect_edges_with_original_indices_func(boundary_positions, angle_threshold=np.pi / 8):
    sorted_boundary_positions, sorted_indices = sort_boundary_points_func(boundary_positions)

    edges = []
    current_edge = [sorted_indices[0]]  # Use original index of the first point

    for i in range(1, len(sorted_boundary_positions) - 1):
        # Compute angle between consecutive segments
        v1 = sorted_boundary_positions[i] - sorted_boundary_positions[i - 1]
        v2 = sorted_boundary_positions[i + 1] - sorted_boundary_positions[i]
        if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
            angle = 0 # Handle zero vectors
        else:
            angle = np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))


        if angle > angle_threshold:
            # Direction change detected, start a new edge
            edges.append(current_edge)
            current_edge = [sorted_indices[i]]  # Use original index of the current point
        else:
            # Continue the current edge
            current_edge.append(sorted_indices[i]) # Corrected line: use sorted_indices[i] for continuation.

    # Add the last edge
    current_edge.append(sorted_indices[-1])
    edges.append(current_edge)

    return edges


def interpolate_boundary_edges(pos, BC_flags, u):
    """
    Interpolates boundary edge values across the domain for a given dataset.

    Args:
        dataset: Dataset object containing coor, BC_flags, f_bc, u attributes.

    Returns:
        np.array: Interpolated values array of shape [N, num_edges].
    """
    # Load dataset
    # positions = dataset.coor[0].numpy()
    # BC_flags = dataset.BC_flags[0].numpy()
    # BC_values = dataset.f_bc[0][..., -1].numpy()
    # u = dataset.u[0].numpy()
    positions = pos.numpy()
    BC_flags = BC_flags.numpy()
    u = u.numpy()

    # Extract boundary nodes
    boundary_indices = np.where(BC_flags.squeeze() == 1)[0]
    boundary_positions = positions[boundary_indices]
    boundary_values = u[boundary_indices].squeeze()
    all_positions = positions

    # Detect edges with original indices
    edges = detect_edges_with_original_indices_func(boundary_positions, angle_threshold=np.pi / 8)
    num_edges = len(edges)

    # Initialize interpolated values array with shape [N, num_edges]
    interpolated_values = np.zeros((len(all_positions), num_edges), dtype=np.float64)

    # Assign edge labels for each point in boundary_positions
    edge_labels = -np.ones(len(boundary_positions), dtype=int)
    for edge_label, edge_indices in enumerate(edges):
        for index in edge_indices:
            original_boundary_index = boundary_indices[index] # Get original index in boundary_positions
            boundary_point_index_in_all = np.where((positions == boundary_positions[index]).all(axis=1))[0][0] # Find index of boundary point in all_positions
            boundary_index_in_global_boundary_indices = np.where(boundary_indices == boundary_point_index_in_all)[0][0] # Find index within boundary_indices
            edge_labels[boundary_index_in_global_boundary_indices] = edge_label


    # Loop through edges and interpolate values for each one separately
    for edge_label in np.unique(edge_labels):
        if edge_label == -1:
            continue

        edge_indices_global_boundary = np.where(edge_labels == edge_label)[0] # Indices in boundary_positions
        edge_positions = boundary_positions[edge_indices_global_boundary]
        edge_values = boundary_values[edge_indices_global_boundary]

        edge_interpolated_values = interpolate_edge_values_func(all_positions, edge_positions, edge_values)
        interpolated_values[:, edge_label] = edge_interpolated_values

    # return interpolated_values , boundary_positions, boundary_values, all_positions, edge_labels, num_edges, edges
    return interpolated_values , edge_labels

def plot_interpolated_edges(interpolated_values, boundary_positions, boundary_values, all_positions, edge_labels):
    """
    Plots the boundary values, edge values, and interpolated values for each edge.

    Args:
        interpolated_values (np.array): Interpolated values array [N, num_edges].
        boundary_positions (np.array): Positions of boundary points.
        boundary_values (np.array): Values at boundary points.
        all_positions (np.array): Positions of all points in the domain.
        edge_labels (np.array): Edge label for each boundary point.
        num_edges (int): Number of detected edges.
        edges (list): List of edges (indices).
        global_min (float): Global minimum value for color scaling.
        global_max (float): Global maximum value for color scaling.


    """

    global_min = min(boundary_values.min(), interpolated_values.min())
    global_max = max(boundary_values.max(), interpolated_values.max())
    # Plotting loop - Adjusted for per-edge interpolation
    for edge_label in np.unique(edge_labels):
        if edge_label == -1:
            continue

        edge_indices_global_boundary = np.where(edge_labels == edge_label)[0]
        edge_positions = boundary_positions[edge_indices_global_boundary]
        edge_values = boundary_values[edge_indices_global_boundary]


        fig, ax = plt.subplots(1, 3, figsize=(25, 6))

        # Plot boundary points with values
        scatter1 = ax[0].scatter(
            boundary_positions[:, 0],
            boundary_positions[:, 1],
            c=boundary_values,
            cmap="viridis",
            alpha=0.5,
            vmin=global_min,
            vmax=global_max,
            label="Boundary Points"
        )
        ax[0].set_title("Boundary Values (All Points)")
        ax[0].legend()

        # Plot specific edge points with their boundary values
        scatter2 = ax[1].scatter(
            all_positions[:, 0],
            all_positions[:, 1],
            c="gray",
            alpha=0.5,
            label="All Points"
        )
        scatter2 = ax[1].scatter(
            edge_positions[:, 0],
            edge_positions[:, 1],
            c=edge_values,
            cmap="viridis",
            vmin=global_min,
            vmax=global_max,
            s=40,
            label=f"Edge {edge_label}"
        )
        ax[1].set_title(f"Boundary Values for Edge {edge_label}")
        ax[1].legend()

        # Plot interpolated values across the domain for THIS edge
        scatter3 = ax[2].scatter(
            all_positions[:, 0],
            all_positions[:, 1],
            c=interpolated_values[:, edge_label], # Plotting interpolation from the CURRENT edge
            cmap="viridis",
            s=40,
            vmin=global_min,
            vmax=global_max
        )
        ax[2].set_title(f"Interpolated Values Across Domain (Edge {edge_label}) Bounded by Perpendiculars") # Title adjusted

        # Add a single universal colorbar
        fig.colorbar(scatter3, ax=ax, location="right", label="Values (Boundary and Interpolated)")

        plt.show()
        plt.savefig(f"edge_{edge_label}_interpolated_values.png")
        plt.close()


if __name__ == '__main__':
    
    # Set dataset parameters (example values - adjust as needed)
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-GANO/Darcy/Darcy_DG.mat' # Replace with your actual data path
    os.chdir('/home/subhankar/PI-Sp2GNO/PI_Sp2GNO/pigno') # Correct the os.chdir path
    ntrain = 10
    ntest = 2
    k = 20
    dataset_name = 'darcy_pentagon_interpolated'
    normalized = False
    dist_weighted_laplacian = False

    # Global min and max for color scaling (example values - adjust based on your data range)


    # Load dataset
    dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)

    positions = dataset.coor[0]
    BC_flags = dataset.BC_flags[0]
    u = dataset.u[0]

    boundary_indices = np.where(BC_flags.squeeze() == 1)[0]
    boundary_positions = positions[boundary_indices]
    boundary_values = u[boundary_indices].squeeze()
    all_positions = positions
    # Interpolate boundary edges and get results
    interpolated_values, edge_labels = interpolate_boundary_edges(positions, BC_flags, u)

    # Plot the results
    plot_interpolated_edges(interpolated_values, boundary_positions, boundary_values, all_positions, edge_labels)

    print("Interpolated values shape:", interpolated_values.shape)