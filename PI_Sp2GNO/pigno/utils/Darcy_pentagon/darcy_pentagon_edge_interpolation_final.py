import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

# Assuming 'DarcyPentagonDataset' is defined in your 'pigno' directory
# Updated import path as requested
from utils.Darcy_pentagon.darcy_penta_dataset_non_padded import DarcyPentagonDataset
 

# Function to interpolate values along the edge and propagate them perpendicularly across the whole domain
def interpolate_edge_values_func(all_positions, edge_positions, edge_values):
    """
    Interpolates values along a given edge and propagates them perpendicularly
    across the entire domain, excluding the extreme endpoints from the interpolation
    and using the values of the second and second-to-last points for filling
    outside the edge's parallel projection range.

    Args:
        all_positions (np.array): Positions of all points in the domain.
        edge_positions (np.array): Positions of points belonging to the current edge.
        edge_values (np.array): Values at the edge points.

    Returns:
        np.array: Interpolated values for all points in the domain, based on the given edge (1D array, shape (N,)).
    """
    # Initialize interpolated values for all points (for a single edge)
    interpolated_values = np.zeros(len(all_positions), dtype=np.float64)

    # Get the points of the edge and their values
    if len(edge_positions) < 2:
        return interpolated_values  # Handle edges with less than 2 points

    # Calculate the vector along the edge using the first and last sorted edge positions
    # We need to sort edge_positions temporarily to find the true geometric endpoints
    # This is a potential source of error if edge_positions is not already ordered along the edge
    # Let's rely on the sorting done in detect_edges_with_original_indices_func
    # assuming edge_positions passed here are already in a somewhat sequential order for the edge

    # A more robust way might be to find the two points in edge_positions that are furthest apart
    # However, given the context of edge detection, assuming sequential points is more likely.
    # Let's stick to using the first and last points of the provided edge_positions for simplicity
    # and consistency with the previous working version.

    edge_start_point = edge_positions[0]
    edge_end_point = edge_positions[-1]
    edge_values_for_interp = edge_values[:len(edge_positions)]  # Use available values

    # Calculate the vector along the edge and normalize it
    edge_vector = edge_end_point - edge_start_point
    edge_length = np.linalg.norm(edge_vector)
    edge_vector_normalized = edge_vector / edge_length if edge_length > 0 else edge_vector


    # Perpendicular vector (rotate by 90 degrees)
    perp_vector = np.array([-edge_vector_normalized[1], edge_vector_normalized[0]])

    # Compute parallel distances of boundary points ALONG THIS EDGE
    # Use edge_positions for interpolation points, relative to edge_start_point
    boundary_distances_along_edge = np.dot(edge_positions - edge_start_point, edge_vector_normalized)

    # Sort edge positions and values based on distances along the edge for proper interpolation
    sort_indices = np.argsort(boundary_distances_along_edge)
    # We already have edge_positions sorted conceptually from the edge detection,
    # but sorting again based on parallel distance ensures interp1d works correctly
    sorted_boundary_distances_along_edge = boundary_distances_along_edge[sort_indices]
    sorted_edge_values = edge_values_for_interp[sort_indices]

    # Use interp1d to interpolate values along the parallel direction of the edge
    # Ensure sorted_boundary_distances_along_edge has unique values for interp1d
    unique_distances, unique_indices = np.unique(sorted_boundary_distances_along_edge, return_index=True)

    # Define the points to use for interpolation (excluding the first and last unique points)
    # Handle cases with fewer than 3 unique points
    if len(unique_indices) >= 3:
        # Exclude the first and last unique distance and corresponding values for interpolation
        interp_distances = unique_distances[1:-1]
        interp_values = sorted_edge_values[unique_indices][1:-1]
    elif len(unique_indices) == 2:
        # If only two unique points, interpolation is not well-defined after removing endpoints, return zeros
        # As per the request to remove the two extreme points, if only two exist, we cannot interpolate.
         return interpolated_values
    elif len(unique_indices) == 1:
        # If only one unique point, interpolation is not well-defined, return zeros
        return interpolated_values
    else:
        # Should not happen if len(edge_positions) >= 2 check passes
        return interpolated_values


    # Define fill values based on the values at the first and second-to-last original unique distances
    # This logic now applies to the *original* unique_indices before slicing for interpolation
    if len(unique_indices) >= 2:
        # Use the value at the first unique distance for fill_value_before
        fill_value_before = sorted_edge_values[unique_indices[0]]
        if len(unique_indices) >= 3:
             # Use the value at the second to last unique distance for the upper bound fill value
            fill_value_after = sorted_edge_values[unique_indices[-2]]
        else:
            # If only two unique points, use the last point's value as fallback for fill_value_after
            fill_value_after = sorted_edge_values[unique_indices[-1]]
    elif len(unique_indices) == 1:
        # If only one unique point, use its value for both fill values
        fill_value_before = sorted_edge_values[unique_indices[0]]
        fill_value_after = sorted_edge_values[unique_indices[0]]
    else:
        # Should not happen if len(edge_positions) >= 2 check passes, but for robustness
        fill_value_before = 0.0
        fill_value_after = 0.0


    # Use interp_distances and interp_values for interpolation, and specified fill values
    interpolator = interp1d(interp_distances, interp_values, kind='linear',
                            fill_value=(fill_value_before, fill_value_after), bounds_error=False)


    # Compute parallel distances for all positions relative to this edge
    distances_along_edge = np.dot(all_positions - edge_start_point, edge_vector_normalized)

    # Interpolate values for all points based on their parallel distance
    # Using bounds_error=False in interp1d handles points outside the interpolation range
    interpolated_parallel_values = interpolator(distances_along_edge)

    # Assign these interpolated values to all points (constant in perpendicular direction)
    # The interpolation now extends across the whole domain based on parallel distance
    final_interpolated_values = interpolated_parallel_values # Use interpolated values directly

    return final_interpolated_values


# Function to sort boundary points by connectivity (Euclidean distance sorting)
def sort_boundary_points_func(boundary_positions):
    """
    Sorts boundary points based on Euclidean distance to create a connected sequence.

    Args:
        boundary_positions (np.array): Array of boundary point positions.

    Returns:
        tuple: A tuple containing:
            - np.array: Sorted boundary positions.
            - np.array: Original indices of the sorted boundary points.
    """
    if len(boundary_positions) == 0:
        return np.array([]), np.array([])

    sorted_points = [boundary_positions[0]]  # Start with the first point
    remaining_points_indices = set(range(1, len(boundary_positions)))

    sorted_indices = [0]  # Keep track of sorted indices (relative to boundary_positions)

    while remaining_points_indices:
        last_point = sorted_points[-1]
        # Get positions of remaining points
        remaining_positions = boundary_positions[list(remaining_points_indices)]
        distances = np.linalg.norm(remaining_positions - last_point, axis=1)
        closest_relative_idx = np.argmin(distances)
        # Get the original index from the remaining_points_indices set
        closest_original_idx = list(remaining_points_indices)[closest_relative_idx]

        sorted_points.append(boundary_positions[closest_original_idx])
        sorted_indices.append(closest_original_idx)
        remaining_points_indices.remove(closest_original_idx)

    return np.array(sorted_points), np.array(sorted_indices)


# Function to detect edges by tracking changes in direction and exclude corner points
def detect_edges_with_original_indices_func(boundary_positions, angle_threshold=np.pi / 8):
    """
    Detects edges in a sequence of boundary points by identifying sharp changes in direction,
    and excludes the corner points (where angle changes) from the edge definitions.
    Handles closed loops.

    Args:
        boundary_positions (np.array): Sorted array of boundary point positions.
        angle_threshold (float): Angle threshold (in radians) to consider a change in direction as a new edge.

    Returns:
        list: A list of lists, where each inner list contains the original indices
              (relative to the input boundary_positions) of points belonging to an edge,
              EXCLUDING the corner points.
    """
    sorted_boundary_positions, sorted_original_indices = sort_boundary_points_func(boundary_positions)

    num_points = len(sorted_boundary_positions)
    if num_points < 2:
        return [] # No edges if less than 2 points

    # Create a wrapped list of sorted positions to handle the closed loop for angle calculations
    wrapped_positions = np.vstack([sorted_boundary_positions[-1:], sorted_boundary_positions, sorted_boundary_positions[:1]])

    corner_indices_in_sorted = set() # Use a set for efficient lookups
    # Identify indices of corner points in the sorted sequence
    for i in range(num_points):
        p_prev = wrapped_positions[i]
        p_curr = wrapped_positions[i + 1]
        p_next = wrapped_positions[i + 2]

        v1 = p_curr - p_prev
        v2 = p_next - p_curr

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            angle = 0 # Handle zero vectors
        else:
            dot_product = np.dot(v1, v2)
            angle = np.arccos(np.clip(dot_product / (norm_v1 * norm_v2), -1.0, 1.0))

        if angle > angle_threshold:
            # The index i corresponds to the point p_prev in the angle calculation.
            # The corner point is p_curr, which is at index i+1 in wrapped_positions,
            # but corresponds to index i in the original sorted_boundary_positions.
            corner_indices_in_sorted.add(i) # Index in the original sorted_boundary_positions

    edges = []
    current_edge_original_indices = []

    # Iterate through the sorted original indices and build edges
    # Include points that are NOT corner points
    for i, original_idx in enumerate(sorted_original_indices):
        # Check if the current index in the sorted sequence is a corner point
        if i not in corner_indices_in_sorted:
            current_edge_original_indices.append(original_idx)
        else:
            # This index is a corner point, so the current edge ends here
            if current_edge_original_indices: # If the current edge is not empty
                edges.append(current_edge_original_indices)
            current_edge_original_indices = [] # Start a new potential edge after the corner point

    # Add the last accumulated edge if it's not empty
    if current_edge_original_indices:
        edges.append(current_edge_original_indices)

    # Filter out any empty edge lists
    edges = [edge for edge in edges if edge]

    # Special handling for the closed loop where the last segment connects to the first
    # If the last point of the last edge and the first point of the first edge
    # are consecutive in the original sorted sequence (considering wrap-around)
    # AND they are not corner points, they belong to the same edge.
    if len(edges) > 1:
        last_edge_last_original_idx = edges[-1][-1]
        first_edge_first_original_idx = edges[0][0]

        idx_in_sorted_last = sorted_original_indices.tolist().index(last_edge_last_original_idx)
        idx_in_sorted_first = sorted_original_indices.tolist().index(first_edge_first_original_idx)

        # Check if they are consecutive in the original sorted sequence (considering wrap-around)
        # AND if the point *between* them (the corner point) is in the excluded set
        if (idx_in_sorted_last + 1) % num_points == idx_in_sorted_first and idx_in_sorted_first in corner_indices_in_sorted:
             # This condition seems reversed. We want to merge if the points *are* consecutive
             # and the point *at* the corner index is excluded.
             # Let's re-evaluate the condition for merging.
             # If the last point of the last edge is immediately followed by the first point
             # of the first edge in the sorted sequence (considering wrap-around),
             # and the point at the corner index (which is idx_in_sorted_first) was excluded,
             # then these two edges should be merged.

             # Check if the point at idx_in_sorted_first is a corner point
             if idx_in_sorted_first in corner_indices_in_sorted:
                 # Check if the point before idx_in_sorted_first (considering wrap-around)
                 # is the last point of the last edge.
                 idx_before_first = (idx_in_sorted_first - 1 + num_points) % num_points
                 if sorted_original_indices[idx_before_first] == last_edge_last_original_idx:
                     # Merge the last edge with the first edge
                     merged_edge = edges[-1] + edges[0]
                     edges = edges[0:-1] # Remove the last edge
                     edges[0] = merged_edge # Replace the first edge with the merged edge


    return edges


def interpolate_boundary_edges_non_perpendicular(positions, BC_flags, u):
    """
    Interpolates boundary edge values across the domain for given position, BC_flags, and u data.

    Args:
        positions (np.array): Positions of all points in the domain [N, 2].
        BC_flags (np.array): Boundary flags for all points [N, 1] (1 for boundary).
        u (np.array): Solution values for all points [N, 1] (used for boundary values here).


    Returns:
        tuple: A tuple containing:
            - np.array: Interpolated values array of shape [N, num_edges].
                        Returns an empty array if no boundary points are found or no edges are detected.
            - np.array: Edge labels for boundary points (indices relative to boundary_positions).
                        Returns an empty array if no boundary points is found.
    """
    # Extract boundary nodes
    boundary_indices_in_all_positions = np.where(BC_flags.squeeze() == 1)[0]

    if len(boundary_indices_in_all_positions) == 0:
        print("No boundary points found in the dataset.")
        return np.array([]), np.array([]) # Return empty arrays if no boundary points

    boundary_positions = positions[boundary_indices_in_all_positions]
    boundary_values = u[boundary_indices_in_all_positions].squeeze() # Use u for boundary values
    all_positions = positions # all_positions is the same as the input positions

    # Detect edges with original indices (indices relative to boundary_positions), excluding corner points
    edges_relative_indices = detect_edges_with_original_indices_func(boundary_positions, angle_threshold=np.pi / 8)

    if not edges_relative_indices:
        print("No edges detected in the boundary.")
        return np.array([]), np.array([]) # Return empty arrays if no edges

    num_edges = len(edges_relative_indices)

    # Initialize interpolated values array with shape [N, num_edges]
    interpolated_values = np.zeros((len(all_positions), num_edges), dtype=np.float64)

    # Assign edge labels for each point in boundary_positions
    # This mapping is needed to group boundary_positions and boundary_values by edge
    # Note: edge_labels will now only be assigned to points that are part of the detected edges (excluding corners)
    edge_labels = -np.ones(len(boundary_positions), dtype=int)
    for edge_label, edge_relative_indices in enumerate(edges_relative_indices):
        for relative_index in edge_relative_indices:
             # relative_index is the index within the boundary_positions array
             edge_labels[relative_index] = edge_label


    # Loop through edges and interpolate values for each one separately
    for edge_label in range(num_edges): # Iterate through detected edge labels
        # Get the indices in boundary_positions that belong to the current edge_label
        edge_indices_in_boundary_positions = np.where(edge_labels == edge_label)[0]

        if len(edge_indices_in_boundary_positions) == 0:
            continue # Skip if no points assigned to this edge label (shouldn't happen with correct logic)

        # Get the positions and values for the current edge
        current_edge_positions = boundary_positions[edge_indices_in_boundary_positions]
        current_edge_values = boundary_values[edge_indices_in_boundary_positions]

        # Perform interpolation for the current edge
        # interpolate_edge_values_func will now receive edge_positions and edge_values
        # that do NOT include the original corner points.
        edge_interpolated_values = interpolate_edge_values_func(all_positions, current_edge_positions, current_edge_values)

        # Store the interpolated values for this edge in the corresponding column
        interpolated_values[:, edge_label] = edge_interpolated_values

    return interpolated_values, edge_labels # Return edge_labels as well


def plot_interpolated_edges_non_perpendicular(interpolated_values, positions, BC_flags, u):
    """
    Plots the boundary values, edge values, and interpolated values for each edge.

    Args:
        interpolated_values (np.array): Interpolated values array [N, num_edges].
        positions (np.array): Positions of all points in the domain [N, 2].
        BC_flags (np.array): Boundary flags for all points [N, 1] (1 for boundary).
        u (np.array): Solution values for all points [N, 1] (used for boundary values).
        global_min (float): Global minimum value for color scaling.
        global_max (float): Global maximum value for color scaling.
    """
    if interpolated_values.size == 0:
        print("No interpolated values to plot.")
        return

    # Re-extract necessary data for plotting (redundant if passed directly, but kept for clarity)
    boundary_indices = np.where(BC_flags.squeeze() == 1)[0]
    boundary_positions = positions[boundary_indices]
    boundary_values = u[boundary_indices].squeeze()
    all_positions = positions
    global_min = min(boundary_values.min(), interpolated_values.min())
    global_max = max(boundary_values.max(), interpolated_values.max())

    # Re-detect edges and assign labels for plotting (using the modified function)
    edges_relative_indices = detect_edges_with_original_indices_func(boundary_positions, angle_threshold=np.pi / 8)
    edge_labels = -np.ones(len(boundary_positions), dtype=int)
    for edge_label, edge_relative_indices in enumerate(edges_relative_indices):
         for relative_index in edge_relative_indices:
             edge_labels[relative_index] = edge_label

    num_edges = interpolated_values.shape[1]


    # Plotting loop - Adjusted for per-edge interpolation
    for edge_label in range(num_edges):
        # Get the indices in boundary_positions that belong to the current edge_label
        edge_indices_in_boundary_positions = np.where(edge_labels == edge_label)[0]

        if len(edge_indices_in_boundary_positions) == 0:
            continue

        # Get the positions and values for the current edge for plotting
        current_edge_positions = boundary_positions[edge_indices_in_boundary_positions]
        current_edge_values = boundary_values[edge_indices_in_boundary_positions]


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
            current_edge_positions[:, 0],
            current_edge_positions[:, 1],
            c=current_edge_values,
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
        # Updated title to reflect interpolation across the whole domain
        ax[2].set_title(f"Interpolated Values Across Domain (Edge {edge_label})")

        # Add a single universal colorbar
        fig.colorbar(scatter3, ax=ax, location="right", label="Values (Boundary and Interpolated)")

        plt.show()
        # Save the figure
        plt.savefig(f'./edges_non_perpendicular_{edge_label}.png')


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

    # Global min and max for color scaling (example values - adjust based on your actual dataset values)
    # You might need to calculate these based on your actual dataset values
    global_min = -2
    global_max = 2


    # Load dataset
    dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)

    # Extract necessary data from the dataset
    index =7
    positions = dataset.coor[index].numpy()
    BC_flags = dataset.BC_flags[index].numpy()
    u = dataset.u[index].numpy() # Using u for boundary values

    # Interpolate boundary edges and get results
    # Pass the extracted data directly to the function
    interpolated_values, edge_labels = interpolate_boundary_edges(positions, BC_flags, u)

    # Plot the results
    # Pass the extracted data directly to the plotting function
    plot_interpolated_edges(interpolated_values, positions, BC_flags, u, global_min, global_max)

    print("Interpolated values shape:", interpolated_values.shape)
