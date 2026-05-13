import numpy as np
from scipy.spatial.distance import cdist
from scipy.interpolate import griddata
import torch

# Given Inputs
# pos: [N, 2] numpy array containing (x, y) coordinates of all points in the domain
# BC_flag: [N, 1] numpy array with 1 for boundary nodes, 0 for interior nodes
# f_boundary: [M, 1] array of function values for boundary nodes (M = number of boundary nodes)

def interpolate_to_interior(pos, BC_flag, outer_idx, pos_idx_minus_inner_circle, f_boundary):
    # breakpoint()
    N = pos.size(0)  # Number of rows in the tensor
    all_indices = torch.arange(N)
    inner_indices_pos = torch.isin(all_indices, pos_idx_minus_inner_circle, invert=True)
    
    outer_BC_idx_pos = np.where(BC_flag==1)[0][outer_idx]

    # N_bc = pos.size(0)  # Number of rows in the tensor
    # all_indices_ = torch.arange(N_bc)
    # inner_indices_f_bc = torch.isin(all_indices_, outer_idx, invert=True)

    
    boundary_points = f_boundary[...,[0,1]]
    interior_points = pos[inner_indices_pos]
    f_boundary_values = f_boundary[..., -1].unsqueeze(-1)  # Interior node coordinates

    # Perform interpolation from boundary values to interior points
    f_interior = griddata(
        points=boundary_points,  # Known boundary positions
        values=f_boundary_values,      # Corresponding function values at boundaries
        xi=pos,     # Positions of interior points
        method='linear',        # Interpolation method ('linear' or 'cubic')
    )

    # Fill any NaN values with zeros (if interpolation doesn't cover all interior points)
    f_interior = np.nan_to_num(f_interior)

    # # Create the full function array (N values for all domain points)
    # f_full = np.zeros((pos.shape[0], 1))
    # f_full[outer_BC_idx_pos] = f_boundary_values  # Assign boundary values
    # f_full[inner_indices_pos] = f_interior  # Assign interpolated interior values

    return f_interior

# Example Usage
# pos = np.array([...])  # Load your [N, 2] position tensor
# BC_flag = np.array([...])  # Load your [N, 1] boundary flag array
# f_boundary = np.array([...])  # Function values at boundary points
# f_full = interpolate_to_interior(pos, BC_flag, f_boundary)
