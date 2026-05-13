import numpy as np
from scipy.spatial.distance import cdist
from scipy.interpolate import griddata
import torch

# Given Inputs
# pos: [N, 2] numpy array containing (x, y) coordinates of all points in the domain
# BC_flag: [N, 1] numpy array with 1 for boundary nodes, 0 for interior nodes
# f_boundary: [M, 1] array of function values for boundary nodes (M = number of boundary nodes)

def interpolate_to_interior(pos, BC_flag, f_boundary):
    # breakpoint()

    
    boundary_points = f_boundary[...,[0,1]]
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

    return f_interior

# Example Usage
# pos = np.array([...])  # Load your [N, 2] position tensor
# BC_flag = np.array([...])  # Load your [N, 1] boundary flag array
# f_boundary = np.array([...])  # Function values at boundary points
# f_full = interpolate_to_interior(pos, BC_flag, f_boundary)
