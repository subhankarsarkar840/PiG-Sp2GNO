"""
DeepONet model for Darcy flow problem with VARIABLE domain geometry.
FLAT VERSION: Uses flattened inputs instead of per-point processing + pooling.

This version flattens all inputs to fixed-size vectors:
- Branch 1: Takes flattened shape coordinates (2*M_shape)
- Branch 2: Takes flattened boundary values only (M_par), omitting x,y coordinates

Input format:
- par (B, M', 3): boundary parameters (x, y, u) - padded
- par_flag (B, M'): mask for valid parameter points (not used in flat version)
- shape_coor (B, M'', 2): shape/boundary coordinates - padded
- shape_flag (B, M''): mask for valid shape points (not used in flat version)
- x_coor (B, M): x-coordinates of evaluation points
- y_coor (B, M): y-coordinates of evaluation points

Output:
- u (B, M): scalar field solution
"""
import torch
import torch.nn as nn


class opnn_base_flat(nn.Module):
    """
    Base DeepONet with dual-branch architecture for variable geometry.
    FLAT VERSION: Uses flattened fixed-size inputs.
    
    - Branch 1: Encodes flattened shape/geometry coordinates (2*M_shape)
    - Branch 2: Encodes flattened parameter values (M_par), only u values
    - Trunk: Encodes evaluation point coordinates
    """
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None, 
                 M_shape=None, M_par=None):
        super(opnn_base_flat, self).__init__()
        
        # Support both config dict and direct parameters
        if config is not None:
            model_config = config.get('model', {})
            M_shape = model_config.get('M_shape', M_shape)
            M_par = model_config.get('M_par', M_par)
            branch1_dim = model_config.get('branch1_dim', None)
            branch2_dim = model_config.get('branch2_dim', None)
            trunk_dim = model_config.get('trunk_dim', [2, 128, 128, 128])
            fc_dim = model_config.get('fc_dim', 128)
            N_layer = model_config.get('N_layer', 3)
        else:
            fc_dim = 128
            N_layer = 3
        
        # Store dimensions
        self.M_shape = M_shape
        self.M_par = M_par
        
        if M_shape is None or M_par is None:
            raise ValueError("M_shape and M_par must be provided in config or as parameters")
        
        # Compute input dimensions for branches
        # Branch 1: 2 * M_shape (flattened shape coordinates - x,y for each point)
        # Branch 2: M_par (boundary u values only, omitting x,y coordinates)
        br1_input_dim = 2 * M_shape
        br2_input_dim = M_par  # Just u values for Darcy
        
        # Set branch dimensions if not provided
        if branch1_dim is None:
            branch1_dim = [br1_input_dim] + [fc_dim] * N_layer
        else:
            branch1_dim = [br1_input_dim] + list(branch1_dim[1:])
        
        if branch2_dim is None:
            branch2_dim = [br2_input_dim] + [fc_dim] * N_layer
        else:
            branch2_dim = [br2_input_dim] + list(branch2_dim[1:])
        
        if trunk_dim is None:
            trunk_dim = [2] + [fc_dim] * N_layer
            
        self.z_dim = trunk_dim[-1]

        # Build branch net 1 (Shape coordinates - flattened)
        modules = []
        for i, h_dim in enumerate(branch1_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                ))
                in_channels = h_dim
        self._branch1 = nn.Sequential(*modules)

        # Build branch net 2 (Parameter values - flattened)
        modules = []
        for i, h_dim in enumerate(branch2_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                ))
                in_channels = h_dim
        self._branch2 = nn.Sequential(*modules)

        # Build trunk net
        modules = []
        for i, h_dim in enumerate(trunk_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                ))
                in_channels = h_dim
        self._trunk = nn.Sequential(*modules)

    def forward(self, shape_coor_flat, par_val_flat, x):
        """
        Core forward method for flattened inputs.
        
        Args:
            shape_coor_flat: (B, 2*M_shape) - flattened shape coordinates
            par_val_flat: (B, M_par) - flattened parameter values (u only)
            x: (B, M, 2) - evaluation points
            
        Returns:
            u: (B, M) - predicted solution at evaluation points
        """
        batch_size = par_val_flat.shape[0]
        M = x.shape[1]  # Number of evaluation points

        # Branch 1: Process flattened shape coordinates
        y_br1 = self._branch1(shape_coor_flat)  # (B, z_dim)

        # Branch 2: Process flattened parameter values
        y_br2 = self._branch2(par_val_flat)  # (B, z_dim)

        # Combine branch outputs via element-wise multiplication
        y_br = y_br1 * y_br2  # (B, z_dim)

        # Trunk network processes evaluation points
        y_tr = self._trunk(x)  # (B, M, z_dim)

        # Combine branch and trunk via inner product
        y_out = torch.einsum("bz,bmz->bm", y_br, y_tr)  # (B, M)

        return y_out


class opnn_darcy_flat(nn.Module):
    """
    DeepONet model for Darcy flow problem with variable domain geometry.
    FLAT VERSION: Uses flattened fixed-size inputs.
    
    Compatible with the PI-GANO training interface:
        forward_darcy(x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
    """
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None,
                 M_shape=None, M_par=None):
        super(opnn_darcy_flat, self).__init__()
        
        self.model = opnn_base_flat(config, branch1_dim, branch2_dim, trunk_dim, 
                                    M_shape, M_par)

    def forward(self, *args):
        """
        Forward method that routes based on number of arguments.
        - 6 args: (x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
        """
        if len(args) == 6:
            return self.forward_darcy(*args)
        else:
            raise ValueError(f"Expected 6 arguments, got {len(args)}")

    def forward_darcy(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        """
        Forward method for Darcy problem with variable geometry.
        
        Args:
            x_coor (B, M): x-axis coordinates of the evaluation points
            y_coor (B, M): y-axis coordinates of the evaluation points
            par (B, M', 3): boundary parameters (x, y, u) - padded
            par_flag (B, M'): mask for valid parameter points (not used)
            shape_coor (B, M'', 2): shape coordinates - padded
            shape_flag (B, M''): mask for valid shape points (not used)
        
        Returns:
            u (B, M): PDE solution function values over the domain
        """
        batch_size = par.shape[0]
        
        # Flatten shape coordinates: (B, M'', 2) -> (B, 2*M'')
        shape_coor_flat = shape_coor.reshape(batch_size, -1)
        
        # Extract and flatten parameter values (u only): (B, M', 3) -> (B, M')
        # par[..., 2] gives the u values, omitting x,y coordinates
        par_val_flat = par[..., 2].reshape(batch_size, -1)
        
        # Combine evaluation coordinates
        x = torch.cat([x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)], dim=-1)  # (B, M, 2)
        
        # Forward through the base model
        u = self.model(shape_coor_flat, par_val_flat, x)
        
        return u

