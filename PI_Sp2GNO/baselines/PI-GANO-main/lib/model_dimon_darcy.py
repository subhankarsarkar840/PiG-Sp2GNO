"""
DeepONet model for Darcy flow problem with VARIABLE domain geometry.

Handles variable number of nodes per sample via:
- Padding: All samples padded to max number of nodes
- Masking: Flags indicate valid vs padded nodes
- Aggregation: Masked max pooling over valid nodes

Input format:
- par (B, M', 3): boundary parameters (x, y, u) - padded
- par_flag (B, M'): mask for valid parameter points
- shape_coor (B, M'', 2): shape/boundary coordinates - padded
- shape_flag (B, M''): mask for valid shape points
- x_coor (B, M): x-coordinates of evaluation points
- y_coor (B, M): y-coordinates of evaluation points

Output:
- u (B, M): scalar field solution
"""
import torch
import torch.nn as nn


class opnn_base(nn.Module):
    """
    Base DeepONet with dual-branch architecture for variable geometry.
    
    - Branch 1: Encodes shape/geometry coordinates (variable length with masking)
    - Branch 2: Encodes parameter values (variable length with masking)
    - Trunk: Encodes evaluation point coordinates
    
    Uses masked max pooling to aggregate over variable-length inputs.
    """
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None):
        super(opnn_base, self).__init__()
        
        # Support both config dict and direct parameters
        if config is not None:
            model_config = config.get('model', {})
            # branch1_dim: for shape coordinates (input dim = 2 for x,y)
            branch1_dim = model_config.get('branch1_dim', [2, 128, 128, 128])
            # branch2_dim: for parameters (input dim = 3 for Darcy: x,y,u)
            branch2_dim = model_config.get('branch2_dim', [3, 128, 128, 128])
            trunk_dim = model_config.get('trunk_dim', [2, 128, 128, 128])
        
        if branch1_dim is None:
            branch1_dim = [2, 128, 128, 128]
        if branch2_dim is None:
            branch2_dim = [3, 128, 128, 128]
        if trunk_dim is None:
            trunk_dim = [2, 128, 128, 128]
            
        self.z_dim = trunk_dim[-1]

        # Build branch net 1 (Shape coordinates)
        # Processes each point independently, then aggregates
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

        # Build branch net 2 (Parameters)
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

    def masked_max_pool(self, x, mask):
        """
        Masked max pooling over sequence dimension.
        
        Args:
            x: (B, N, D) - feature tensor
            mask: (B, N) - binary mask (1 for valid, 0 for padded)
            
        Returns:
            pooled: (B, D) - max pooled features over valid positions
        """
        # Expand mask to match feature dimension
        mask_expanded = mask.unsqueeze(-1)  # (B, N, 1)
        
        # Set padded positions to very negative value before max
        x_masked = x.clone()
        x_masked[mask_expanded.expand_as(x) == 0] = -1e9
        
        # Max pool over sequence dimension
        pooled, _ = torch.max(x_masked, dim=1)  # (B, D)
        
        return pooled

    def forward(self, shape_coor, shape_flag, par, par_flag, x):
        """
        Core forward method for variable geometry.
        
        Args:
            shape_coor: (B, M', 2) - shape coordinates (padded)
            shape_flag: (B, M') - mask for valid shape points
            par: (B, M'', 3) - parameters (x, y, u) (padded)
            par_flag: (B, M'') - mask for valid parameter points
            x: (B, M, 2) - evaluation points
            
        Returns:
            u: (B, M) - predicted solution at evaluation points
        """
        batch_size = par.shape[0]
        M = x.shape[1]  # Number of evaluation points

        # Branch 1: Process shape coordinates
        # Shape input: (B, M', 2)
        y_br1 = self._branch1(shape_coor)  # (B, M', z_dim)
        # Masked max pool over shape points
        y_br1_pooled = self.masked_max_pool(y_br1, shape_flag)  # (B, z_dim)

        # Branch 2: Process parameters
        # Par input: (B, M'', 3)
        y_br2 = self._branch2(par)  # (B, M'', z_dim)
        # Masked max pool over parameter points
        y_br2_pooled = self.masked_max_pool(y_br2, par_flag)  # (B, z_dim)

        # Combine branch outputs via element-wise multiplication
        y_br = y_br1_pooled * y_br2_pooled  # (B, z_dim)

        # Trunk network processes evaluation points
        # x: (B, M, 2)
        y_tr = self._trunk(x)  # (B, M, z_dim)

        # Combine branch and trunk via inner product
        y_out = torch.einsum("bz,bmz->bm", y_br, y_tr)  # (B, M)

        return y_out


class opnn_darcy(nn.Module):
    """
    DeepONet model for Darcy flow problem with variable domain geometry.
    
    Compatible with the PI-GANO training interface:
        forward_darcy(x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
    """
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None):
        super(opnn_darcy, self).__init__()
        
        self.model = opnn_base(config, branch1_dim, branch2_dim, trunk_dim)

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
            par_flag (B, M'): mask for valid parameter points
            shape_coor (B, M'', 2): shape coordinates - padded
            shape_flag (B, M''): mask for valid shape points
        
        Returns:
            u (B, M): PDE solution function values over the domain
        """
        # Combine evaluation coordinates
        x = torch.cat([x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)], dim=-1)  # (B, M, 2)
        
        # Forward through the base model
        u = self.model(shape_coor, shape_flag, par, par_flag, x)
        
        return u

