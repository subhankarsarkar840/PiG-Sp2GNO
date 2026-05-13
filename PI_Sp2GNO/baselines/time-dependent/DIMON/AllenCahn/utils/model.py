"""
Data-driven OPNN (Operator Neural Network) for 2D Allen-Cahn Equation
Benchmark against physics-informed approach

Author: AI Assistant
"""
import torch
import torch.nn as nn

class opnn(nn.Module):
    def __init__(self, branch_u_dim, branch_g_dim, trunk_dim, num_snap, num_pts, dropout_p=0.1):
        """
        OPNN for 2D Allen-Cahn equation
        
        Args:
            branch_u_dim: dimensions for branch network processing initial condition
            branch_g_dim: dimensions for branch network processing PDE parameters
            trunk_dim: dimensions for trunk network processing coordinates
            num_snap: number of time snapshots
            num_pts: number of spatial points (65*65 = 4225 for Allen-Cahn)
            dropout_p: dropout probability
        """
        super(opnn, self).__init__()

        self.num_snap = num_snap
        self.num_pts = num_pts

        # Branch network for initial condition
        modules = []
        in_channels = branch_u_dim[0]
        for h_dim in branch_u_dim[1:]:
            modules.append(nn.Sequential(
                nn.Linear(in_channels, h_dim),
                nn.Tanh(),
                nn.Dropout(dropout_p)
            ))
            in_channels = h_dim
        self._branch_u = nn.Sequential(*modules)

        # Branch network for PDE parameters
        modules = []
        in_channels = branch_g_dim[0]
        for h_dim in branch_g_dim[1:]:
            modules.append(nn.Sequential(
                nn.Linear(in_channels, h_dim),
                nn.Tanh(),
                nn.Dropout(dropout_p)
            ))
            in_channels = h_dim
        self._branch_g = nn.Sequential(*modules)

        # Trunk network for coordinates
        modules = []
        in_channels = trunk_dim[0]
        for h_dim in trunk_dim[1:]:
            modules.append(nn.Sequential(
                nn.Linear(in_channels, h_dim),
                nn.Tanh(),
                nn.Dropout(dropout_p)
            ))
            in_channels = h_dim
        self._trunk_net = nn.Sequential(*modules)

    def forward(self, f_u, f_g, x):
        """
        f_u: Initial condition field [num_cases, num_pts] (flattened 65x65)
        f_g: PDE parameters [num_cases, param_dim]
        x: Query points [num_pts * num_snap, 3] -> [t, x, y] for 2D
        """
        y_br_u = self._branch_u(f_u)
        y_br_g = self._branch_g(f_g)
        y_branch = y_br_u * y_br_g

        y_tr = self._trunk_net(x)

        y_out = torch.einsum("ij, kj->ik", y_branch, y_tr)

        return y_out.reshape(-1, self.num_snap, self.num_pts)
