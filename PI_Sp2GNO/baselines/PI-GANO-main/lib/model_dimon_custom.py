"""
Author: Minglang Yin, minglang_yin@brown.edu

Fast training version DeepONet
Only works for fix grid training data
Modified to use specific input dimensions for branches:
- Branch 1: Shape coordinates (2D)
- Branch 2: Parameters (3D for Darcy, 4D for Plate)
"""
import torch
import torch.nn as nn

class opnn(nn.Module):
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None, M_shape=None, M_par=None):
        super(opnn, self).__init__()

        # Support both config dict and direct parameters
        if config is not None:
            model_config = config.get('model', {})
            # Get max dimensions for shape and parameters
            M_shape = model_config.get('M_shape', M_shape)
            M_par = model_config.get('M_par', M_par)
            branch1_dim = model_config.get('branch1_dim', None)
            branch2_dim = model_config.get('branch2_dim', None)
            trunk_dim = model_config.get('trunk_dim', [2, 128, 128, 128])

        # Store max dimensions
        self.M_shape = M_shape
        self.M_par = M_par

        # Compute actual input dimensions for branches
        # Branch 1: 2 * M_shape (each shape point has 2 coordinates, M_shape points)
        # Branch 2: 3 * M_par for Darcy, 4 * M_par for Plate
        if M_shape is None or M_par is None:
            raise ValueError("M_shape and M_par must be provided in config or as parameters")

        br1_input_dim = 2 * M_shape
        # For Plate: branch2_dim should be 4*M_par (4D parameters)
        # Check if branch2_dim is provided to infer the expected parameter dimension
        if branch2_dim is not None and len(branch2_dim) > 0:
            # User provided explicit branch2_dim, use its first element
            br2_input_dim = branch2_dim[0]
        else:
            # Default to 3*M_par (Darcy); Plate should provide explicit branch2_dim in config
            br2_input_dim = 3 * M_par

        # Set branch dimensions if not provided
        if branch1_dim is None:
            branch1_dim = [br1_input_dim, 128, 128, 128]
        else:
            # Ensure first dimension matches computed input dimension
            branch1_dim = [br1_input_dim] + list(branch1_dim[1:])

        if branch2_dim is None:
            branch2_dim = [br2_input_dim, 128, 128, 128]
        else:
            # Ensure first dimension matches computed input dimension
            branch2_dim = [br2_input_dim] + list(branch2_dim[1:])

        self.z_dim = trunk_dim[-1]

        ## build branch net 1 (Shape)
        modules = []
        for i, h_dim in enumerate(branch1_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                    )
                )
                in_channels = h_dim
        self._branch1 = nn.Sequential(*modules)

        ## build branch net 2 (Parameters)
        modules = []
        for i, h_dim in enumerate(branch2_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                    )
                )
                in_channels = h_dim
        self._branch2 = nn.Sequential(*modules)

        ## build trunk net
        modules = []
        for i, h_dim in enumerate(trunk_dim):
            if i == 0:
                in_channels = h_dim
            else:
                modules.append(nn.Sequential(
                    nn.Linear(in_channels, h_dim),
                    nn.Tanh()
                    )
                )
                in_channels = h_dim
        self._trunk = nn.Sequential(*modules)

    def _forward_core(self, f, f_bc, x):
        """
        Core forward method
        f: (batch_size, 3*M_par) or (batch_size, 4*M_par) - flattened parameters
        f_bc: (batch_size, 2*M_shape) - flattened shape coordinates
        x: (N, 2) - evaluation points
        """
        # Branch 1 takes flattened shape coordinates
        y_br1 = self._branch1(f_bc)

        # Branch 2 takes flattened parameters
        y_br2 = self._branch2(f)

        y_br = y_br1 * y_br2

        y_tr = self._trunk(x)
        y_out = torch.einsum("ij,kj->ik", y_br, y_tr)
        return y_out
    
    def forward(self, *args):
        if len(args) == 3:
            # Core forward: (f, f_bc, x)
            return self._forward_core(*args)
        elif len(args) == 6:
            # Interface forward: (x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
            x_coor, y_coor, par, par_flag, shape_coor, shape_flag = args
            if par.shape[-1] == 4:
                u, v = self.forward_plate(x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
                return u, v 
            elif par.shape[-1] == 3:
                return self.forward_darcy(x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
            else:
                raise ValueError(f"Unexpected parameter dimension: {par.shape[-1]}, expected 3 or 4")
        else:
            raise ValueError(f"Unexpected number of arguments: {len(args)}, expected 3 or 6")
    
    def loss(self, f, f_bc, x, y):
        y_out = self._forward_core(f, f_bc, x)
        loss = ((y_out - y)**2).mean()
        return loss
    
    def forward_plate(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        """
        Wrapper for plate problem interface
        par: (B, M_par_data, 4) - parameters padded to M_par_data with 4D
        shape_coor: (B, N_shape_data, 2) - all shape/BC coordinates
        shape_flag: (B, N_shape_data) - flag to identify BC nodes (1 for BC, 0 otherwise)
        """
        B, M = x_coor.shape

        u_list = []
        v_list = []

        for b in range(B):
            # Extract BC nodes from shape_coor using shape_flag
            valid_bc_mask = shape_flag[b] > 0
            shape_valid = shape_coor[b][valid_bc_mask]  # (num_valid_bc, 2)

            # Pad BC nodes to M_shape
            num_bc = shape_valid.shape[0]
            if num_bc < self.M_shape:
                padding = torch.zeros(self.M_shape - num_bc, 2, device=shape_valid.device)
                shape_padded = torch.cat([shape_valid, padding], dim=0)
            else:
                shape_padded = shape_valid[:self.M_shape]  # (M_shape, 2)

            # Prepare shape coordinates f_bc: (M_shape, 2) -> flatten to (2*M_shape,)
            f_bc = shape_padded.reshape(-1)  # Flatten to (2*M_shape,)

            # Prepare parameter features f: (M_par, 4) -> flatten to (4*M_par,)
            par_b = par[b]  # (M_par, 4)
            f = par_b.reshape(-1)  # Flatten to (4*M_par,)

            # Prepare coordinate input x
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)

            # _forward_core expects batch dimension, so add it
            y_out = self._forward_core(f.unsqueeze(0), f_bc.unsqueeze(0), x)
            # output = y_out.squeeze(0).mean(dim=0)  # Previous: returns (1,) shape
            output = y_out.squeeze(0).squeeze(-1)  # Return (M,) shape for all M points
            u_list.append(output)
            v_list.append(output)

        u = torch.stack(u_list, dim=0)
        v = torch.stack(v_list, dim=0)
        return u, v
    
    def forward_darcy(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        """
        Wrapper for Darcy problem interface
        par: (B, M_par_data, 3) - parameters padded to M_par_data with 3D
        shape_coor: (B, N_shape_data, 2) - all shape/BC coordinates
        shape_flag: (B, N_shape_data) - flag to identify BC nodes (1 for BC, 0 otherwise)
        """
        B, M = x_coor.shape

        u_list = []

        for b in range(B):
            # Extract BC nodes from shape_coor using shape_flag
            valid_bc_mask = shape_flag[b] > 0
            shape_valid = shape_coor[b][valid_bc_mask]  # (num_valid_bc, 2)

            # Pad BC nodes to M_shape
            num_bc = shape_valid.shape[0]
            if num_bc < self.M_shape:
                padding = torch.zeros(self.M_shape - num_bc, 2, device=shape_valid.device)
                shape_padded = torch.cat([shape_valid, padding], dim=0)
            else:
                shape_padded = shape_valid[:self.M_shape]  # (M_shape, 2)

            # Prepare shape coordinates f_bc: (M_shape, 2) -> flatten to (2*M_shape,)
            f_bc = shape_padded.reshape(-1)  # Flatten to (2*M_shape,)

            # Prepare parameter features f: (M_par, 3) -> flatten to (3*M_par,)
            par_b = par[b]  # (M_par, 3)
            f = par_b.reshape(-1)  # Flatten to (3*M_par,)

            # Prepare coordinate input x
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)

            # _forward_core expects batch dimension, so add it
            y_out = self._forward_core(f.unsqueeze(0), f_bc.unsqueeze(0), x)
            # output = y_out.squeeze(0).mean(dim=0)  # Previous: returns (1,) shape
            output = y_out.squeeze(0).squeeze(-1)  # Return (M,) shape for all M points
            u_list.append(output)

        u = torch.stack(u_list, dim=0)
        return u
