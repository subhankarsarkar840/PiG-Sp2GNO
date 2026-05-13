"""
Author: Minglang Yin, minglang_yin@brown.edu

Fast training version DeepONet
Only works for fix grid training data
"""
import torch
import torch.nn as nn

class opnn(nn.Module):
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None):
        super(opnn, self).__init__()
        # self.branch_dim = branch_dim
        # self.trunk_dim = trunk_dim
        
        # Support both config dict and direct parameters
        if config is not None:
            model_config = config.get('model', {})
            branch1_dim = model_config.get('branch1_dim', [4, 128, 128, 128]) # for geo
            branch2_dim = model_config.get('branch2_dim', [4, 128, 128, 128]) #
            trunk_dim = model_config.get('trunk_dim', [2, 128, 128, 128])
        
        self.z_dim = trunk_dim[-1]

        ## build branch net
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
        # self._out_layer = nn.Linear(self.z_dim, 1, bias = True)

    def _forward_core(self, f, f_bc, x):
        """
        Core forward method
        f: M*dim_f
        x: N*dim_x
        y_br: M*dim_h
        y_tr: N*dim_h
        y_out: y_br(ij) tensorprod y_tr(kj)
        """
        y_br1 = self._branch1(f)
        y_br2 = self._branch2(f_bc)
        y_br = y_br1*y_br2

        y_tr = self._trunk(x)
        y_out = torch.einsum("ij,kj->ik", y_br, y_tr)
        # print(y_out.shape)
        return y_out
    
    def forward(self, *args):
        """
        Forward method that routes to appropriate interface based on number of arguments
        - 3 args: (f, f_bc, x) -> core forward
        - 6 args: (x_coor, y_coor, par, par_flag, shape_coor, shape_flag) -> route to plate/darcy
        """
        if len(args) == 3:
            # Core forward: (f, f_bc, x)
            return self._forward_core(*args)
        elif len(args) == 6:
            # Interface forward: (x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
            x_coor, y_coor, par, par_flag, shape_coor, shape_flag = args
            # Check if par has 4 dimensions (plate) or 3 dimensions (Darcy)
            if par.shape[-1] == 4:
                u, v = self.forward_plate(x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
                return u  # Return only u for compatibility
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
        x_coor: (B, M) x coordinates
        y_coor: (B, M) y coordinates
        par: (B, M', 4) parameter features (x, y, u, v)
        par_flag: (B, M') parameter flags
        shape_coor: (B, M'', 2) shape coordinates
        shape_flag: (B, M'') shape flags
        
        Returns:
        u: (B, M) u displacement
        v: (B, M) v displacement
        """
        B, M = x_coor.shape
        M_par = par.shape[1]
        
        # Process each sample in the batch
        u_list = []
        v_list = []
        
        for b in range(B):
            # Prepare parameter features f: (M_par, 4) - use only valid parameters
            par_valid = par[b] * par_flag[b].unsqueeze(-1)  # (M_par, 4)
            # Mask out invalid parameters
            valid_mask = par_flag[b] > 0
            if valid_mask.sum() > 0:
                f = par_valid[valid_mask]  # (M_valid, 4)
            else:
                f = par_valid  # (M_par, 4)
            
            # Prepare BC features f_bc: use shape coordinates
            M_bc = shape_coor.shape[1]
            if M_bc > 0 and shape_flag[b].sum() > 0:
                shape_valid = shape_coor[b][shape_flag[b] > 0]  # (M_valid_bc, 2)
                # Pad or truncate to match f dimension
                if shape_valid.shape[0] < f.shape[0]:
                    padding = torch.zeros(f.shape[0] - shape_valid.shape[0], 2, device=shape_valid.device)
                    f_bc_coords = torch.cat([shape_valid, padding], dim=0)  # (M_par, 2)
                else:
                    f_bc_coords = shape_valid[:f.shape[0]]  # (M_par, 2)
                # Expand to 4D by concatenating with zeros for u, v
                f_bc = torch.cat([f_bc_coords, torch.zeros(f_bc_coords.shape[0], 2, device=f_bc_coords.device)], dim=-1)  # (M_par, 4)
            else:
                f_bc = torch.zeros_like(f)  # (M_par, 4)
            
            # Prepare coordinate input x: (M, 2)
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)  # (M, 2)
            
            # Forward through opnn: output is (M_par, M)
            # We need to handle the case where f and f_bc might have different sizes
            M_f = f.shape[0]
            if f_bc.shape[0] != M_f:
                if f_bc.shape[0] < M_f:
                    padding = torch.zeros(M_f - f_bc.shape[0], 4, device=f_bc.device)
                    f_bc = torch.cat([f_bc, padding], dim=0)
                else:
                    f_bc = f_bc[:M_f]
            
            y_out = self._forward_core(f, f_bc, x)  # (M_par, M)
            
            # Aggregate over parameter dimension (average)
            output = y_out#.mean(dim=0)  # (M,)
            
            # For opnn, we typically get a single output per coordinate
            # We'll use the same output for both u and v, but you may want to modify
            # the model to output both separately
            u_list.append(output)
            v_list.append(output)
        
        u = torch.stack(u_list, dim=0)  # (B, M)
        v = torch.stack(v_list, dim=0)  # (B, M)
        
        return u, v
    
    def forward_darcy(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):

        """
        Wrapper for Darcy problem interface
        x_coor: (B, M) x coordinates
        y_coor: (B, M) y coordinates
        par: (B, M', 3) parameter features (x, y, u) for Darcy
        par_flag: (B, M') parameter flags
        shape_coor: (B, M'', 2) shape coordinates
        shape_flag: (B, M'') shape flags
        
        Returns:
        u: (B, M) pressure values
        """
        B, M = x_coor.shape
        M_par = par.shape[1]
        
        # Process each sample in the batch
        u_list = []
        
        for b in range(B):
            # Prepare parameter features f: (M_par, 4) - pad from 3D to 4D
            par_valid = par[b] * par_flag[b].unsqueeze(-1)  # (M_par, 3)
            # Mask out invalid parameters
            valid_mask = par_flag[b] > 0
            if valid_mask.sum() > 0:
                f_3d = par_valid[valid_mask]  # (M_valid, 3)
            else:
                f_3d = par_valid  # (M_par, 3)
            
            # Pad to 4D by adding a zero column
            f = torch.cat([f_3d, torch.zeros(f_3d.shape[0], 1, device=f_3d.device)], dim=-1)  # (M_valid, 4)
            
            # Prepare BC features f_bc: use shape coordinates
            M_bc = shape_coor.shape[1]
            if M_bc > 0 and shape_flag[b].sum() > 0:
                shape_valid = shape_coor[b][shape_flag[b] > 0]  # (M_valid_bc, 2)
                # Pad or truncate to match f dimension
                if shape_valid.shape[0] < f.shape[0]:
                    padding = torch.zeros(f.shape[0] - shape_valid.shape[0], 2, device=shape_valid.device)
                    f_bc_coords = torch.cat([shape_valid, padding], dim=0)  # (M_valid, 2)
                else:
                    f_bc_coords = shape_valid[:f.shape[0]]  # (M_valid, 2)
                # Expand to 4D by concatenating with zeros for u, v
                f_bc = torch.cat([f_bc_coords, torch.zeros(f_bc_coords.shape[0], 2, device=f_bc_coords.device)], dim=-1)  # (M_valid, 4)
            else:
                f_bc = torch.zeros_like(f)  # (M_valid, 4)
            
            # Prepare coordinate input x: (M, 2)
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)  # (M, 2)
            
            # Forward through opnn: output is (M_par, M)
            # We need to handle the case where f and f_bc might have different sizes
            M_f = f.shape[0]
            if f_bc.shape[0] != M_f:
                if f_bc.shape[0] < M_f:
                    padding = torch.zeros(M_f - f_bc.shape[0], 4, device=f_bc.device)
                    f_bc = torch.cat([f_bc, padding], dim=0)
                else:
                    f_bc = f_bc[:M_f]
            
            y_out = self._forward_core(f, f_bc, x)  # (M_par, M)
            
            # Aggregate over parameter dimension (average)
            output = y_out.mean(dim=0)  # (M,)
            
            u_list.append(output)
        
        u = torch.stack(u_list, dim=0)  # (B, M)
        
        return u
    