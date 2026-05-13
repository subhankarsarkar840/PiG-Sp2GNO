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
    def __init__(self, config=None, branch1_dim=None, branch2_dim=None, trunk_dim=None):
        super(opnn, self).__init__()
        
        # Support both config dict and direct parameters
        if config is not None:
            model_config = config.get('model', {})
            # Defaults modified: Branch 1 (Shape) -> 2, Branch 2 (Params) -> 3 or 4
            branch1_dim = model_config.get('branch1_dim', [2, 128, 128, 128]) 
            branch2_dim = model_config.get('branch2_dim', [3, 128, 128, 128])
            trunk_dim = model_config.get('trunk_dim', [2, 128, 128, 128])
        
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
        f: M*dim_f (Parameters)
        f_bc: M*dim_bc (Shape)
        x: N*dim_x
        """
        # Branch 1 takes Shape (f_bc)
        y_br1 = self._branch1(f_bc)
        
        # Branch 2 takes Parameters (f)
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
                return u 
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
        """
        B, M = x_coor.shape
        M_par = par.shape[1]
        
        u_list = []
        v_list = []
        
        for b in range(B):
            # Prepare parameter features f: (M_par, 4)
            par_valid = par[b] * par_flag[b].unsqueeze(-1)
            valid_mask = par_flag[b] > 0
            if valid_mask.sum() > 0:
                f = par_valid[valid_mask]
            else:
                f = par_valid
            
            # Prepare BC features f_bc: use shape coordinates (M_valid, 2)
            M_bc = shape_coor.shape[1]
            if M_bc > 0 and shape_flag[b].sum() > 0:
                shape_valid = shape_coor[b][shape_flag[b] > 0]
                
                # Align number of points (M) between f and f_bc
                # But do NOT change dimension (keep as 2)
                if shape_valid.shape[0] < f.shape[0]:
                    padding = torch.zeros(f.shape[0] - shape_valid.shape[0], 2, device=shape_valid.device)
                    f_bc = torch.cat([shape_valid, padding], dim=0)
                else:
                    f_bc = shape_valid[:f.shape[0]]
                
                # NO padding to 4D here
            else:
                # If no shape, create zeros matching f rows, but 2 columns
                f_bc = torch.zeros(f.shape[0], 2, device=f.device)
            
            # Prepare coordinate input x
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)
            
            # Ensure f and f_bc have same number of points (rows)
            M_f = f.shape[0]
            if f_bc.shape[0] != M_f:
                if f_bc.shape[0] < M_f:
                    padding = torch.zeros(M_f - f_bc.shape[0], 2, device=f_bc.device)
                    f_bc = torch.cat([f_bc, padding], dim=0)
                else:
                    f_bc = f_bc[:M_f]
            
            y_out = self._forward_core(f, f_bc, x)
            output = y_out.mean(dim=0)
            u_list.append(output)
            v_list.append(output)
        
        u = torch.stack(u_list, dim=0)
        v = torch.stack(v_list, dim=0)
        return u, v
    
    def forward_darcy(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        """
        Wrapper for Darcy problem interface
        """
        B, M = x_coor.shape
        M_par = par.shape[1]
        
        u_list = []
        
        for b in range(B):
            # Prepare parameter features f: (M_par, 3)
            par_valid = par[b] * par_flag[b].unsqueeze(-1)
            valid_mask = par_flag[b] > 0
            if valid_mask.sum() > 0:
                f = par_valid[valid_mask]
            else:
                f = par_valid
            
            # NO padding to 4D for f (keep as 3D)
            
            # Prepare BC features f_bc: use shape coordinates (2D)
            M_bc = shape_coor.shape[1]
            if M_bc > 0 and shape_flag[b].sum() > 0:
                shape_valid = shape_coor[b][shape_flag[b] > 0]
                
                if shape_valid.shape[0] < f.shape[0]:
                    padding = torch.zeros(f.shape[0] - shape_valid.shape[0], 2, device=shape_valid.device)
                    f_bc = torch.cat([shape_valid, padding], dim=0)
                else:
                    f_bc = shape_valid[:f.shape[0]]
                
                # NO padding to 4D for f_bc
            else:
                f_bc = torch.zeros(f.shape[0], 2, device=f.device)
            
            x = torch.cat([x_coor[b].unsqueeze(-1), y_coor[b].unsqueeze(-1)], dim=-1)
            
            M_f = f.shape[0]
            if f_bc.shape[0] != M_f:
                if f_bc.shape[0] < M_f:
                    padding = torch.zeros(M_f - f_bc.shape[0], 2, device=f_bc.device)
                    f_bc = torch.cat([f_bc, padding], dim=0)
                else:
                    f_bc = f_bc[:M_f]
            
            y_out = self._forward_core(f, f_bc, x)
            output = y_out.mean(dim=0)
            u_list.append(output)
        
        u = torch.stack(u_list, dim=0)
        return u
