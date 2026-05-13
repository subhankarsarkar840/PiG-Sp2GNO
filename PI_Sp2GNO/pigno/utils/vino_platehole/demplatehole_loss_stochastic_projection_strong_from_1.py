import torch
import numpy as np
import torch.nn.functional as F
from jax import numpy as jnp # Import jax.numpy for type checking/clarity

class DemPlateHoleLossTorch(object):
    def __init__(self, model_data, normalizers=None,
                 d_lp=2, p_lp=2, size_average_lp=True, reduction=True):
        """
        Combined PyTorch loss class for DEM Plate Hole problem, adapted for Flax models,
        using stochastic projection for gradient calculation and strong-form physics loss.

        Args:
            model_data (dict): Dictionary containing problem parameters.
            normalizers (tuple, optional): (normalizer_x, normalizer_y) if data is normalized.
            d_lp, p_lp, size_average_lp, reduction_lp: Parameters from LpLoss (not used by this loss_fn).
        """
        super(DemPlateHoleLossTorch, self).__init__()
        # model_definition is no longer passed in __init__
        self.model_data = model_data

        self.L = model_data['beam']['length']
        self.W = model_data['beam']['width']
        self.num_x = model_data['beam']['numPtsU']
        self.num_y = model_data['beam']['numPtsV']
        self.nu = model_data['beam']['nu']
        self.state = model_data['beam']['state']
        self.Emod = model_data['beam']['E']
        self.P_load = model_data['beam'].get('load_pressure', 1.0) # Applied tension on right edge

        self.data_type_str = model_data['data_type']
        if self.data_type_str == 'float32':
            self.dtype = torch.float32
        elif self.data_type_str == 'float64':
            self.dtype = torch.float64
        else:
            raise ValueError(f"Unsupported data_type: {self.data_type_str}")

        if self.state == "plane strain":
            c_factor = 1.0 / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
            c_values = torch.tensor([
                [1.0 - self.nu, self.nu, 0.0],
                [self.nu, 1.0 - self.nu, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * self.nu) / 2.0]
            ], dtype=self.dtype)
        elif self.state == "plane stress":
            c_factor = 1.0 / (1.0 - self.nu ** 2)
            c_values = torch.tensor([
                [1.0, self.nu, 0.0],
                [self.nu, 1.0, 0.0],
                [0.0, 0.0, (1.0 - self.nu) / 2.0]
            ], dtype=self.dtype)
        else:
            raise ValueError(f"Unknown state: {self.state}")
        self.base_C_matrix = c_factor * c_values

        self.Wint = None # Not directly used in strong form, but might be for integration weights if needed later.

        self.normalized = model_data.get("normalized", False)
        self.normalizer_x = None
        self.normalizer_y = None
        if self.normalized:
            if normalizers is None or len(normalizers) < 2:
                raise ValueError("Normalizers must be provided if normalized is True.")
            self.normalizer_x, self.normalizer_y = normalizers
            if not hasattr(self.normalizer_x, 'decode') or not hasattr(self.normalizer_y, 'decode'):
                raise ValueError("Normalizers must have a 'decode' method.")

        self.d_lp, self.p_lp, self.reduction_lp, self.size_average_lp = d_lp, p_lp, reduction, size_average_lp

        # --- Stochastic Projection Method Initialization ---
        # Generate grid coordinates for the stochastic projection method
        x_coords_1d = torch.linspace(0, self.L, self.num_x, dtype=self.dtype)
        y_coords_1d = torch.linspace(0, self.W, self.num_y, dtype=self.dtype)
        
        # Create a meshgrid and flatten into (num_x*num_y, 2)
        grid_x, grid_y = torch.meshgrid(x_coords_1d, y_coords_1d, indexing='ij')
        self.grid_coords_flat = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1) # (num_points, 2)

        self.nr = 12 # Number of neighbors, from gradientfree class
        self.radius = 0.07 # Radius for neighbor search, from gradientfree class

        # Precompute values for stochastic projection on CPU, move to device later
        # self.n_index = self._compute_neighbour_index(self.grid_coords_flat)
        # self.inv_mat = self._compute_inverse_index(self.grid_coords_flat, self.n_index)
        # self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(self.grid_coords_flat)

        self.n_index = self.neighbour_index(self.grid_coords_flat)
        self.inv_mat = self.inverse_index(self.grid_coords_flat, self.n_index)
        self.del_x_Sigma_inv = self.calc_del_x_Sigma_inv(self.grid_coords_flat)

        # --- End Stochastic Projection Method Initialization ---
    def inverse_index(self, X_f_train,neighbor_indices):
        x_ngr = X_f_train[neighbor_indices]  # Shape: [N, nr, 2]
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        md = torch.einsum('ijk,ijl->ikl', dx, dx)  # Shape: [N, nr, nr]
        md_inv = torch.linalg.inv(md)
        md_inv = md_inv.unsqueeze(1).repeat(1,self.nr,1,1)

        return md_inv
    

    def neighbour_index(self, X_f_train):
        # Calculate squared radius and distances
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        # Mask to identify neighbors within the radius
        neighbor_mask = dist_squared <= radius_squared
        
        # Replace distances of non-neighbors with a large value (infinity)
        dist_squared[~neighbor_mask] = float('inf')
        
        # Sort distances and get sorted indices
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        # Mask invalid neighbors (those with `inf` distance) after sorting
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        # Prepare output tensor
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        # Assign valid neighbors
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        # Fill remaining positions with row numbers
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices

    
    def calc_del_x_Sigma_inv(self, xx):

        n_index = self.n_index
        m = n_index.shape[1] 
        x_ngr = xx[n_index.tolist(), :]

        x_d = x_ngr - xx.unsqueeze(1).expand(-1, m, -1)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)  # Change here: 'ijk' instead of 'ik'
        return x_contracted
    
    
    def grad1(self,u_0):

        n_index = self.n_index
        m = n_index.shape[1]
        u_ngr = u_0[:,n_index.tolist(),:]
        u_d = u_ngr-u_0.unsqueeze(2).repeat(1,1,m,1)
        # breakpoint()
        grad = torch.einsum('bijp,ijk->bik', u_d, self.del_x_Sigma_inv)
        return grad[..., 0:1], grad[..., 1:2]



    def _compute_neighbour_index(self, X_f_train):
        # X_f_train: (num_points, 2)
        radius_squared = self.radius ** 2
        dist_squared = torch.cdist(X_f_train, X_f_train, p=2).pow(2)
        
        neighbor_mask = dist_squared <= radius_squared
        dist_squared[~neighbor_mask] = float('inf')
        
        sorted_distances, sorted_indices = dist_squared.sort(dim=1)
        
        valid_neighbor_mask = sorted_distances[:, :self.nr] < float('inf')
        
        num_rows = X_f_train.size(0)
        neighbor_indices = torch.full((num_rows, self.nr), -1, dtype=torch.long, device=X_f_train.device)
        
        neighbor_indices[valid_neighbor_mask] = sorted_indices[:, :self.nr][valid_neighbor_mask]
        
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices

    def _compute_inverse_index(self, X_f_train, neighbor_indices):
        # X_f_train: (num_points, 2)
        # neighbor_indices: (num_points, nr)
        
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]

        x_ngr = torch.gather(X_f_train.unsqueeze(1).expand(-1, nr, -1), # Input: (N, 1, D) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1])) # Index: (N, nr, D)
        
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        
        md = torch.matmul(dx.transpose(-1, -2), dx) 

        md_inv = torch.linalg.inv(md + 1e-6 * torch.eye(2, dtype=self.dtype, device=X_f_train.device).unsqueeze(0)) # Shape: [N, 2, 2]
        
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1) # Shape: [N, nr, 2, 2]

        return md_inv_repeated

    def _compute_del_x_Sigma_inv(self, xx):
        # xx: (num_points, 2)
        n_index = self.n_index # (num_points, nr)
        m = n_index.shape[1] # nr
        
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, m, -1), # Input: (N, 1, 2) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1])) # Index: (N, nr, D)
        
        x_d = x_ngr - xx.unsqueeze(1) # (num_points, nr, 2)

        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        
        return x_contracted # Return on CPU, move to device in __call__

    def _compute_gradient_stochastic_projection_vector(self, vector_field_reshaped):
        # vector_field_reshaped: (batch_size, num_points, num_channels)
        batch_size, num_points, num_channels = vector_field_reshaped.shape
        nr = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

        grads = []
        for c in range(num_channels):
            scalar_field_reshaped_c = vector_field_reshaped[..., c:c+1] # (B, N, 1)
            
            # Create batch_indices for advanced indexing
            batch_indices = torch.arange(batch_size, device=scalar_field_reshaped_c.device).view(-1, 1, 1).expand(-1, num_points, nr)
            
            # Use advanced indexing to get neighbor values
            U_ngr_c = scalar_field_reshaped_c[batch_indices, expanded_n_index, :] # (B, N, nr, 1)

            U_d_c = U_ngr_c - scalar_field_reshaped_c.unsqueeze(2) # (B, N, nr, 1)
            del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 2)
            grad_c = torch.einsum('bijn,bijk->bik', U_d_c, del_x_Sigma_inv_expanded) # (B, N, 2)
            grads.append(grad_c)
        
        return torch.stack(grads, dim=-1) # (B, N, 2, num_channels) where last dim is (dx, dy) for each channel

    def _compute_gradient_stochastic_projection_scalar(self, scalar_field_reshaped):
        # scalar_field_reshaped: (batch_size, num_points, 1)
        batch_size, num_points, _ = scalar_field_reshaped.shape
        nr = self.n_index.shape[1]

        expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

        # Use advanced indexing to get neighbor values
        # Create batch_indices for advanced indexing
        batch_indices = torch.arange(batch_size, device=scalar_field_reshaped.device).view(-1, 1, 1).expand(-1, num_points, nr)
        
        # Use advanced indexing to get neighbor values
        U_ngr = scalar_field_reshaped[batch_indices, expanded_n_index, :] # (B, N, nr, 1)

        U_d = U_ngr - scalar_field_reshaped.unsqueeze(2) # (B, N, nr, 1)

        del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 2)

        grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded) # (B, N, 2)
        
        return grad[..., 0:1], grad[..., 1:2] # Return dx, dy components (B, N, 1) each


    def grad_disp(self, y_displacement_field):
        # y_displacement_field: (batch_size, num_y, num_x, 2)
        batch_size = y_displacement_field.shape[0]
        num_points = self.num_x * self.num_y

        y_reshaped = y_displacement_field.view(batch_size, num_points, 2)

        current_device = y_reshaped.device
        if self.n_index.device != current_device:
            self.n_index = self.n_index.to(current_device)
            self.inv_mat = self.inv_mat.to(current_device)
            self.del_x_Sigma_inv = self.del_x_Sigma_inv.to(current_device)

        u_reshaped = y_reshaped[..., 0:1] # (batch_size, num_points, 1)
        v_reshaped = y_reshaped[..., 1:2] # (batch_size, num_points, 1)

        dudx_flat, dudy_flat = self.grad1(u_reshaped)
        dvdx_flat, dvdy_flat = self.grad1(v_reshaped)

        # Reshape gradients back to original grid dimensions
        dudx = dudx_flat.view(batch_size, self.num_y, self.num_x, 1)
        dudy = dudy_flat.view(batch_size, self.num_y, self.num_x, 1)
        dvdx = dvdx_flat.view(batch_size, self.num_y, self.num_x, 1)
        dvdy = dvdy_flat.view(batch_size, self.num_y, self.num_x, 1)
        
        return dudx, dudy, dvdx, dvdy

    def kinematicEq(self, y_displacement_field):
        dudx, dudy, dvdx, dvdy = self.grad_disp(y_displacement_field)
        return dudx, dvdy, (dudy + dvdx) # eps_xx, eps_yy, gamma_xy

    def constitutiveEq(self, x_density_decoded, y_displacement_decoded):
        if self.base_C_matrix.device != x_density_decoded.device:
            self.base_C_matrix = self.base_C_matrix.to(x_density_decoded.device)

        spatial_stiffness_factor = (1.0 - x_density_decoded)
        C_spatial = self.Emod * spatial_stiffness_factor.unsqueeze(-1) * \
                    self.base_C_matrix.view(1, 1, 1, 3, 3) # Make base_C_matrix broadcastable

        eps_xx, eps_yy, eps_xy_gamma = self.kinematicEq(y_displacement_decoded)
        eps_vec = torch.cat([eps_xx, eps_yy, eps_xy_gamma], dim=-1).unsqueeze(-1)
        
        stress_vec = torch.matmul(C_spatial, eps_vec).squeeze(-1)
        return stress_vec[..., 0:1], stress_vec[..., 1:2], stress_vec[..., 2:3]

    def balanceEq(self, x_density_decoded, y_displacement_decoded):
        """
        Calculates the PDE residuals (equilibrium equations).
        f_x = d(sigma_xx)/dx + d(sigma_xy)/dy
        f_y = d(sigma_xy)/dx + d(sigma_yy)/dy
        """
        stress_xx_val, stress_yy_val, stress_xy_val = self.constitutiveEq(x_density_decoded, y_displacement_decoded)
        
        batch_size = stress_xx_val.shape[0]
        num_points = self.num_x * self.num_y

        # Reshape stress components to (batch_size, num_points, 1) for scalar gradient computation
        stress_xx_flat = stress_xx_val.view(batch_size, num_points, 1)
        stress_yy_flat = stress_yy_val.view(batch_size, num_points, 1)
        stress_xy_flat = stress_xy_val.view(batch_size, num_points, 1)

        # Compute derivatives of stresses using stochastic projection
        dx_stress_xx_flat, _ = self.grad1(stress_xx_flat)
        dx_stress_xy_flat, dy_stress_xy_flat = self.grad1(stress_xy_flat)
        _, dy_stress_yy_flat = self.grad1(stress_yy_flat)

        # Calculate PDE residuals
        f_x_flat = dx_stress_xx_flat + dy_stress_xy_flat
        f_y_flat = dx_stress_xy_flat + dy_stress_yy_flat

        # Reshape back to original grid dimensions if needed (for consistency, though not strictly for loss)
        f_x = f_x_flat.view(batch_size, self.num_y, self.num_x, 1)
        f_y = f_y_flat.view(batch_size, self.num_y, self.num_x, 1)

        return f_x, f_y

    def __call__(self, model_input_density_field, y_pred):
        # Determine the device for PyTorch operations.
        current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Convert input to PyTorch tensor, ensuring a writable copy
        if isinstance(model_input_density_field, jnp.ndarray):
            model_input_density_tensor = torch.from_numpy(np.array(model_input_density_field, copy=True))
        elif isinstance(model_input_density_field, np.ndarray):
            model_input_density_tensor = torch.from_numpy(np.array(model_input_density_field, copy=True))
        else:
            model_input_density_tensor = model_input_density_field # Assume it's already a PyTorch tensor
        
        model_input_density_tensor = model_input_density_tensor.to(device=current_device, dtype=self.dtype)

        # The y_pred is directly taken as the model output
        model_output_displacement_field_torch = y_pred


        x_for_constitutive = model_input_density_tensor
        y_pred_for_kinematics = model_output_displacement_field_torch

        if self.normalized:
            y_pred_for_kinematics = self.normalizer_y.decode(y_pred_for_kinematics.to(current_device))
            x_for_constitutive = self.normalizer_x.decode(x_for_constitutive.to(current_device))
        
        x_density_decoded = x_for_constitutive.to(device=current_device, dtype=self.dtype)
        y_displacement_decoded = y_pred_for_kinematics.to(device=current_device, dtype=self.dtype)

        current_batch_size = x_density_decoded.shape[0]
        num_points = self.num_x * self.num_y

        # --- Ensure precomputed tensors are on the correct device ---
        current_device = y_displacement_decoded.device
        if self.n_index.device != current_device:
            self.n_index = self.n_index.to(current_device)
            self.inv_mat = self.inv_mat.to(current_device)
            self.del_x_Sigma_inv = self.del_x_Sigma_inv.to(current_device)
        # --- End device transfer ---

        # 1. PDE Loss (L_PDE)
        f_x_res, f_y_res = self.balanceEq(x_density_decoded, y_displacement_decoded)
        # Reshape residuals to (batch_size, num_points, 1) for mean calculation
        loss_pde = torch.mean(f_x_res**2) + torch.mean(f_y_res**2)

        # 2. Boundary Loss (L_BC)
        # Reshape displacements and coordinates to (batch_size, num_points, C)
        u_pred_flat = y_displacement_decoded[..., 0:1].view(current_batch_size, num_points, 1)
        v_pred_flat = y_displacement_decoded[..., 1:2].view(current_batch_size, num_points, 1)
        
        stress_xx_val, stress_yy_val, stress_xy_val = self.constitutiveEq(x_density_decoded, y_displacement_decoded)
        stress_xx_flat = stress_xx_val.view(current_batch_size, num_points, 1)
        stress_yy_flat = stress_yy_val.view(current_batch_size, num_points, 1)
        stress_xy_flat = stress_xy_val.view(current_batch_size, num_points, 1)

        # Get flattened grid coordinates for masking
        grid_x_flat = self.grid_coords_flat[:, 0].unsqueeze(0).expand(current_batch_size, -1) # (B, N)
        grid_y_flat = self.grid_coords_flat[:, 1].unsqueeze(0).expand(current_batch_size, -1) # (B, N)
        
        # Ensure grid coordinates are on the correct device
        grid_x_flat = grid_x_flat.to(current_device)
        grid_y_flat = grid_y_flat.to(current_device)

        loss_bc = 0.0

        # Left Edge (x=0): Fixed Displacement (Dirichlet BC: u=0, v=0)
        left_edge_mask = (grid_x_flat < 1e-6) # Use a small tolerance for float comparison
        if torch.any(left_edge_mask):
            loss_bc += torch.mean(u_pred_flat[left_edge_mask]**2)
            loss_bc += torch.mean(v_pred_flat[left_edge_mask]**2)

        # Right Edge (x=L): Applied Tension (Neumann BC: sigma_xx = P_load, sigma_xy = 0)
        right_edge_mask = (grid_x_flat > self.L - 1e-6)
        if torch.any(right_edge_mask):
            loss_bc += torch.mean((stress_xx_flat[right_edge_mask] - self.P_load)**2)
            loss_bc += torch.mean(stress_xy_flat[right_edge_mask]**2)

        # Top Edge (y=W): Free Surface (Neumann BC: sigma_yy = 0, sigma_xy = 0)
        top_edge_mask = (grid_y_flat > self.W - 1e-6)
        if torch.any(top_edge_mask):
            loss_bc += torch.mean(stress_yy_flat[top_edge_mask]**2)
            loss_bc += torch.mean(stress_xy_flat[top_edge_mask]**2)

        # Bottom Edge (y=0): Free Surface (Neumann BC: sigma_yy = 0, sigma_xy = 0)
        bottom_edge_mask = (grid_y_flat < 1e-6)
        if torch.any(bottom_edge_mask):
            loss_bc += torch.mean(stress_yy_flat[bottom_edge_mask]**2)
            loss_bc += torch.mean(stress_xy_flat[bottom_edge_mask]**2)

        # Hole Boundary (Placeholder): If you have a hole_mask, use it here.
        # Example:
        # if hole_mask is not None and torch.any(hole_mask):
        #     loss_bc += torch.mean(u_pred_flat[hole_mask]**2)
        #     loss_bc += torch.mean(v_pred_flat[hole_mask]**2)
        
        # Total strong-form loss
        total_loss = 1*loss_pde + 100.0* loss_bc
        return total_loss
