import torch
import numpy as np
import torch.nn.functional as F
# from jax import numpy as jnp # Import jax.numpy for type checking/clarity

class DemPlateHoleLossTorch(object):
    def __init__(self, model_data, normalizers=None,
                 d_lp=2, p_lp=2, size_average_lp=True, reduction=True):
        """
        Combined PyTorch loss class for DEM Plate Hole problem, adapted for Flax models,
        using stochastic projection for gradient calculation.

        Args:
            model_definition (flax.linen.Module): The Flax model definition (e.g., an instance of FNO2D).
            model_data (dict): Dictionary containing problem parameters.
            normalizers (tuple, optional): (normalizer_x, normalizer_y) if data is normalized.
            d_lp, p_lp, size_average_lp, reduction_lp: Parameters from LpLoss (not used by this loss_fn).
        """
        super(DemPlateHoleLossTorch, self).__init__()
        # self.model_definition = model_definition # Store the Flax model definition
        self.model_data = model_data

        self.L = model_data['beam']['length']
        self.W = model_data['beam']['width']
        self.num_x = model_data['beam']['numPtsU']
        self.num_y = model_data['beam']['numPtsV']
        self.nu = model_data['beam']['nu']
        self.state = model_data['beam']['state']
        self.Emod = model_data['beam']['E']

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

        self.Wint = None # Will be initialized as a PyTorch tensor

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
        # These methods are now part of this class
        self.n_index = self._compute_neighbour_index(self.grid_coords_flat)
        self.inv_mat = self._compute_inverse_index(self.grid_coords_flat, self.n_index)
        self.del_x_Sigma_inv = self._compute_del_x_Sigma_inv(self.grid_coords_flat)
        # --- End Stochastic Projection Method Initialization ---


    def _compute_neighbour_index(self, X_f_train):
        # X_f_train: (num_points, 2)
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
        
        # Fill remaining positions with row numbers (self-index)
        row_indices = torch.arange(num_rows, device=X_f_train.device).view(-1, 1)
        neighbor_indices[neighbor_indices == -1] = row_indices.expand_as(neighbor_indices)[neighbor_indices == -1]

        return neighbor_indices

    def _compute_inverse_index(self, X_f_train, neighbor_indices):
        # X_f_train: (num_points, 2)
        # neighbor_indices: (num_points, nr)
        
        num_points = X_f_train.shape[0]
        nr = neighbor_indices.shape[1]

        # Gather neighbor coordinates
        # Create a batch index for gather (for the num_points dimension)
        # This gather is equivalent to X_f_train[neighbor_indices] if neighbor_indices were 1D
        # but for batching, we need to use gather properly.
        # input: (N, D), index: (N, nr), result: (N, nr, D)
        x_ngr = torch.gather(X_f_train.unsqueeze(1).expand(-1, nr, -1), # Input: (N, 1, D) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=neighbor_indices.unsqueeze(-1).expand(-1, -1, X_f_train.shape[-1])) # Index: (N, nr, D)
        
        dx = x_ngr - X_f_train.unsqueeze(1)  # Shape: [N, nr, 2]
        
        # Correctly compute md as a batch of (2, 2) matrices using matrix multiplication
        # dx is (N, nr, 2)
        # dx.transpose(-1, -2) is (N, 2, nr)
        # Result of matmul is (N, 2, 2)
        md = torch.matmul(dx.transpose(-1, -2), dx) 

        # Add a small epsilon for numerical stability before inverse
        md_inv = torch.linalg.inv(md + 1e-6 * torch.eye(2, dtype=self.dtype, device=X_f_train.device).unsqueeze(0)) # Shape: [N, 2, 2]
        
        # Repeat md_inv 'nr' times along a new dimension to match the expected input for calc_del_x_Sigma_inv
        # Expected shape for self.inv_mat in calc_del_x_Sigma_inv: (N, nr, 2, 2)
        md_inv_repeated = md_inv.unsqueeze(1).repeat(1, nr, 1, 1) # Shape: [N, nr, 2, 2]

        return md_inv_repeated

    def _compute_del_x_Sigma_inv(self, xx):
        # xx: (num_points, 2)
        n_index = self.n_index # (num_points, nr)
        m = n_index.shape[1] # nr
        
        # Gather neighbor coordinates
        # This needs to be done on the device where xx is.
        # For precomputation, xx is on CPU, so this is fine.
        # When used in __call__, xx will be on device, and n_index will be moved.
        x_ngr = torch.gather(xx.unsqueeze(1).expand(-1, m, -1), # Input: (N, 1, 2) -> (N, nr, D)
                             dim=0, # Gather along the point dimension (dim 0)
                             index=n_index.unsqueeze(-1).expand(-1, -1, xx.shape[-1])) # Index: (N, nr, D)
        
        x_d = x_ngr - xx.unsqueeze(1) # (num_points, nr, 2)

        # Einsum: 'ijp,ijpk->ijk'
        # i: num_points, j: nr, p: 2 (from x_d), k: 2 (from inv_mat's 3rd dim)
        # Contraction over p. Result is (num_points, nr, 2)
        # self.inv_mat is (N, nr, 2, 2)
        x_contracted = torch.einsum('ijp,ijpk->ijk', x_d, self.inv_mat)
        
        return x_contracted # Return on CPU, move to device in __call__

    # def _compute_gradient_stochastic_projection(self, scalar_field_reshaped):
    #     # scalar_field_reshaped: (batch_size, num_points, 1)
    #     # self.n_index: (num_points, nr)
    #     # self.del_x_Sigma_inv: (num_points, nr, 2) (already on device)

    #     batch_size, num_points, _ = scalar_field_reshaped.shape
    #     nr = self.n_index.shape[1]

    #     # Gather neighbors for the batch
    #     # scalar_field_reshaped: (B, N, 1)
    #     # self.n_index: (N, nr)
        
    #     # Create an expanded index tensor for the second dimension (N)
    #     # This will be (B, N, nr)
    #     # expanded_n_index = self.n_index.unsqueeze(0).expand(batch_size, -1, -1) # (B, N, nr)

    #     # Corrected torch.gather usage:
    #     # input: (B, N, 1)
    #     # index: (B, N, nr) - values are indices along dim=1
    #     # output: (B, N, nr)
    #     breakpoint()
    #     # U_ngr_temp = torch.gather(scalar_field_reshaped, 1, self.n_index) # (B, N, nr)
    #     U_ngr_temp = scalar_field_reshaped[self.n_index.tolist(),:]

    #     # Add the last dimension back to match previous U_ngr shape (B, N, nr, 1)
    #     U_ngr = U_ngr_temp.unsqueeze(-1) # (B, N, nr, 1)

    #     U_d = U_ngr - scalar_field_reshaped.unsqueeze(2) # (B, N, nr, 1)

    #     # del_x_Sigma_inv: (N, nr, 2)
    #     # Expand del_x_Sigma_inv to match batch dimension
    #     del_x_Sigma_inv_expanded = self.del_x_Sigma_inv.unsqueeze(0).expand(batch_size, -1, -1, -1) # (B, N, nr, 2)

    #     # Einsum: 'bijn,bijk->bik'
    #     # b: batch_size, i: num_points, j: nr, n: 1 (channel of U_d), k: 2 (gradient dim)
    #     # Contraction over j (nr) and n (channel).
    #     # This results in (batch_size, num_points, 2).
    #     grad = torch.einsum('bijn,bijk->bik', U_d, del_x_Sigma_inv_expanded)
        
    #     return grad # (batch_size, num_points, 2)

    # def _compute_gradient_stochastic_projection(self, u_0):
    #     # breakpoint()

    #     n_index = self.n_index
    #     m = n_index.shape[1]
    #     u_ngr = u_0[:,n_index.tolist(),:]
    #     u_d = u_ngr-u_0.unsqueeze(2).repeat(1,1,m,1)
    #     # breakpoint()
    #     grad = torch.einsum('bijp,ijk->bik', u_d, self.del_x_Sigma_inv)
    #     return grad

    def _compute_gradient_stochastic_projection(self, scalar_field_reshaped):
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
        
        # return grad[..., 0:1], grad[..., 1:2] # Return dx, dy components (B, N, 1) each

        return grad
    

    def grad_disp(self, y_displacement_field):
        # y_displacement_field: (batch_size, num_y, num_x, 2)
        batch_size = y_displacement_field.shape[0]
        num_points = self.num_x * self.num_y

        # Reshape y_displacement_field to (batch_size, num_points, 2)
        y_reshaped = y_displacement_field.view(batch_size, num_points, 2)

        # Ensure precomputed tensors are on the same device as y_reshaped
        current_device = y_reshaped.device
        if self.n_index.device != current_device:
            self.n_index = self.n_index.to(current_device)
            self.inv_mat = self.inv_mat.to(current_device)
            self.del_x_Sigma_inv = self.del_x_Sigma_inv.to(current_device)

        u_reshaped = y_reshaped[..., 0:1] # (batch_size, num_points, 1)
        v_reshaped = y_reshaped[..., 1:2] # (batch_size, num_points, 1)

        # Compute gradients for u and v using stochastic projection
        grad_u_xy = self._compute_gradient_stochastic_projection(u_reshaped) # (batch_size, num_points, 2)
        grad_v_xy = self._compute_gradient_stochastic_projection(v_reshaped) # (batch_size, num_points, 2)

        # Reshape gradients back to original grid dimensions
        dudx = grad_u_xy[..., 0:1].view(batch_size, self.num_y, self.num_x, 1)
        dudy = grad_u_xy[..., 1:2].view(batch_size, self.num_y, self.num_x, 1)
        dvdx = grad_v_xy[..., 0:1].view(batch_size, self.num_y, self.num_x, 1)
        dvdy = grad_v_xy[..., 1:2].view(batch_size, self.num_y, self.num_x, 1)
        
        return dudx, dudy, dvdx, dvdy

    def kinematicEq(self, y_displacement_field):
        dudx, dudy, dvdx, dvdy = self.grad_disp(y_displacement_field)
        return dudx, dvdy, (dudy + dvdx) # eps_xx, eps_yy, gamma_xy

    def constitutiveEq(self, x_density_decoded, y_displacement_decoded):
        # Ensure base_C_matrix is on the same device as inputs
        if self.base_C_matrix.device != x_density_decoded.device:
            self.base_C_matrix = self.base_C_matrix.to(x_density_decoded.device)

        spatial_stiffness_factor = (1.0 - x_density_decoded)
        C_spatial = self.Emod * spatial_stiffness_factor.unsqueeze(-1) * \
                    self.base_C_matrix.view(1, 1, 1, 3, 3) # Make base_C_matrix broadcastable

        eps_xx, eps_yy, eps_xy_gamma = self.kinematicEq(y_displacement_decoded)
        eps_vec = torch.cat([eps_xx, eps_yy, eps_xy_gamma], dim=-1).unsqueeze(-1)
        
        stress_vec = torch.matmul(C_spatial, eps_vec).squeeze(-1)
        return stress_vec[..., 0:1], stress_vec[..., 1:2], stress_vec[..., 2:3]

    def get_int_weights(self, batch_size, device):
        # Handle edge cases for very small grids (num_x or num_y <= 1)
        if self.num_y <= 1 or self.num_x <= 1:
            self.Wint = torch.ones((batch_size, self.num_y, self.num_x, 1), dtype=self.dtype, device=device)
            return

        # JAX: jnp.ones((n, self.num_y - 2, self.num_x - 2, 1))
        core_w = torch.ones((batch_size, self.num_y - 2, self.num_x - 2, 1), dtype=self.dtype, device=device)

        # JAX: 1 / 2 * jnp.ones((n, 1, self.num_x - 2, 1))
        tb_edge_w = 0.5 * torch.ones((batch_size, 1, self.num_x - 2, 1), dtype=self.dtype, device=device)
        
        # JAX: jnp.concatenate((top_bottom_edge, self.Wint, top_bottom_edge), axis=1)
        Wint_y_stacked = torch.cat((tb_edge_w, core_w, tb_edge_w), dim=1)

        # JAX: left_right_edge construction
        # jnp.array([[[[1 / 4]]]], dtype=self.data_type)
        corner_top_left_val = torch.tensor([[[[0.25]]]], dtype=self.dtype, device=device)
        corner_bottom_left_val = torch.tensor([[[[0.25]]]], dtype=self.dtype, device=device)

        # 1 / 2 * jnp.ones((1, self.num_y - 2, 1, 1), dtype=self.data_type)
        # This part needs careful handling for num_y = 2 where self.num_y - 2 is 0
        if self.num_y > 2:
            middle_edge_val_unrepeated = 0.5 * torch.ones((1, self.num_y - 2, 1, 1), dtype=self.dtype, device=device)
            lr_col_parts = [corner_top_left_val, middle_edge_val_unrepeated, corner_bottom_left_val]
        else: # self.num_y == 2 (or less, but handled by the initial if)
            lr_col_parts = [corner_top_left_val, corner_bottom_left_val]

        # JAX: jnp.concatenate(..., axis=1) for lr_column
        lr_column_unrepeated = torch.cat(lr_col_parts, dim=1)
        
        # JAX: jnp.repeat(left_right_edge, n, axis=0)
        lr_column = lr_column_unrepeated.repeat(batch_size, 1, 1, 1) # Repeat along batch dimension

        # JAX: jnp.concatenate((left_right_edge, self.Wint, left_right_edge), axis=2)
        self.Wint = torch.cat((lr_column, Wint_y_stacked, lr_column), dim=2)

    def __call__(self, model_input_density_tensor, y_pred):
        # breakpoint()

        # current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        current_device = torch.device('cuda')

        x_for_constitutive = model_input_density_tensor
        y_pred_for_kinematics = y_pred

        if self.normalized:
            # Make sure normalizers handle tensors on current_device and output tensors on current_device
            y_pred_for_kinematics = self.normalizer_y.decode(y_pred_for_kinematics.to(current_device))
            x_for_constitutive = self.normalizer_x.decode(x_for_constitutive.to(current_device))
        
        x_density_decoded = x_for_constitutive.to(device=current_device, dtype=self.dtype)
        y_displacement_decoded = y_pred_for_kinematics.to(device=current_device, dtype=self.dtype)

        current_batch_size = x_density_decoded.shape[0]
                # Ensure Wint is on the correct device and dtype
        if self.Wint is None or self.Wint.shape[0] != current_batch_size or \
           self.Wint.device != current_device or self.Wint.dtype != self.dtype:
            self.get_int_weights(current_batch_size, current_device)
        # Ensure base_C_matrix is on the correct device before constitutiveEq
        if self.base_C_matrix.device != current_device:
             self.base_C_matrix = self.base_C_matrix.to(current_device)

        stress_xx, stress_yy, stress_xy = self.constitutiveEq(x_density_decoded, y_displacement_decoded)
        eps_xx, eps_yy, eps_xy_gamma = self.kinematicEq(y_displacement_decoded)

        strain_energy_density = 0.5 * (eps_xx * stress_xx + eps_yy * stress_yy + eps_xy_gamma * stress_xy)
        
        # JAX implementation uses L/num_x * W/num_y for dA
        dA = (self.L / self.num_x) * (self.W / self.num_y)

        loss_int = torch.sum(strain_energy_density * self.Wint) * dA

        disp_x_all = y_displacement_decoded[..., 0:1]
        disp_x_right_edge = disp_x_all[:, :, -1:, :] # Keep last dim

        tx_weights = torch.ones_like(disp_x_right_edge, device=current_device, dtype=self.dtype)
        if self.num_y > 1: # Ensure there are at least two points to apply half-weights
            tx_weights[:, 0, :, :] /= 2.0
            tx_weights[:, -1, :, :] /= 2.0
        
        # JAX implementation uses W / (num_y - 1) for dy in boundary loss
        dy_boundary_spacing = self.W / (self.num_y - 1) if self.num_y > 1 else self.W 
        loss_bnd = torch.sum(disp_x_right_edge * tx_weights) * dy_boundary_spacing
        
        total_loss = loss_int - loss_bnd
        return total_loss
