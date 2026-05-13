"""
This code defines grident functions
"""

import torch
from torch import Tensor                  # tensor node in the computation graph
import torch.nn as nn                     # neural networks
import torch.optim as optim               # optimizers e.g. gradient descent, ADAM, etc.

#from scipy.stats import qmc
import numpy as np

#Set default dtype to float32
torch.set_default_dtype(torch.float)
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')

class gradientfree(nn.Module):
    def __init__(self,x_f_train):
        super(gradientfree,self).__init__() #call __init__ from parent class 
        self.loss_function = nn.MSELoss(reduction ='mean') # THIS CAN BE lP_LOSS
        self.nr = 30  # 50
        # Grid steps: dx = 100/49 ~ 2.04, dy = 100/49 ~ 2.04, dz = 20/4 = 5.0
        # Radius needs to cover enough points.
        # With 50 neighbors, we need a radius slightly larger than the local spacing.
        # Let's set it to capture the local cluster.
        # sqrt(2.04^2 + 2.04^2 + 5^2) approx 5.8. 
        # Let's try 8.0 to be safe and ensure connectivity.
        # self.radius = 8.0
        self.radius = 0.15
        self.x_f_train = x_f_train
        self.visualize_neighborhood(x_f_train, num_samples=3, save_path='neighborhood_check.png')
        """
         x:  [0, 100]
         y:  [0, 100]
         z:  [0, 20]
         grid resolution is (50, 50, 5)
        """
        
        """# Example usage in your script:
        self.visualize_neighborhood(x_f_train, num_samples=3, save_path='neighborhood_check.png')
        """

    def neighbour_index(self,X_f_train):

        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        for j in range(X_f_train.shape[0]): 
            ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
            x = X_f_train[j,:][None,:]
            n = x.shape[1]
            # Use dim=1 for norm
            dists = torch.linalg.norm(X_f_train-x,dim=1)
            ngr1_d = torch.where(dists<radius)[0].tolist()
            
            # Sort by distance to get closest neighbors first
            local_dists = dists[ngr1_d]
            sorted_indices = torch.argsort(local_dists)
            ngr1_d = [ngr1_d[i] for i in sorted_indices]
            
            ngr1[0:min(len(ngr1_d), nr)] = ngr1_d[0:min(len(ngr1_d), nr)]
            zn[j,:] = torch.tensor(ngr1)[0:nr]
        return zn 
    
    def inverse_index(self,X_f_train):

        nr = self.nr
        radius = self.radius
        zn = torch.zeros([X_f_train.shape[0],nr],dtype=torch.int32).to(device)
        zmd = torch.zeros([X_f_train.shape[0],X_f_train.shape[1],X_f_train.shape[1]]).to(device)
        for j in range(X_f_train.shape[0]): 
                ngr1 = (torch.ones([1,nr],dtype=torch.int32)*j)[0].tolist()
                x = X_f_train[j,:][None,:]
                n = x.shape[1]
                md = torch.zeros((n,n)).to(device)
                
                dists = torch.linalg.norm(X_f_train-x,dim=1)
                ngr1_d = torch.where(dists<radius)[0].tolist()
                
                local_dists = dists[ngr1_d]
                sorted_indices = torch.argsort(local_dists)
                ngr1_d = [ngr1_d[i] for i in sorted_indices]
                
                limit = min(len(ngr1_d), nr)
                ngr1[0:limit] = ngr1_d[0:limit]
                zn[j,:] = torch.tensor(ngr1)[0:nr]
                
                xd = X_f_train[ngr1[0:nr],:][None,:]-x
                md = torch.einsum('abi,abj->aij',xd,xd)
                # Regularization for inverse stability
                md = md + 1e-6 * torch.eye(n).to(device).unsqueeze(0)
                md_inv = torch.inverse(md)
                zmd[j,:,:] = md_inv
        return zmd


    def visualize_neighborhood(self, x_f_train, num_samples=3, save_path='neighborhood_vis_3d.png'):
        """
        Visualizes the neighborhood of sample points in 3D.
        
        Args:
            x_f_train (torch.Tensor): All points in the domain (N, 3).
            num_samples (int): Number of random sample points to visualize.
            save_path (str): Path to save the visualization plot.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        # Ensure inputs are on CPU for plotting
        x_f_train_cpu = x_f_train.detach().cpu()
        
        # Get neighbor indices
        # Note: neighbour_index expects input on device
        zn = self.neighbour_index(x_f_train)
        zn_cpu = zn.detach().cpu().long()
        
        # Select random sample indices
        N = x_f_train.shape[0]
        sample_indices = np.random.choice(N, num_samples, replace=False)
        
        fig = plt.figure(figsize=(15, 5 * num_samples))
        
        for i, idx in enumerate(sample_indices):
            ax = fig.add_subplot(num_samples, 1, i+1, projection='3d')
            
            # Plot all points (optional, can be slow for large N, maybe plot subset or just neighbors context)
            # Plotting a subset of background points for context
            if N > 1000:
                bg_indices = np.random.choice(N, 1000, replace=False)
                ax.scatter(x_f_train_cpu[bg_indices, 0], x_f_train_cpu[bg_indices, 1], x_f_train_cpu[bg_indices, 2], 
                           c='lightgray', alpha=0.1, s=1, label='Domain Points')
            else:
                ax.scatter(x_f_train_cpu[:, 0], x_f_train_cpu[:, 1], x_f_train_cpu[:, 2], 
                           c='lightgray', alpha=0.1, s=1, label='Domain Points')
            
            # Plot the center point
            center = x_f_train_cpu[idx]
            ax.scatter(center[0], center[1], center[2], c='red', s=50, marker='*', label='Center Point')
            
            # Plot neighbors
            neighbor_indices = zn_cpu[idx]
            neighbors = x_f_train_cpu[neighbor_indices]
            
            # Filter out dummy indices if any (self-index check might be needed depending on implementation)
            # Assuming neighbour_index returns valid indices or self index for padding
            
            ax.scatter(neighbors[:, 0], neighbors[:, 1], neighbors[:, 2], c='blue', s=20, alpha=0.6, label='Neighbors')
            
            # Draw lines from center to neighbors
            for neighbor in neighbors:
                ax.plot([center[0], neighbor[0]], [center[1], neighbor[1]], [center[2], neighbor[2]], 'k-', alpha=0.2)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Neighborhood of Point {idx}')
            ax.legend()
            
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Neighborhood visualization saved to {save_path}")

    def loss_BC_Dirichlet(self, up, usol):
        """
        Dirichlet boundary condition: p = p_0
        Enforces prescribed pressure values on boundary faces.
        """
        loss_u = self.loss_function(up, usol)
        return loss_u
    
    def loss_BC_Neumann(self, u_grad, boundary_points, boundary_normals):
        """
        Neumann boundary condition: v·n = 0 (no-flow boundary)
        Since v = -(k/μ) ∇p, the condition becomes:  ∇p · n = 0
        
        Args:
            u_grad: Gradient of pressure at boundary points (B, N_bc, 3)
            boundary_points: Not used but kept for interface consistency
            boundary_normals: Normal vectors at boundary faces (N_bc, 3)
        Returns:
            Neumann boundary loss
        """
        # Compute ∇p · n for each boundary point
        # u_grad is (B, N_bc, 3), boundary_normals is (N_bc, 3)
        # Result should be (B, N_bc, 1)
        
        # Expand normals to match batch dimension
        normals_expanded = boundary_normals.unsqueeze(0)  # (1, N_bc, 3)
        
        # Dot product: sum over dimension axis (last dim)
        flux = torch.sum(u_grad * normals_expanded, dim=-1, keepdim=True)  # (B, N_bc, 1)
        
        # Target is zero (no-flow)
        target = torch.zeros_like(flux)
        loss_neumann = self.loss_function(flux, target)
        
        return loss_neumann
    
    def loss_BC(self, up, usol):
        """Legacy interface for Dirichlet BC"""
        return self.loss_BC_Dirichlet(up, usol)
    
    def grad1(self, xx, u_0, n_index, inv_mat):
        # xx: (N, 3) - Coordinates
        # u_0: (B, N, 1) - Scalar field (e.g., pressure or permeability)
        # n_index: (N, k) - Neighbor indices
        # inv_mat: (N, 3, 3) - Inverse moment matrix
        
        if u_0.dim() == 2:
             u_0 = u_0.unsqueeze(0) # Handle (N, 1) case -> (1, N, 1)
        
        B, N, _ = u_0.shape
        k = n_index.shape[1]
        D = xx.shape[1] # Dimension (3 for 3D)

        # Ensure n_index is long
        n_index = n_index.long()
             
        # Get coordinates of neighbors
        # x_ngr: (N, k, 3)
        # Use simple indexing since xx is (N, 3) and n_index is (N, k)
        # To gather, we need to treat n_index as indices into the first dim of xx
        # Since n_index[i] are neighbors of point i, we can use simple indexing
        # if we expand properly or use advanced indexing.
        # Efficient way:
        # x_ngr = xx[n_index] # This works if xx is (N, 3) and n_index is (N, k) -> (N, k, 3)
        x_ngr = xx[n_index] 
        
        # Get values of u at neighbors
        # u_0 is (B, N, 1).
        # We need to gather neighbor values for each batch.
        # u_ngr should be (B, N, k, 1)
        # Expand n_index to (B, N, k)
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, k)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, k)
        
        # Gather u values
        u_ngr = u_0[batch_indices, expanded_n_index, :] # (B, N, k, 1)
        
        # Differences
        x_d = x_ngr - xx.unsqueeze(1) # (N, k, 3)
        u_d = u_ngr - u_0.unsqueeze(2) # (B, N, k, 1)
        
        # We want v = sum_k (u_d * x_d)
        # u_d (B, N, k, 1). x_d (N, k, 3) -> broadcast to (B, N, k, 3)
        
        # Result (B, N, 3)
        # sum over k (dim 2)
        u_ds = torch.sum(u_d * x_d.unsqueeze(0), dim=2) 
        
        # zd = inv_mat * u_ds
        # inv_mat (N, 3, 3). u_ds (B, N, 3).
        # einsum 'nij, bnj -> bni'
        # inv_mat[n, i, j] * u_ds[b, n, j] -> out[b, n, i]
        zd = torch.einsum('nij, bnj -> bni', inv_mat, u_ds)
        return zd
    
    def grad2(self, xx, u_x_t, n_index, inv_mat):
        # u_x_t: (B, N, 3) - Gradient field
        
        if u_x_t.dim() == 2:
            u_x_t = u_x_t.unsqueeze(0)

        B, N, D = u_x_t.shape
        k = n_index.shape[1]
        n_index = n_index.long()
        
        # Gather neighbor gradients
        # u_xngr: (B, N, k, 3)
        batch_indices = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, k)
        expanded_n_index = n_index.unsqueeze(0).expand(B, N, k)
        u_xngr = u_x_t[batch_indices, expanded_n_index, :]
        
        # Gradient difference
        u_xd = u_xngr - u_x_t.unsqueeze(2) # (B, N, k, 3)
        
        # Coordinate difference
        x_ngr = xx[n_index] # (N, k, 3)
        x_d = x_ngr - xx.unsqueeze(1) # (N, k, 3)
        
        # Outer product and sum
        # u_xd (B, N, k, 3) -> (B, N, k, 3, 1)
        # x_d (1, N, k, 3) -> (1, N, k, 1, 3)
        # prod (B, N, k, 3, 3)
        prod = u_xd.unsqueeze(-1) * x_d.unsqueeze(0).unsqueeze(-2) 
        
        # Sum over neighbors k
        u_xds = torch.sum(prod, dim=2) # (B, N, 3, 3)
        
        # Multiply by inv_mat to get derivatives of gradients
        # u_xds corresponds to sum( (grad_u_j - grad_u_i) * (x_j - x_i)^T )
        # We need to multiply by inv_mat to extract the Jacobian of the gradient (Hessian)
        # tensor structure: u_xds[b, n, u_comp, x_comp]
        # inv_mat[n, x_comp, deriv_dir]
        # Result: zdd[b, n, u_comp, deriv_dir]
        # einsum 'bnij, njl -> bnil'
        zdd = torch.einsum('bnij, njl -> bnil', u_xds, inv_mat)
        
        return zdd
    
    def loss_PDE(self,s_xy,x_to_train_f,u,n_index,inv_mat):


        # s_xy is the permeability field 'a' (B, N, 1)
        # u is the pressure field 'p' (B, N, 1)
        
        # Compute gradients of u
        u_grad = self.grad1(x_to_train_f,u,n_index,inv_mat) # (B, N, 3) -> u_x, u_y, u_z
        
        # Compute gradients of a (permeability)
        a_grad = self.grad1(x_to_train_f,s_xy,n_index,inv_mat) # (B, N, 3) -> a_x, a_y, a_z
        
        # Compute second derivatives of u (Hessian)
        u_hess = self.grad2(x_to_train_f,u_grad,n_index,inv_mat) # (B, N, 3, 3)
        
        # Extract components
        # u_grad is (B, N, 3)
        u_x, u_y, u_z = u_grad[:,:,0:1], u_grad[:,:,1:2], u_grad[:,:,2:3]
        a_x, a_y, a_z = a_grad[:,:,0:1], a_grad[:,:,1:2], a_grad[:,:,2:3]
        
        # u_hess is (B, N, 3, 3). indices are [u_component, derivative_direction]
        # We want divergence of gradient, i.e., u_xx + u_yy + u_zz
        # u_xx is derivative of u_x w.r.t x -> index [0, 0]
        # u_yy is derivative of u_y w.r.t y -> index [1, 1]
        # u_zz is derivative of u_z w.r.t z -> index [2, 2]
        
        u_xx = u_hess[:,:,0,0].unsqueeze(2)
        u_yy = u_hess[:,:,1,1].unsqueeze(2)
        u_zz = u_hess[:,:,2,2].unsqueeze(2)
        
        # Darcy equation: div(a * grad(u)) = 0
        # expanded: a * laplacian(u) + grad(a) . grad(u) = 0

        term1 = s_xy * (u_xx + u_yy + u_zz)
        term2 = a_x * u_x + a_y * u_y + a_z * u_z
        
        res = term1 + term2
        
        target = torch.zeros_like(res)
        loss_f = self.loss_function(res, target)
        return  loss_f     


    def visualize_bc_faces(self, u_tensor, sx, sy, sz, batch_idx=0, fig_title="u"):
        import matplotlib.pyplot as plt
        from pathlib import Path


        """
        u_tensor : [B, N, 1] or [B, N] tensor used in PI loss (flattened in C order)
        Shows x=0/x=-1, y=0/y=-1, z=0/z=-1 faces for one sample.
        """
        # with torch.no_grad():
        #     # reshape and swap the first two axes so axis0→X, axis1→Y
        #     #arr = u_tensor[batch_idx].view(sx, sy, sz).permute(1, 0, 2).cpu().numpy()
        #     arr = u_tensor[batch_idx].view(sx, sy, sz).permute(1, 0, 2).cpu().numpy()
        arr = u_tensor[batch_idx].detach().cpu().numpy()

        faces = {
            "x0":  arr[0, :, :],        # X = 0
            "x1":  arr[-1, :, :],       # X = end
            "y0":  arr[:, 0, :],        # Y = 0
            "y1":  arr[:, -1, :],       # Y = end
            "z0":  arr[:, :, 0],        # Z = 0
            "z1":  arr[:, :, -1],       # Z = end
        }

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle(f"{fig_title} faces (sample {batch_idx})")
        for ax, (name, face) in zip(axes.ravel(), faces.items()):
            im = ax.imshow(face, origin="lower", cmap="viridis")
            ax.set_title(name)
            plt.colorbar(im, ax=ax, shrink=0.7)
        plt.tight_layout()
        out_path = Path('BC_faces.png')
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[BC plot] saved to {out_path.resolve()}")

        # usage inside the training loop, before applying BC loss:
        
    def loss(self, s_xy, u, u_target, x_to_train_f, n_index, inv_mat, sx=50, sy=50, sz=5):
        """
        Complete physics-informed loss for 3D Darcy flow.
        
        Args:
            s_xy: Permeability field (B, N, 1)
            u: Pressure field prediction (B, N, 1)
            u_target: Target pressure field (B, N, 1) - for Dirichlet BC
            x_to_train_f: Spatial coordinates (N, 3)
            n_index: Neighbor indices (N, nr)
            inv_mat: Inverse moment matrices (N, 3, 3)
            sx, sy, sz: Grid dimensions
            
        Returns:
            Total physics loss combining PDE, Dirichlet BC, and Neumann BC
        """
        B = u.shape[0]
        N = u.shape[1]
        
        # ============ PDE Loss (Interior) ============
        pde_loss = self.loss_PDE(s_xy, x_to_train_f, u, n_index, inv_mat)
        
        # Reshape to 3D grid for boundary extraction.
        # PyTorch stores flattened tensors in row-major (y-major) order, so we swap axes
        # to obtain arrays aligned as (y, x, z) consistently.
        u_grid = u.view(B, sx, sy, sz)#.permute(0, 2, 1, 3).contiguous()
        u_target_grid = u_target.view(B, sx, sy, sz)#.permute(0, 2, 1, 3).contiguous()
        k_grid = s_xy.view(B, sx, sy, sz)#.permute(0, 2, 1, 3).contiguous()
        nx, ny, nz = u_grid.shape[1], u_grid.shape[2], u_grid.shape[3]
        
        # ============ Dirichlet BC Loss (Y-faces) ============
        # Paper/setup: y=0 (inlet) -> p = 1, y=Ymax (outlet) -> p = 0.
        bc_y0_pred = u_grid[:, :, 0, :]   # (B, nx, nz)
        bc_y1_pred = u_grid[:, :, -1, :]  # (B, nx, nz)
        bc_y0_target = u_target_grid[:, :, 0, :]
        bc_y1_target = u_target_grid[:, :, -1, :]
        
        # Flatten Dirichlet boundaries
        dirichlet_pred = torch.cat([
            bc_y0_pred.reshape(B, -1),
            bc_y1_pred.reshape(B, -1)
        ], dim=1).unsqueeze(-1)  # (B, 2*nx*nz, 1)
        
        dirichlet_target = torch.cat([
            bc_y0_target.reshape(B, -1),
            bc_y1_target.reshape(B, -1)
        ], dim=1).unsqueeze(-1)  # (B, 2*nx*nz, 1)
        
        dirichlet_loss = self.loss_BC_Dirichlet(dirichlet_pred, dirichlet_target)
        
        # ============ Neumann BC Loss (X and Z faces) ============
        # Enforce zero flux: q_n = -k ∇p · n = 0  on x=0, x=Xmax, z=0, z=Zmax.
        
        # Compute pressure gradients everywhere
        u_grad = self.grad1(x_to_train_f, u, n_index, inv_mat)  # (B, N, 3)
        
        # Reshape gradients to 3D grid
        u_grad_grid = u_grad.view(B, sx, sy, sz, 3)#.permute(0, 2, 1, 3, 4).contiguous()
        grad_x = u_grad_grid[..., 0]  # shape (B, ny, nx, nz)
        grad_z = u_grad_grid[..., 2]
        
        # Compute fluxes q = -k ∇p·n on each boundary
        flux_x0 =  k_grid[:, 0, :, :] * grad_x[:, 0, :, :]    # normal = (-1,0,0)
        flux_x1 = -k_grid[:, -1, :, :] * grad_x[:, -1, :, :]  # normal = (+1,0,0)
        flux_z0 =  k_grid[:, :, :, 0] * grad_z[:, :, :, 0]    # normal = (0,0,-1)
        flux_z1 = -k_grid[:, :, :, -1] * grad_z[:, :, :, -1]  # normal = (0,0,+1)
        
        # Flatten and concatenate all Neumann fluxes
        neumann_fluxes = torch.cat([
            flux_x0.reshape(B, -1),
            flux_x1.reshape(B, -1),
            flux_z0.reshape(B, -1),
            flux_z1.reshape(B, -1)
        ], dim=1)  # (B, 2*ny*nz + 2*ny*nx)
        
        # Target is zero for no-flow
        neumann_target = torch.zeros_like(neumann_fluxes)
        
        # Compute Neumann loss
        neumann_loss = self.loss_function(neumann_fluxes, neumann_target)
        
        # ============ Combined Loss ============
        # Weight the losses
        # Dirichlet BC loss: 1000.0 (highest priority - correct boundary pressures)
        # Neumann BC loss: 500.0 (enforcing no-flow is critical)
        # PDE loss: 1.0 (base priority - interior consistency)
        
        total_loss = 10.0*pde_loss + 1.0* neumann_loss + 50.0 * dirichlet_loss
        
        return total_loss, {
            'pde_loss': pde_loss.item(),
            'neumann_loss': neumann_loss.item(),
            'dirichlet_loss': dirichlet_loss.item()
        }
        
    # def loss(self, s_xy, u, u_target, x_to_train_f, n_index, inv_mat, sx=50, sy=50, sz=5):
    #     """
    #     Complete physics-informed loss for 3D Darcy flow.
        
    #     Args:
    #         s_xy: Permeability field (B, N, 1)
    #         u: Pressure field prediction (B, N, 1)
    #         u_target: Target pressure field (B, N, 1) - for Dirichlet BC
    #         x_to_train_f: Spatial coordinates (N, 3)
    #         n_index: Neighbor indices (N, nr)
    #         inv_mat: Inverse moment matrices (N, 3, 3)
    #         sx, sy, sz: Grid dimensions
            
    #     Returns:
    #         Total physics loss combining PDE, Dirichlet BC, and Neumann BC
    #     """
    #     B = u.shape[0]
    #     N = u.shape[1]
        
    #     # ============ PDE Loss (Interior) ============
    #     pde_loss = self.loss_PDE(s_xy, x_to_train_f, u, n_index, inv_mat)
        
    #     # Reshape to 3D grid for boundary extraction
    #     u_grid = u.view(B, sx, sy, sz)
    #     u_target_grid = u_target.view(B, sx, sy, sz)
        
    #     # ============ Dirichlet BC Loss (X-faces) ============
    #     # X=0 (inlet) and X=100 (outlet) have prescribed pressure
    #     # Extract predictions
    #     bc_x0_pred = u_grid[:, 0, :, :]  # (B, sy, sz)
    #     bc_x1_pred = u_grid[:, -1, :, :]  # (B, sy, sz)
        
    #     # Extract targets
    #     bc_x0_target = u_target_grid[:, 0, :, :]  # (B, sy, sz)
    #     bc_x1_target = u_target_grid[:, -1, :, :]  # (B, sy, sz)
        
    #     # Flatten Dirichlet boundaries
    #     dirichlet_pred = torch.cat([
    #         bc_x0_pred.reshape(B, -1),
    #         bc_x1_pred.reshape(B, -1)
    #     ], dim=1).unsqueeze(-1)  # (B, 2*sy*sz, 1)
        
    #     dirichlet_target = torch.cat([
    #         bc_x0_target.reshape(B, -1),
    #         bc_x1_target.reshape(B, -1)
    #     ], dim=1).unsqueeze(-1)  # (B, 2*sy*sz, 1)
        
    #     # Compute Dirichlet loss
    #     # self.visualize_bc_faces(u_grid, sx, sy, sz, batch_idx=0, fig_title="target u")
    #     breakpoint()
    #     dirichlet_loss = self.loss_BC_Dirichlet(dirichlet_pred, dirichlet_target)
        
    #     # ============ Neumann BC Loss (Y and Z faces) ============
    #     # Y=0, Y=100, Z=0, Z=20 have no-flow condition: ∇p·n = 0
        
    #     # Compute pressure gradients everywhere
    #     u_grad = self.grad1(x_to_train_f, u, n_index, inv_mat)  # (B, N, 3)
        
    #     # Reshape gradients to 3D grid
    #     u_grad_grid = u_grad.view(B, sx, sy, sz, 3)
        
    #     # Extract gradients at Neumann boundaries
    #     grad_y0 = u_grad_grid[:, :, 0, :, :]   # (B, sx, sz, 3) at Y=0
    #     grad_y1 = u_grad_grid[:, :, -1, :, :]  # (B, sx, sz, 3) at Y=100
    #     grad_z0 = u_grad_grid[:, :, :, 0, :]   # (B, sx, sy, 3) at Z=0
    #     grad_z1 = u_grad_grid[:, :, :, -1, :]  # (B, sx, sy, 3) at Z=20
        
    #     # Compute normal fluxes: ∇p·n
    #     # Y=0: normal = (0, -1, 0) → flux = -∂p/∂y
    #     flux_y0 = -grad_y0[:, :, :, 1]  # (B, sx, sz)
    #     # Y=100: normal = (0, +1, 0) → flux = +∂p/∂y
    #     flux_y1 = grad_y1[:, :, :, 1]   # (B, sx, sz)
    #     # Z=0: normal = (0, 0, -1) → flux = -∂p/∂z
    #     flux_z0 = -grad_z0[:, :, :, 2]  # (B, sx, sy)
    #     # Z=20: normal = (0, 0, +1) → flux = +∂p/∂z
    #     flux_z1 = grad_z1[:, :, :, 2]   # (B, sx, sy)
        
    #     # Flatten and concatenate all Neumann fluxes
    #     neumann_fluxes = torch.cat([
    #         flux_y0.reshape(B, -1),
    #         flux_y1.reshape(B, -1),
    #         flux_z0.reshape(B, -1),
    #         flux_z1.reshape(B, -1)
    #     ], dim=1)  # (B, 2*sx*sz + 2*sx*sy)
        
    #     # Target is zero for no-flow
    #     neumann_target = torch.zeros_like(neumann_fluxes)
        
    #     # Compute Neumann loss
    #     neumann_loss = self.loss_function(neumann_fluxes, neumann_target)
        
    #     # ============ Combined Loss ============
    #     # Weight the losses
    #     # Dirichlet BC loss: 1000.0 (highest priority - correct boundary pressures)
    #     # Neumann BC loss: 500.0 (enforcing no-flow is critical)
    #     # PDE loss: 1.0 (base priority - interior consistency)
        
    #     total_loss = 1.0*pde_loss + 1000.0* neumann_loss + 500.0 * dirichlet_loss
        
    #     return total_loss, {
    #         'pde_loss': pde_loss.item(),
    #         'neumann_loss': neumann_loss.item(),
    #         'dirichlet_loss': dirichlet_loss.item()
    #     }
   
