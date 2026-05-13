import torch
import numpy as np

def extract_sampled_bc_flags(tensor, flag_BCxy, flag_BCy, flag_BC_load, sample_step=4, device='cpu'):
    """
    Extracts sampled interior points and BC points from the input tensor, along with new BC flags.

    Args:
        tensor (np.ndarray or torch.Tensor): Input tensor of shape [N, 2] (e.g., coors, u, or v).
        flag_BCxy (np.ndarray): Flag array indicating BC_xy condition.
        flag_BCy (np.ndarray): Flag array indicating BC_y condition.
        flag_BC_load (np.ndarray): Flag array indicating BC_load condition.
        sample_step (int, optional): Step size for sampling interior points. Default is 4.
        device (str, optional): Device to store tensors ('cpu' or 'cuda'). Default is 'cpu'.

    Returns:
        x_f_train_new (torch.Tensor): Concatenated tensor of sampled interior and BC points.
        flag_BCxy_new_full (torch.Tensor): BC_xy flag tensor for indexing.
        flag_BCy_new_full (torch.Tensor): BC_y flag tensor for indexing.
        flag_BC_load_new_full (torch.Tensor): BC_load flag tensor for indexing.
        flag (torch.Tensor): Flag tensor for extracting x_f_train_new from x_f_train.
    """
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()
    
    # Extract interior and BC points
    interior_indices = np.where(flag_BCxy + flag_BC_load + flag_BCy == 0)[0]
    x_f_interior_all = tensor[interior_indices, :]
    x_f_interior_sampled = x_f_interior_all[::sample_step, :]
    
    BC_indices = np.where(flag_BCxy + flag_BCy + flag_BC_load == 1)[0]
    x_f_BC = tensor[BC_indices, :]
    
    # Extract BC flags corresponding to BC indices
    flag_BCxy_new = flag_BCxy[BC_indices]
    flag_BCy_new = flag_BCy[BC_indices]
    flag_BC_load_new = flag_BC_load[BC_indices]
    
    # Concatenate interior and BC points
    x_f_train_new = torch.tensor(np.concatenate([x_f_interior_sampled, x_f_BC], axis=0), 
                                 dtype=torch.float32, device=device)
    
    # Create flag arrays for the new tensor
    num_interior = x_f_interior_sampled.shape[0]
    
    flag_BCxy_new_full = torch.tensor(np.concatenate([np.zeros(num_interior)[:, None], flag_BCxy_new]), 
                                      dtype=torch.float32, device=device)
    flag_BCy_new_full = torch.tensor(np.concatenate([np.zeros(num_interior)[:, None], flag_BCy_new]), 
                                     dtype=torch.float32, device=device)
    flag_BC_load_new_full = torch.tensor(np.concatenate([np.zeros(num_interior)[:, None], flag_BC_load_new]), 
                                         dtype=torch.float32, device=device)
    
    N = tensor.shape[0]
    flag = np.zeros(N)
    sampled_indices = interior_indices[::sample_step] 
    flag[sampled_indices] = 1
    flag[BC_indices] = 1
    
    return x_f_train_new, flag_BCxy_new_full, flag_BCy_new_full, flag_BC_load_new_full, flag






# import torch
# import numpy as np

# def extract_sampled_bc_flags(tensor, flag_BCxy, flag_BCy, flag_BC_load, sample_step=4, device='cpu'):
#     """
#     Extracts sampled interior points and BC points from the input tensor, along with new BC flags.

#     Args:
#         tensor (np.ndarray or torch.Tensor): Input tensor of shape [N, 2] (e.g., coors, u, or v).
#         flag_BCxy (np.ndarray): Flag array indicating BC_xy condition.
#         flag_BCy (np.ndarray): Flag array indicating BC_y condition.
#         flag_BC_load (np.ndarray): Flag array indicating BC_load condition.
#         sample_step (int, optional): Step size for sampling interior points. Default is 4.
#         device (str, optional): Device to store tensors ('cpu' or 'cuda'). Default is 'cpu'.

#     Returns:
#         x_f_train_new (torch.Tensor): Concatenated tensor of sampled interior and BC points.
#         flag_BCxy_new_full (torch.Tensor): BC_xy flag tensor for indexing.
#         flag_BCy_new_full (torch.Tensor): BC_y flag tensor for indexing.
#         flag_BC_load_new_full (torch.Tensor): BC_load flag tensor for indexing.
#         flag (torch.Tensor or np.ndarray): Flag tensor of shape [N] for extracting x_f_train_new from tensor.
#     """
#     if isinstance(tensor, torch.Tensor):
#         tensor = tensor.cpu().numpy()
    
#     N = tensor.shape[0]  # Total number of points
#     flag = np.zeros(N)  # Initialize flag array with zeros
    
#     # Extract interior and BC points
#     interior_indices = np.where(flag_BCxy + flag_BC_load + flag_BCy == 0)[0]
#     x_f_interior_all = tensor[interior_indices, :]
#     x_f_interior_sampled = x_f_interior_all[::sample_step, :]
#     sampled_indices = interior_indices[::sample_step]  # Get sampled indices
    
#     BC_indices = np.where(flag_BCxy + flag_BCy + flag_BC_load == 1)[0]
#     x_f_BC = tensor[BC_indices, :]
    
#     # Extract BC flags corresponding to BC indices
#     flag_BCxy_new = flag_BCxy[BC_indices][:, None]  # Ensure shape [num_BC, 1]
#     flag_BCy_new = flag_BCy[BC_indices][:, None]
#     flag_BC_load_new = flag_BC_load[BC_indices][:, None]
    
#     # Concatenate interior and BC points
#     x_f_train_new = torch.tensor(np.concatenate([x_f_interior_sampled, x_f_BC], axis=0), 
#                                  dtype=torch.float32, device=device)
    
#     # Update flag array
#     flag[sampled_indices] = 1
#     flag[BC_indices] = 1
    
#     # Convert flag array to tensor if working with PyTorch
#     flag = torch.tensor(flag, dtype=torch.float32, device=device) if isinstance(tensor, torch.Tensor) else flag
    
#     return x_f_train_new, flag_BCxy_new, flag_BCy_new, flag_BC_load_new, flag
