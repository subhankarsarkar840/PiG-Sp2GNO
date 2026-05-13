"""
Batched dataset for Darcy star with interpolation-based input encoding.
This version supports batch_size > 1 for faster training.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
import sys
import time
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(parent_dir)
from scipy.io import loadmat
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from utils.utilities import *
from utils.utilities3 import *
from utils.plotting import plot_graph
from utils.lipschitz import lifshitz_embedding
from utils.Darcy_star.interpolate import interpolate_to_interior


class DarcyStarDatasetInterpolateBatched(torch.utils.data.Dataset):
    """
    Dataset for Darcy star problem with interpolation-based input encoding.
    
    This dataset precomputes:
    1. KNN graph structure (shared across all samples)
    2. Graph Laplacian eigenvectors/eigenvalues (shared across all samples)
    3. Lipschitz embeddings (shared across all samples)
    4. Interpolated boundary conditions to all interior nodes (per-sample)
    
    The dataset returns dictionaries that can be easily batched.
    """

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, normalized=False, dist_weighted_laplacian=False):
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        self.k = k
        
        # Directory to save processed data
        self.path_to_data = f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_interpolate_batched_normalized_{self.normalized}_k_{self.k}_dist_laplace'
        else:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_interpolate_batched_normalized_{self.normalized}_k_{self.k}'
            
        # Load raw data
        mat_contents = loadmat(data_path)
        self.f_bc = torch.tensor(mat_contents['BC_input_var'], dtype=torch.float)  # (K, num_bc, 3)
        self.u = torch.tensor(mat_contents['u_field'], dtype=torch.float)  # (K, N)
        self.coor = torch.tensor(mat_contents['coor'], dtype=torch.float)  # (N, 2)
        self.BC_flags = mat_contents['IC_flag'].T  # (N, 1)
        self.num_bc_nodes = self.f_bc.shape[1]
        self.N = self.coor.shape[0]
        
        print(f'Raw data shape: f_bc={self.f_bc.shape}, u={self.u.shape}, coor={self.coor.shape}, BC_flags={self.BC_flags.shape}')
        print(f'Number of boundary nodes: {self.num_bc_nodes}')
        
        # Compute graph structure if not cached
        if not os.path.exists(os.path.join(self.data_dir, 'data.pt')):
            pos_ = self.coor
            edge_index = knn_graph(pos_, k=self.k, loop=False)            
            self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
            self.dist = (pos_[self.edge_index[0]] - pos_[self.edge_index[1]]).norm(dim=-1)
            
            # Normalize edge weights
            edge_weight = 1.0 / (self.dist + 1e-6)
            threshold = 5000
            edge_weight_clipped = edge_weight.clip(min=None, max=threshold)
            min_weight = edge_weight_clipped.min()
            max_weight = edge_weight_clipped.max()
            self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
            
            # Compute Lipschitz embedding
            t1 = time.time()
            self.lips_embed = lifshitz_embedding(self.edge_index, self.dist, 16)
            print(f"lips_embedding.shape: {self.lips_embed.shape}")
            t2 = time.time()
            print(f"Time taken for lipschitz embedding: {t2-t1:.2f}s")
            
            # Plot graph structure
            pos_ = pos_.cpu()
            dm = plot_graph(pos_, edge_index, 0)

            self.N = pos_.shape[0]
            
            # Compute eigenvectors/eigenvalues
            if self.dist_weighted_laplacian:
                self.lambdas, self.U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, self.dist, self.N)
            else:
                self.lambdas, self.U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)
                
        self.make_and_save_data()
    
    def get_indices_within_radius_range(self, pos, e=0.01):
        """Get indices of points outside the inner circle."""
        squared_distances = pos[:, 0]**2 + pos[:, 1]**2
        condition = (squared_distances > 1 + e)
        indices = torch.nonzero(condition, as_tuple=False).squeeze()
        return indices
    
    def make_and_save_data(self):
        """Generate and save processed data for all samples."""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, "data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, "data.pt"))
            self.N = self.processed_data[0]['pos'].shape[0]
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            if index % 100 == 0:
                print(f"Processing sample {index}/{self.N_samples}")
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
            
        data_path = os.path.join(self.data_dir, "data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(data_path)
        self.N = self.processed_data[0]['pos'].shape[0]
        print(f"Data saved to {data_path}")

    def process_and_save_graph_fno(self, index):
        """Process a single sample and return a dictionary."""
        # Get boundary condition coordinates for this sample
        BC_coors = self.f_bc[index][..., [0, 1]]
        out_indices_f_bc = self.get_indices_within_radius_range(BC_coors)
        out_indices_pos = self.get_indices_within_radius_range(self.coor)

        # Interpolate boundary conditions to all nodes
        x_interpolated = interpolate_to_interior(
            self.coor, 
            self.BC_flags, 
            out_indices_f_bc, 
            out_indices_pos, 
            self.f_bc[index][out_indices_f_bc]
        )
        
        # Convert to tensor if needed
        if isinstance(x_interpolated, np.ndarray):
            x_interpolated = torch.tensor(x_interpolated, dtype=torch.float)
        
        # Ensure shape is (N, 1)
        if x_interpolated.dim() == 1:
            x_interpolated = x_interpolated.unsqueeze(-1)

        data_dict = {
            'x': x_interpolated,  # (N, 1) interpolated values
            'BC_flags': self.BC_flags,  # (N, 1) boundary flags
            'f_bc': self.f_bc[index],  # (num_bc, 3) boundary condition data
            'y': self.u[index],  # (N,) ground truth solution
            'lambdas': self.lambdas,  # (K,) eigenvalues
            'U': self.U,  # (N, K) eigenvectors
            'edge_index': self.edge_index,  # (2, E) edge indices
            'edge_weight': self.edge_weight,  # (E,) normalized edge weights
            'edge_dist': self.dist,  # (E,) edge distances
            'lifshitz_embedding': self.lips_embed,  # (N, lif_dim) lipschitz embedding
            'pos': self.coor  # (N, 2) node coordinates
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples


def collate_batch_interpolate(batch_list):
    """
    Custom collate function to stack batch data properly for interpolate model.
    
    Args:
        batch_list: List of dictionaries from dataset
        
    Returns:
        Dictionary with batched tensors
    """
    B = len(batch_list)
    
    # Stack all tensors along batch dimension
    x = torch.stack([b['x'] for b in batch_list], dim=0)  # (B, N, 1)
    y = torch.stack([b['y'] for b in batch_list], dim=0)  # (B, N)
    f_bc = torch.stack([b['f_bc'] for b in batch_list], dim=0)  # (B, num_bc, 3)
    U = torch.stack([b['U'] for b in batch_list], dim=0)  # (B, N, K)
    lambdas = torch.stack([b['lambdas'] for b in batch_list], dim=0)  # (B, K)
    edge_index = torch.stack([b['edge_index'] for b in batch_list], dim=0)  # (B, 2, E)
    edge_weight = torch.stack([b['edge_weight'] for b in batch_list], dim=0)  # (B, E)
    edge_dist = torch.stack([b['edge_dist'] for b in batch_list], dim=0)  # (B, E)
    pos = torch.stack([b['pos'] for b in batch_list], dim=0)  # (B, N, 2)
    
    # lifshitz_embedding is shared across samples
    lifshitz_embedding = batch_list[0]['lifshitz_embedding']  # (N, lif_dim)
    
    # BC_flags is shared
    BC_flags = batch_list[0]['BC_flags']
    
    return {
        'x': x,
        'y': y,
        'f_bc': f_bc,
        'U': U,
        'lambdas': lambdas,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'edge_dist': edge_dist,
        'pos': pos,
        'lifshitz_embedding': lifshitz_embedding,
        'BC_flags': BC_flags
    }


if __name__ == "__main__":
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-DCON/Darcy_star/Darcy_star.mat'
    ntrain = 800
    ntest = 200
    k = 20
    dataset_name = 'darcy_star_interpolate_batched'
    normalized = False
    dist_weighted_laplacian = False
    
    dataset = DarcyStarDatasetInterpolateBatched(
        data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian
    )
    
    print(f'Dataset loaded with {len(dataset)} samples')
    print(f'Sample 0 keys: {dataset[0].keys()}')
    print(f'Sample 0 x shape: {dataset[0]["x"].shape}')
    print(f'Sample 0 y shape: {dataset[0]["y"].shape}')
    print(f'Sample 0 pos shape: {dataset[0]["pos"].shape}')
    
    # Test collate function
    from torch.utils.data import DataLoader
    
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_batch_interpolate)
    batch = next(iter(loader))
    print(f'\nBatched data shapes:')
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f'  {k}: {v.shape}')
        elif isinstance(v, np.ndarray):
            print(f'  {k}: {v.shape}')
        else:
            print(f'  {k}: {type(v)}')
