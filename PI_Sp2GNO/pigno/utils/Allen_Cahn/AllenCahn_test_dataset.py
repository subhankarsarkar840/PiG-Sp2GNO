"""
Allen-Cahn Test Dataset with configurable number of timesteps
==============================================================
This dataset class supports loading Allen-Cahn test data with a configurable
number of prediction timesteps (T) for testing trained models.
"""

import os
import sys
import torch
import numpy as np
import scipy.io
import time
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(parent_dir)
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader, Subset
from collections import OrderedDict
from utils.utilities import *
from utils.utilities3 import *
from utils.plotting import plot_graph
import h5py
from utils.lipschitz import lifshitz_embedding


class AllenCahnTestDataset(torch.utils.data.Dataset):
    """
    Allen-Cahn test dataset with configurable number of timesteps.
    
    Args:
        data_path: Path to the .mat test data file
        ntest: Number of test samples
        k: Number of neighbors for knn graph
        dataset_name: Name identifier for the dataset
        T: Number of output timesteps (default: 150)
        T_in: Number of input timesteps (default: 10)
        normalized: Whether to normalize data
        dist_weighted_laplacian: Whether to use distance-weighted Laplacian
    """

    def __init__(self, data_path, ntest, k, dataset_name, 
                 T=150, T_in=10, normalized=False, dist_weighted_laplacian=False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntest = ntest
        self.N_samples = ntest
        self.k = k
        self.T = T
        self.T_in = T_in
        
        # Grid parameters
        r = 1
        h = int(((65 - 1)/r) + 1)
        s = h
        S = 65
        step = 1

        # Load data
        reader = MatReader(data_path)
        x_data = reader.read_field('sol').permute(3, 0, 1, 2)  # [samples, S, S, time]
        
        print(f"Loaded data shape: {x_data.shape}")
        
        # Check available timesteps in the data
        total_timesteps = x_data.shape[-1] - 1  # Exclude initial condition
        if T > total_timesteps:
            print(f"Warning: Requested T={T} but data only has {total_timesteps} timesteps. Using T={total_timesteps}")
            self.T = total_timesteps
            T = total_timesteps
        
        # Only test samples
        self.test_a = x_data[:ntest, :, :, 0].unsqueeze(-1).repeat(1, 1, 1, T_in)
        self.test_u = x_data[:ntest, :, :, 1:T+1]

        self.coeffs = self.test_a.view(ntest, s, s, T_in)
        self.u = self.test_u.view(ntest, s, s, T)
        self.u_normalized = self.u

        # Setup data directory
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_test_normalized_{self.normalized}_k_{self.k}_T_{T}_N_{self.ntest}_dist_laplace'
        else:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_test_normalized_{self.normalized}_k_{self.k}_T_{T}_N_{self.ntest}'
        
        self.path_to_data = f'../../../../processed_data/'
        print(f"Processed data dir: {os.path.abspath(self.path_to_data)}")
        os.makedirs(self.path_to_data, exist_ok=True)
         
        # Create graph structure if not exists
        if not os.path.exists(self.data_dir):
            pos_ = self.get_grid(self.coeffs.shape, device='cuda')[0].flatten(0, 1)
            edge_index = knn_graph(pos_, k=self.k, loop=False)            
            self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
            self.dist = (pos_[self.edge_index[0]] - pos_[self.edge_index[1]]).norm(dim=-1)
            edge_weight = 1.0 / (self.dist + 1e-6)
            threshold = 5000

            # Clip outliers in edge weights
            edge_weight_clipped = edge_weight.clip(min=None, max=threshold)

            # Normalize the clipped edge weights
            min_weight = edge_weight_clipped.min()
            max_weight = edge_weight_clipped.max()
            self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
            
            t1 = time.time()
            self.lips_embed = lifshitz_embedding(self.edge_index, self.dist, 16)
            print(f"lips_embedding.shape: {self.lips_embed.shape}")
            t2 = time.time()
            print(f"Time taken for lipschitz embedding: {t2-t1}")
            
            pos_ = pos_.cpu()
            dm = plot_graph(pos_, edge_index, 0)

            self.N = pos_.shape[0]
            if self.dist_weighted_laplacian:
                self.lambdas, self.U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, self.dist, self.N)
            else:
                self.lambdas, self.U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)
           
        # Setup x, y, pos
        if self.normalized:
            self.x = self.coeffs_normalized.flatten(1, 2).unsqueeze(-1)
            self.y = self.u_normalized
            self.pos = self.get_grid(self.coeffs.shape, self.x.device).flatten(1, 2)[0]
            self.N = self.pos.shape[1]
            self.sx, self.sy = self.coeffs.shape[1], self.coeffs.shape[2]
        else:
            self.x = self.coeffs.flatten(1, 2).unsqueeze(-1)
            self.y = self.u
            self.pos = self.get_grid(self.coeffs.shape, self.x.device).flatten(1, 2)[0]
            self.N = self.pos.shape[0]
            self.sx, self.sy = self.coeffs.shape[1], self.coeffs.shape[2]

        # Update data directory path for loading
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_test_normalized_{self.normalized}_k_{self.k}_T_{T}_N_{self.ntest}_dist_laplace'
        else:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_test_normalized_{self.normalized}_k_{self.k}_T_{T}_N_{self.ntest}'
        
        self.make_and_save_data()

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)
    
    def make_and_save_data(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir, exist_ok=True)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
            print("Data files already exist. Skipping data generation.")
            return
        
        # Build data list in memory without saving to disk
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
        
        # Try to save, but if it fails, just keep in memory
        try:
            data_path = os.path.join(self.data_dir, f"data.pt")
            torch.save(data_list, data_path)
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
        except Exception as e:
            print(f"Warning: Could not save processed data to disk: {e}")
            print("Using in-memory data instead.")
            self.processed_data = data_list
    
    def process_and_save_graph_fno(self, index):
        data_dict = {
            'x': self.x[index],
            'y': self.y[index],
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index': self.edge_index,
            'edge_weight': self.edge_weight,
            'edge_dist': self.dist,
            'lifshitz_embedding': self.lips_embed,
            'pos': self.pos
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]
    
    def __len__(self):
        return self.N_samples


if __name__ == '__main__':
    # Test the dataset
    data_path = '../../../../raw_data/PI-WNO/Allen_Cahn/test_data/Allen_Cahn_test_T=3_N=150_Dt=0.0200_eps=0.01_S=100.mat'
    ntest = 100
    k = 18
    dataset_name = 'AllenCahn_curriculum'
    T = 150
    T_in = 10
    
    dataset = AllenCahnTestDataset(data_path, ntest, k, dataset_name, 
                                   T=T, T_in=T_in, normalized=False)
    print(f"Dataset length: {len(dataset)}")
    print(f"Sample data shapes:")
    sample = dataset[0]
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
