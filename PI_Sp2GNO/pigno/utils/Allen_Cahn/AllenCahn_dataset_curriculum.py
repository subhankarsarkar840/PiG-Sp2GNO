"""
Allen-Cahn Dataset with configurable number of timesteps
=========================================================
This dataset class supports loading Allen-Cahn data with a configurable
number of prediction timesteps (T) to support curriculum learning up to 50 steps.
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


class AllenCahnDatasetCurriculum(torch.utils.data.Dataset):
    """
    Allen-Cahn dataset with configurable number of timesteps for curriculum learning.
    
    Args:
        data_path: Path to the .mat data file
        ntrain: Number of training samples
        ntest: Number of test samples
        k: Number of neighbors for knn graph
        dataset_name: Name identifier for the dataset
        T: Number of output timesteps (default: 50 for full prediction)
        T_in: Number of input timesteps (default: 10)
        normalized: Whether to normalize data
        dist_weighted_laplacian: Whether to use distance-weighted Laplacian
    """

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, 
                 T=50, T_in=10, normalized=False, dist_weighted_laplacian=False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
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
        x_train = reader.read_field('sol').permute(3, 0, 1, 2)  # [samples, S, S, time]
        
        # Check available timesteps in the data
        total_timesteps = x_train.shape[-1] - 1  # Exclude initial condition
        if T > total_timesteps:
            print(f"Warning: Requested T={T} but data only has {total_timesteps} timesteps. Using T={total_timesteps}")
            self.T = total_timesteps
            T = total_timesteps
        
        # Initial condition repeated T_in times as input
        self.train_a = x_train[:ntrain, :, :, 0].unsqueeze(-1).repeat(1, 1, 1, T_in)
        self.train_u = x_train[:ntrain, :, :, 1:T+1]

        self.test_a = x_train[ntrain:ntest+ntrain, :, :, 0].unsqueeze(-1).repeat(1, 1, 1, T_in)
        self.test_u = x_train[ntrain:ntest+ntrain, :, :, 1:T+1]

        # Combine train and test for indexing
        self.coeffs = torch.cat([self.train_a.view(ntrain, s, s, T_in), 
                                 self.test_a.view(ntest, s, s, T_in)], dim=0)
        self.u = torch.cat([self.train_u.view(ntrain, s, s, T), 
                           self.test_u.view(ntest, s, s, T)], dim=0)
        self.u_normalized = self.u

        # Setup data directory
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_curriculum_normalized_{self.normalized}_k_{self.k}_T_{T}_dist_laplace'
        else:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_curriculum_normalized_{self.normalized}_k_{self.k}_T_{T}'
        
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
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_curriculum_normalized_{self.normalized}_k_{self.k}_T_{T}_dist_laplace'
        else:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_curriculum_normalized_{self.normalized}_k_{self.k}_T_{T}'
        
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
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
        
        data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"))
    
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
    data_path = '../../../../raw_data/PI-WNO/Allen_Cahn/data/Allen_Cahn_T=1_N=50_Dt=0.0200_eps=0.01_S=850.mat'
    ntrain = 100
    ntest = 10
    k = 18
    dataset_name = 'AllenCahn'
    T = 50  # Full 50 timesteps
    T_in = 10
    
    dataset = AllenCahnDatasetCurriculum(data_path, ntrain, ntest, k, dataset_name, 
                                         T=T, T_in=T_in, normalized=False)
    print(f"Dataset length: {len(dataset)}")
    print(f"Sample data shapes:")
    sample = dataset[0]
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
