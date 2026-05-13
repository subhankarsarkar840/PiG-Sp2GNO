"""
Batched dataset for physics-informed Poisson's equation.
This dataset properly stacks tensors for batch processing with batch_size > 1.
"""

import os
import torch
import numpy as np
import scipy.io
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from torch.utils.data import Dataset
from utils.utilities import *
from utils.utilities3 import *
from utils.plotting import plot_graph
from utils.lipschitz import lifshitz_embedding


def collate_fn_batched(batch):
    """
    Custom collate function to stack tensors properly for batched processing.
    
    Args:
        batch: List of data dictionaries
        
    Returns:
        Dictionary with stacked tensors
    """
    keys = batch[0].keys()
    collated = {}
    
    for key in keys:
        items = [b[key] for b in batch]
        
        if key in ['x', 'y', 'pos', 'U']:
            # Stack along batch dimension
            collated[key] = torch.stack(items, dim=0)
        elif key in ['edge_index', 'edge_weight', 'edge_dist']:
            # Keep as list for now, will be handled in model
            collated[key] = torch.stack(items, dim=0)
        elif key in ['lambdas', 'lifshitz_embedding']:
            # These are shared across samples, just stack them
            collated[key] = torch.stack(items, dim=0)
        else:
            collated[key] = torch.stack(items, dim=0)
    
    return collated


class DatasetBatched(Dataset):
    """
    Batched dataset for physics-informed Poisson's equation.
    Returns data in format suitable for batched processing.
    """

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, normalized=False, dist_weighted_laplacian=False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        self.k = k
        
        reader = scipy.io.loadmat(data_path)

        x = torch.tensor(reader['x1d'], dtype=torch.float)
        y = torch.tensor(reader['y1d'], dtype=torch.float)
        usol = torch.tensor(reader['sol'], dtype=torch.float)
        x_train1 = torch.tensor(reader['mat_sd'], dtype=torch.float)
        y_train1 = usol
        
        x_train = x_train1[:ntrain, :, :]
        y_train = y_train1[:ntrain, :, :]
        x_test = x_train1[ntrain:ntrain+ntest, :, :]
        y_test = y_train1[ntrain:ntrain+ntest, :, :]

        # Normalize train and test data
        a_normalizer = GaussianNormalizer(x_train)
        train_a_normalized = a_normalizer.encode(x_train)
        test_a_normalized = a_normalizer.encode(x_test)
        self.x_normalizer = a_normalizer

        self.coeffs_normalized = torch.cat([train_a_normalized.view(-1, 65, 65), 
                                            test_a_normalized.view(-1, 65, 65)], dim=0)
        self.coeffs = torch.cat([x_train.view(-1, 65, 65), x_test.view(-1, 65, 65)], dim=0)
        self.u = torch.cat([y_train.view(-1, 65, 65), y_test.view(-1, 65, 65)], dim=0)
        self.u_normalized = self.u

        # Set up data directory
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_batched_normalized_{self.normalized}_k_{self.k}_dist_laplace'
        else:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_batched_normalized_{self.normalized}_k_{self.k}'
        
        self.path_to_data = f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))
        os.makedirs(self.path_to_data, exist_ok=True)

        # Process graph if needed
        if not os.path.exists(self.data_dir):
            pos_ = self.get_grid(self.coeffs.shape, device='cuda')[0].flatten(0, 1)
            edge_index = knn_graph(pos_, k=self.k, loop=False)
            self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
            self.dist = (pos_[self.edge_index[0]] - pos_[self.edge_index[1]]).norm(dim=-1)
            edge_weight = 1.0 / (self.dist + 1e-6)
            threshold = 5000

            edge_weight_clipped = edge_weight.clip(min=None, max=threshold)
            min_weight = edge_weight_clipped.min()
            max_weight = edge_weight_clipped.max()
            self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
            
            t1 = time.time()
            self.lips_embed = lifshitz_embedding(self.edge_index, self.dist, 16)
            print("lips_embedding.shape", self.lips_embed.shape)
            t2 = time.time()
            print(f"Time taken for lipschitz embedding: {t2-t1}")
            
            pos_ = pos_.cpu()
            dm = plot_graph(pos_, edge_index, 0)

            self.N = pos_.shape[0]
            if self.dist_weighted_laplacian:
                self.lambdas, self.U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, self.dist, self.N)
            else:
                self.lambdas, self.U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)

        # Set up data
        if self.normalized:
            self.x = self.coeffs_normalized.flatten(1, 2).unsqueeze(-1)
            self.y = self.u_normalized
        else:
            self.x = self.coeffs.flatten(1, 2).unsqueeze(-1)
            self.y = self.u

        self.pos = self.get_grid(self.coeffs.shape, self.x.device)[0].flatten(0, 1)
        self.N = self.pos.shape[0]
        self.sx, self.sy = self.coeffs.shape[1], self.coeffs.shape[2]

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
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"))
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
        # Ensure all items are tensors
        x = self.x[index] if isinstance(self.x[index], torch.Tensor) else torch.tensor(self.x[index])
        y = self.y[index] if isinstance(self.y[index], torch.Tensor) else torch.tensor(self.y[index])
        lambdas = self.lambdas if isinstance(self.lambdas, torch.Tensor) else torch.tensor(self.lambdas)
        U = self.U if isinstance(self.U, torch.Tensor) else torch.tensor(self.U)
        edge_index = self.edge_index if isinstance(self.edge_index, torch.Tensor) else torch.tensor(self.edge_index)
        edge_weight = self.edge_weight if isinstance(self.edge_weight, torch.Tensor) else torch.tensor(self.edge_weight)
        dist = self.dist if isinstance(self.dist, torch.Tensor) else torch.tensor(self.dist)
        lips_embed = self.lips_embed if isinstance(self.lips_embed, torch.Tensor) else torch.tensor(self.lips_embed)
        pos = self.pos if isinstance(self.pos, torch.Tensor) else torch.tensor(self.pos)
        
        data_dict = {
            'x': x,               # (N, 1)
            'y': y,               # (sx, sy)
            'lambdas': lambdas,   # (K,)
            'U': U,               # (N, K)
            'edge_index': edge_index,  # (2, E)
            'edge_weight': edge_weight,  # (E,)
            'edge_dist': dist,        # (E,)
            'lifshitz_embedding': lips_embed,  # (N, d)
            'pos': pos               # (N, 2)
        }
        return data_dict

    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples
