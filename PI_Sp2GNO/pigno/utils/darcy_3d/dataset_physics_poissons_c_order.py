import os
import torch
import numpy as np
import scipy.io
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader, Subset
from collections import OrderedDict
from utils.utilities import *
from utils.utilities3 import *
from utils.plotting import plot_graph
from utils.lipschitz import lifshitz_embedding
import time


class Dataset(torch.utils.data.Dataset):

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, normalized=False, dist_weighted_laplacian=False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.k = k
        self.N_samples = ntrain + ntest
        
        # --- 1. Load Data ---
        if os.path.isfile(data_path):
            data_dir = os.path.dirname(data_path)
        else:
            data_dir = data_path
            
        perm_path = os.path.join(data_dir, 'permeability.npy')
        press_path = os.path.join(data_dir, 'pressure.npy')
        
        # Load raw flat data (F-order in memory)
        x_train_full = torch.tensor(np.load(perm_path), dtype=torch.float)
        y_train_full = torch.tensor(np.load(press_path), dtype=torch.float)
        
        # Determine Grid
        total_points = x_train_full.shape[1]
        if total_points == 12500:
            self.sx, self.sy, self.sz = 50, 50, 5
        else:
            side = int(round(total_points**(1/3)))
            self.sx, self.sy, self.sz = side, side, side

        # --- 2. CRITICAL FIX: Re-order Data from F to C ---
        # We must reshape using order='F' to recover the 3D block, 
        # then flatten using default (C-order) to match PyTorch's grid generation.
        
        # Function to reorder a batch of flat F-order vectors to flat C-order vectors
        def reorder_f_to_c(data_tensor, sx, sy, sz):
            # 1. Reshape to 3D using F-order (corrects spatial structure)
            data_np = data_tensor.numpy()
            data_3d = data_np.reshape(-1, sx, sy, sz, 1, order='F')
            # 2. Flatten back to 1D using C-order (matches get_grid)
            data_flat_c = data_3d.reshape(-1, sx*sy*sz)
            return torch.tensor(data_flat_c, dtype=torch.float)

        print("Re-ordering data from Fortran-order to C-order...")
        x_train_full = reorder_f_to_c(x_train_full, self.sx, self.sy, self.sz)
        y_train_full = reorder_f_to_c(y_train_full, self.sx, self.sy, self.sz)

        # Split Train/Test
        x_train = x_train_full[:ntrain, :]
        y_train = y_train_full[:ntrain, :]
        x_test = x_train_full[ntrain:ntrain+ntest, :]
        y_test = y_train_full[ntrain:ntrain+ntest, :]

        # Prepare Reshaped versions for Normalizer (B, x, y, z, 1)
        x_train_reshaped = x_train.view(-1, self.sx, self.sy, self.sz, 1)
        x_test_reshaped = x_test.view(-1, self.sx, self.sy, self.sz, 1)

        # Normalize
        self.x_normalizer = GaussianNormalizer(x_train_reshaped)
        self.y_normalizer = GaussianNormalizer(y_train.view(-1, self.sx, self.sy, self.sz, 1))
        
        train_a_normalized = self.x_normalizer.encode(x_train_reshaped)
        test_a_normalized = self.x_normalizer.encode(x_test_reshaped)

        # --- 3. Store Data (Now safely C-order) ---
        
        # Normalized Data
        self.coeffs_normalized = [train_a_normalized[i].reshape(-1, 1) for i in range(ntrain)] + \
                                 [test_a_normalized[i].reshape(-1, 1) for i in range(ntest)]

        # Unnormalized Data (Fixed!)
        self.coeffs = [x_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                      [x_test[i].reshape(-1, 1) for i in range(ntest)]

        self.u = [y_train[i].reshape(-1, 1) for i in range(ntrain)] + \
                 [y_test[i].reshape(-1, 1) for i in range(ntest)]

        # Determine Data Directory name based on settings
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace_super_res_3d_FIXED'
        else:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_super_res_3d_FIXED'
        
        self.path_to_data = f'../../processed_data/'
        os.makedirs(self.path_to_data, exist_ok=True)
        
        # --- Graph Construction (Same as before) ---
        if not os.path.exists(self.data_dir):
            print("Generating new graph data...")
            # get_grid generates C-order coordinates: (0,0,0), (0,0,1), (0,0,2)...
            pos_ = self.get_grid([1, self.sx, self.sy, self.sz], device='cuda')[0].flatten(0, 2)
            
            edge_index = knn_graph(pos_, k=self.k, loop=False)            
            self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
            self.dist = (pos_[self.edge_index[0]] - pos_[self.edge_index[1]]).norm(dim=-1)
            
            # Edge weights
            edge_weight = 1.0 / (self.dist + 1e-6)
            edge_weight_clipped = edge_weight.clip(min=None, max=5000)
            self.edge_weight = (edge_weight_clipped - edge_weight_clipped.min()) / (edge_weight_clipped.max() - edge_weight_clipped.min())
            
            # Lipschitz
            t1 = time.time()
            self.lips_embed = lifshitz_embedding(self.edge_index, self.dist, 16)
            print(f"Lipschitz embedding generated in {time.time()-t1:.2f}s")
            
            pos_ = pos_.cpu()
            self.N = pos_.shape[0]

            if self.dist_weighted_laplacian:
                self.lambdas_train, self.U_train = calculate_lambdas_U_truncated_edgeweight_sparse(self.edge_index, self.dist, self.N)
            else:
                self.lambdas_train, self.U_train = calculate_lambdas_U_truncated_sparse(self.edge_index, num_nodes=self.N)
            
            self.edge_index_train = self.edge_index
            self.edge_index_test = self.edge_index
            self.lips_embed_train = self.lips_embed
            self.dist_train = self.dist
            self.lambdas_test = self.lambdas_train
            self.U_test = self.U_train
            self.lips_embed_test = self.lips_embed_train
            self.dist_test = self.dist_train

        # Select Data Source
        if self.normalized:
            self.x = self.coeffs_normalized
            self.y = self.u # Usually we don't normalize Y for physics loss unless inverse decoding is handled
        else:
            self.x = self.coeffs
            self.y = self.u
            
        self.pos = self.get_grid([1, self.sx, self.sy, self.sz], 'cpu').flatten(1, 3)
        self.make_and_save_data()

    def get_grid(self, shape, device):
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 100, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 100, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 20, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)
    
    def make_and_save_data(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        data_path = os.path.join(self.data_dir, f"data.pt")
        if os.path.exists(data_path):
            self.processed_data = torch.load(data_path, map_location='cpu')
            print("Data files already exist. Loaded.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data_list.append(self.process_and_save_graph_fno(index))
        
        torch.save(data_list, data_path)
        self.processed_data = data_list
    
    def process_and_save_graph_fno(self, index):
        if index < self.ntrain:
            lambdas = self.lambdas_train
            U = self.U_train
            edge_index = self.edge_index_train
            lips_embed = self.lips_embed_train
            dist = self.dist_train
        else:
            lambdas = self.lambdas_test
            U = self.U_test
            edge_index = self.edge_index_test
            lips_embed = self.lips_embed_test
            dist = self.dist_test
            
        data_dict = {
            'x': self.x[index],
            'y': self.y[index],
            'lambdas': lambdas,
            'U': U,
            'edge_index': edge_index,
            'edge_weight': self.edge_weight,
            'edge_dist': dist,
            'lifshitz_embedding': lips_embed,
            'pos': self.pos
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples