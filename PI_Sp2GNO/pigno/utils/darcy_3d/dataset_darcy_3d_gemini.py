import os
import torch
import numpy as np
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from utils.utilities3 import *
from utils.lipschitz import lifshitz_embedding
import time

class Dataset(torch.utils.data.Dataset):

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, normalized=False, dist_weighted_laplacian=False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest

        self.N_samples = ntrain + ntest
        self.k = k
        
        # Load 3D data
        if os.path.isfile(data_path):
            data_dir = os.path.dirname(data_path)
        else:
            data_dir = data_path
            
        perm_path = os.path.join(data_dir, 'permeability.npy')
        press_path = os.path.join(data_dir, 'pressure.npy')
        
        if not os.path.exists(perm_path):
             print(f"Warning: 3D Darcy files not found at {data_dir}. Expecting permeability.npy and pressure.npy")

        x_train_full = torch.tensor(np.load(perm_path), dtype=torch.float)
        y_train_full = torch.tensor(np.load(press_path), dtype=torch.float)
        
        # Determine grid dimensions
        total_points = x_train_full.shape[1]
        if total_points == 12500:
            self.sx, self.sy, self.sz = 50, 50, 5
        else:
            side = int(round(total_points**(1/3)))
            if side**3 == total_points:
                 self.sx, self.sy, self.sz = side, side, side
            else:
                 self.sx, self.sy, self.sz = total_points, 1, 1
                 print(f"Warning: Could not determine 3D grid dimensions for {total_points} points. Using 1D.")

        self.train_res = self.sx 

        x_train = x_train_full[:ntrain, :]
        y_train = y_train_full[:ntrain, :]
        x_test = x_train_full[ntrain:ntrain+ntest, :]
        y_test = y_train_full[ntrain:ntrain+ntest, :]

        # Reshape to (batch, sx, sy, sz, 1)
        x_train_reshaped = x_train.view(-1, self.sx, self.sy, self.sz, 1)
        x_test_reshaped = x_test.view(-1, self.sx, self.sy, self.sz, 1)

        # normalize train and test data
        # Note: For physics informed loss, we often prefer raw permeability values 
        # or manually scaled ones [0,1] rather than Gaussian normalized (which can be negative).
        # However, for the network input, Gaussian is fine.
        a_normalizer = GaussianNormalizer(x_train_reshaped)
        train_a_normalized = a_normalizer.encode(x_train_reshaped)
        test_a_normalized = a_normalizer.encode(x_test_reshaped)
        self.x_normalizer = a_normalizer
        self.y_normalizer = None # Placeholder if needed later

        self.coeffs_normalized = [train_a_normalized[i].view(-1, 1) for i in range(ntrain)] + \
                                 [test_a_normalized[i].view(-1, 1) for i in range(ntest)]

        self.coeffs = [x_train[i].view(-1, 1) for i in range(ntrain)] + \
                      [x_test[i].view(-1, 1) for i in range(ntest)]

        self.u = [y_train[i].view(-1, 1) for i in range(ntrain)] + \
                 [y_test[i].view(-1, 1) for i in range(ntest)]

        self.u_normalized = self.u 

        # CHANGED: Added _norm_v2 to path to force regeneration with new get_grid coordinates
        suffix = f"normalized_{self.normalized}_k_{self.k}_norm_v2"
        
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_{suffix}_dist_laplace_3d'
        else:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_{suffix}_3d'
        
        self.path_to_data =  f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if not os.path.exists(self.data_dir):
            # Generate grid with Normalized Coordinates [0, 1]
            pos_ = self.get_grid([1, self.sx, self.sy, self.sz], device= 'cuda')[0].flatten(0,2)
            
            # Build graph
            # Using knn_graph on 3D positions
            edge_index = knn_graph(pos_,  k = self.k , loop=False)            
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
            print("lips_embedding.shape", self.lips_embed.shape)
            t2 = time.time()
            print(f"Time taken for lipschitz embedding: {t2-t1}")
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

        # Handle data selection
        if self.normalized:
            self.x = self.coeffs_normalized
            self.y = self.u_normalized
            self.pos = self.get_grid([1, self.sx, self.sy, self.sz], 'cpu').flatten(1,3)
            self.N = self.pos.shape[0]
            
        elif not self.normalized:
            self.x = self.coeffs
            self.y = self.u
            self.pos = self.get_grid([1, self.sx, self.sy, self.sz], 'cpu').flatten(1,3)
            self.N = self.pos.shape[0]
            
        self.make_and_save_data()
        
    def get_grid(self, shape, device):
        # CRITICAL FIX: Normalize coordinates to [0, 1] range regardless of physical size.
        # This prevents "Vanishing Gradients" in Physics Loss second derivatives.
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)
    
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
        self.processed_data = torch.load(data_path, map_location='cpu')
    
    def process_and_save_graph_fno(self, index):
    
        if index < self.ntrain:
            self.lambdas = self.lambdas_train
            self.U = self.U_train
            self.pos = self.get_grid([1,self.sx, self.sy, self.sz],'cpu').flatten(1,3)
            self.edge_index = self.edge_index_train
            self.lips_embed = self.lips_embed_train
            self.dist = self.dist_train
        else:
            self.lambdas = self.lambdas_test
            self.U = self.U_test
            self.pos = self.get_grid([1,self.sx, self.sy, self.sz], 'cpu').flatten(1,3)
            self.edge_index = self.edge_index_test
            self.lips_embed = self.lips_embed_test
            self.dist = self.dist_test
            
        data_dict = {
            'x': self.x[index]/80.0,
            'y': self.y[index],
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index' : self.edge_index,
            'edge_weight' : self.edge_weight,
            'edge_dist'  : self.dist,
            'lifshitz_embedding': self.lips_embed,
            'pos': self.pos/100.0
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples