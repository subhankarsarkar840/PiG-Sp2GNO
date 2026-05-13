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

class Dataset(torch.utils.data.Dataset):

    def __init__(self,data_path, ntrain, ntest, k, dataset_name, normalized =False, dist_weighted_laplacian = False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest

        self.N_samples = ntrain + ntest

        self.k = k
        reader = scipy.io.loadmat(data_path)

        x = torch.tensor(reader['x1d'],dtype = torch.float)                                   # 200 points between -1 and 1 [256x1]
        y = torch.tensor(reader['y1d'],dtype = torch.float)                                   # 200 time points between 0 and 1 [100x1] 
        usol = torch.tensor(reader['sol'],dtype = torch.float) 

        x_train1 = torch.tensor(reader['mat_sd'],dtype = torch.float) 
        y_train1 = usol
        
        x_train = x_train1[:ntrain,:,:]
        y_train = y_train1[:ntrain,:,:]

        x_test = x_train1[ntrain:ntrain+ntest,:,:]
        y_test = y_train1[ntrain:ntrain+ntest,:,:] 


        # normalize train and test data
        a_normalizer = GaussianNormalizer(x_train)
        train_a_normalized = a_normalizer.encode(x_train)
        test_a_normalized = a_normalizer.encode(x_test)
        self.x_normalizer = a_normalizer


        u_normalizer = GaussianNormalizer(y_train)
        # train_u_normalized = u_normalizer.encode(y_train)
        # test_u_normalized = u_normalizer.encode(y_train)
        self.y_normalizer = u_normalizer


        self.coeffs_normalized = torch.cat([train_a_normalized.view(-1,65,65), test_a_normalized.view(-1,65,65)], dim=0)
        self.coeffs = torch.cat([x_train.view(-1,65,65), x_test.view(-1,65,65)], dim=0)


        # self.u_normalized = torch.cat([train_u_normalized.view(-1,65,65), test_u_normalized.view(-1,65,65)], dim=0)
        self.u = torch.cat([y_train.view(-1,65,65), y_test.view(-1,65,65)], dim=0)

        self.u_normalized = self.u

        self.path_to_data =  os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../processed_data/'))
        self.data_dir = os.path.join(self.path_to_data, f'processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}')
        if self.dist_weighted_laplacian:
             self.data_dir += '_dist_laplace'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  

        os.makedirs(self.path_to_data, exist_ok=True)
         
        
        if not os.path.exists(self.data_dir):
            pos_ = self.get_grid(self.coeffs.shape, device= 'cuda')[0].flatten(0,1)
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
            dm = plot_graph(pos_, edge_index, 0)

            self.N = pos_.shape[0]
            if self.dist_weighted_laplacian:
                self.lambdas, self.U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, self.dist, self.N)
            else:
                self.lambdas, self.U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)

        N = 65*65
        n = 1000
        par_indices = torch.linspace(0, N - 1, n).long()
        self.par_indices = par_indices
        flag = torch.zeros(N, 1, dtype=torch.int)
        flag[par_indices] = 1
        self.par_flags = flag

        # Mark sampled indices as 1

        
        if self.normalized:
            self.x = self.coeffs_normalized.flatten(1,2).unsqueeze(-1)
            self.y = self.u_normalized
            self.pos = self.get_grid(self.coeffs.shape, self.x.device).flatten(1,2)
            self.f_bc = torch.cat([self.x[:,par_indices,:], self.pos[:,par_indices, :]], dim=-1)    

            self.N =self.pos.shape[1]
            self.sx, self.sy = self.coeffs.shape[1], self.coeffs.shape[2]
            
        elif not self.normalized:
            self.x = self.coeffs.flatten(1,2).unsqueeze(-1)
            self.y = self.u
            self.pos = self.get_grid(self.coeffs.shape, self.x.device).flatten(1,2)
            self.f_bc = torch.cat([self.x[:,par_indices,:], self.pos[:,par_indices, :]], dim=-1)   
            self.N =self.pos.shape[0]
            self.sx, self.sy = self.coeffs.shape[1], self.coeffs.shape[2]


        self.path_to_data =  os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../processed_data/'))
        self.data_dir = os.path.join(self.path_to_data, f'processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}')
        if self.dist_weighted_laplacian:
             self.data_dir += '_dist_laplace'
        
        self.make_and_save_data()  # Process and save the graph data
        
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
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"),map_location=torch.device('cpu'))
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
            data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"),map_location=torch.device('cpu'))
    
    def process_and_save_graph_fno(self, index):
    

        data_dict = {
            'x': self.x[index],
            'y': self.y[index],
            'coeffs': self.coeffs[index].flatten(0,1),
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index' : self.edge_index,
            'edge_weight' : self.edge_weight,
            'edge_dist'  : self.dist,
            'lifshitz_embedding': self.lips_embed,
            'f_bc': self.f_bc[index],
            'par_flags': self.par_flags,
            'pos': self.pos[index]
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]


    
    def __len__(self):
        return self.N_samples


