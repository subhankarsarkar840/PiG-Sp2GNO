import os
import sys
import torch
import numpy as np
import scipy.io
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
from utils.plotting import plot_graph_1d
import h5py
from utils.lipschitz import lifshitz_embedding
import h5py

class Burgers1DDataset(torch.utils.data.Dataset):

    def __init__(self,data_path, ntrain, ntest, k, dataset_name, normalized =False, dist_weighted_laplacian = False):
        
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest

        self.N_samples = ntrain + ntest

        self.k = k
        self.L = 1.0
        start = 0

        T = 10
        end_time = 1000
        T_out =50
        T_in = 10

        dt = 0.001
        ut_all = self.read_data(data_path)
        print("ut_all.shape", ut_all.shape)



        usol = torch.tensor(ut_all[:, start:start+end_time+1:10, :]).permute(0,2,1)  # → (ncases, X, T_out)
        s = usol.shape[1]

        

        

        x_train = usol

        self.train_a = x_train[:ntrain,:,0].unsqueeze(-1).repeat(1,1,10)
        self.train_u = x_train[:ntrain,:,1:T_out+1]

        # self.test_a = x_train[ ntrain:ntest+ntrain,:,:,:T_in]
        self.test_a = x_train[ ntrain:ntest+ntrain,:,0].unsqueeze(-1).repeat(1,1,10)
        self.test_u = x_train[ ntrain:ntest+ntrain,:,1:T_out+1] 


        # normalize train and test data
        # a_normalizer = GaussianNormalizer(x_train)
        # train_a_normalized = a_normalizer.encode(x_train)
        # test_a_normalized = a_normalizer.encode(x_test)
        # self.x_normalizer = a_normalizer


        # u_normalizer = GaussianNormalizer(y_train)
        # train_u_normalized = u_normalizer.encode(y_train)
        # test_u_normalized = u_normalizer.encode(y_train)
        # self.y_normalizer = u_normalizer
        
        # self.coeffs_normalized = torch.cat([train_a_normalized.view(-1,65,65), test_a_normalized.view(-1,65,65)], dim=0)
        self.coeffs = torch.cat([self.train_a.view(ntrain,s,10), self.test_a.view(ntest,s,10)], dim=0)
        # self.u_normalized = torch.cat([train_u_normalized.view(-1,65,65), test_u_normalized.view(-1,65,65)], dim=0)
        self.u = torch.cat([self.train_u.view(ntrain,s,T_out), self.test_u.view(ntest,s,T_out)], dim=0)

        self.u_normalized = self.u

        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'

        elif self.dist_weighted_laplacian is False:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
        self.path_to_data =  f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  

        os.makedirs(self.path_to_data, exist_ok=True)
         

        if not os.path.exists(self.data_dir):
            n= s-1
            pos_ = self.L * torch.linspace(-n / 2, n / 2, n + 1) / n

            edge_index = knn_graph(pos_,  k = self.k , loop=False)            
            self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
            
            self.dist = torch.abs(pos_[self.edge_index[0]] - pos_[self.edge_index[1]])
            edge_weight = 1.0 / (self.dist + 1e-6)
            threshold = 5000

            # Clip outliers in edge weights
            edge_weight_clipped = edge_weight.clip(min=None, max=threshold)

            # Normalize the clipped edge weights
            min_weight = edge_weight_clipped.min()
            max_weight = edge_weight_clipped.max()
            self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
            t1 = time.time()
            edge_values = torch.ones(self.edge_index.shape[1], dtype=torch.float32)
            self.lips_embed = lifshitz_embedding(self.edge_index, edge_values, 16)
            print("lips_embedding.shape", self.lips_embed.shape)
            t2 = time.time()
            print(f"Time taken for lipschitz embedding: {t2-t1}")
            pos_ = pos_.cpu()
            dm = plot_graph_1d(pos_, edge_index, 0)

            self.N = pos_.shape[0]
            if self.dist_weighted_laplacian:
                self.lambdas, self.U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, self.dist, self.N)
            else:
                self.lambdas, self.U = calculate_lambdas_U_truncated_sparse_1d(edge_index, num_nodes=self.N)
           
        if self.normalized:
            n= s-1
            self.x = self.coeffs_normalized
            self.y = self.u_normalized
            self.pos = self.L * torch.linspace(-n / 2, n / 2, n + 1) / n
            self.s = self.coeffs.shape[1]
            self.N = self.coeffs.shape[1]
            
        elif not self.normalized:
            n= s-1
            self.x = self.coeffs
            self.y = self.u
            self.pos = self.L * torch.linspace(-n / 2, n / 2, n + 1) / n
            self.s = self.coeffs.shape[1]
            self.N = self.coeffs.shape[1]


        if self.dist_weighted_laplacian:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'

        elif self.dist_weighted_laplacian is False:
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
        
            
        self.make_and_save_data()  # Process and save the graph data
        
    def get_grid(self, shape, device):

        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)
    
    def read_data(self, data_path):


        data = []

        # Indexes of data time-steps to use as intial conditions
        dt = 0.001
        self.t_start = 0
        nidx = int(self.t_start/dt)
        cases = np.arange(0,self.ntrain + self.ntest, 1)  # Use all cases for training and testing
        for i, val in enumerate(cases):
            file_name = data_path+"/u{:d}.npy".format(val)
            # print("Reading file: {}".format(file_name))
            u = np.load(file_name)
            
            data.append(torch.tensor(u).unsqueeze(0))  # Exclude the last element due to periodic conditions between [0,1]

            # Convert to tensor and unsqueeze channel dim
            # uTensor = torch.Tensor(u[nidx, :-1]).unsqueeze(0).unsqueeze(1)
            # testing_data.append(uTensor.repeat(1,20,1))
            # # Remove last element due to periodic conditions between [0,1]
            # target_data.append(torch.Tensor(u[::int(self.dt/dt),:-1]))
 
        data = torch.cat(data, dim=0)  # Concatenate along the first dimension
        return np.array(data)
    
    def make_and_save_data(self):
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location = 'cpu')
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
            data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location = 'cpu')
    
    def process_and_save_graph_fno(self, index):
    

        data_dict = {
            'x': self.x[index],
            'y': self.y[index],
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index' : self.edge_index,
            'edge_weight' : self.edge_weight,
            'edge_dist'  : self.dist,
            'lifshitz_embedding': self.lips_embed,
            'pos': self.pos
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]


    
    def __len__(self):
        return self.N_samples


if __name__ == '__main__':
    pass

    # data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-WNO/Allen_Cahn/Allen_Cahn_pde_65_65_800.mat'
    # ntrain = 100
    # ntest = 10
    # k = 10
    # dataset_name = 'AllenCahn'
    # normalized = False
    # dist_weighted_laplacian = False
    # dataset = AllenCahnDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    # print("Dataset length", len(dataset))
    # print("Dataset[0]", dataset[0])
 