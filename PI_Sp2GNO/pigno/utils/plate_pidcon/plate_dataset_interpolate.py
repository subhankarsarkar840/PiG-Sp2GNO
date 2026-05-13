import torch
from torch.utils.data import Dataset
import numpy as np
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(parent_dir)
from scipy.io import loadmat
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from utils.utilities import *
from utils.utilities3 import *
from utils.plotting import plot_graph
from utils.lipschitz import lifshitz_embedding
import matplotlib.pyplot as plt
from utils.plate_pidcon.interpolate import *

class PlateDataset(torch.utils.data.Dataset):

    def __init__(self,data_path, ntrain, ntest, k, dataset_name, normalized =False, dist_weighted_laplacian = False):
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        self.k = k
        
        #================directory to save processed data=============================
        # self.path_to_data =  f'../../../../processed_data/'
        self.path_to_data =  f'../../../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if self.dist_weighted_laplacian:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'

        elif self.dist_weighted_laplacian is False:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            
        #===================directory to save processed data=============================    
        mat_contents = loadmat(data_path)
        u = mat_contents['final_u'] # (B, M)
        v = mat_contents['final_v'] # (B, M)
        coor = mat_contents['coors'] # (M, 2)
        self.flag_BCxy = mat_contents['flag_BCxy']  # (M, 1)
        self.flag_BCy = mat_contents['flag_BCy']  # (M, 1)
        self.flag_load = mat_contents['flag_BC_load']  # (M, 1)

        # load the scalar factor
        scalar_factor = 1e-4
        self.youngs = mat_contents['young'][0][0] * scalar_factor
        self.nu = mat_contents['poisson'][0][0]

        # structure the parameter input
        id_param = np.where(self.flag_load==1)[0]
        datasize = u.shape[0]
        params = np.concatenate([np.repeat(np.expand_dims(coor[id_param,:],0),datasize,axis=0), np.expand_dims(u[:,id_param],-1), np.expand_dims(v[:,id_param],-1)], -1)    # (B, M', 3)
        # breakpoint()
        num_bc_nodes = params.shape[1]

        # define dataset as torch.tensor
        self.params = torch.tensor(params)    # (B, N, 3)
        self.u = torch.tensor(u)    # (B, M)
        self.v = torch.tensor(v)    # (B, N)
        self.y = torch.cat((self.u.unsqueeze(-1), self.v.unsqueeze(-1)), dim=-1)    # (B, M, 2)
        self.coors = torch.tensor(coor)    # (M,2)
        self.left_idx = np.where(self.coors[:,0]==-10.0)[0]
        self.right_idx = np.where(self.coors[:,0]==10.0)[0]

        if not os.path.exists(os.path.join(self.data_dir, 'data.pt')):
            pos_ = self.coors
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
                
        self.make_and_save_data()
    
    
    def make_and_save_data(self):
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"))
            self.N = self.processed_data[0]['pos'].shape[0]
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
            data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"))
        self.N = self.processed_data[0]['pos'].shape[0]


    
    
    def process_and_save_graph_fno(self, index):

        interpolated_tensor_u = interpolate_boundary_conditions(self.coors, self.left_idx, self.right_idx, self.u[index])
        interpolated_tensor_v = interpolate_boundary_conditions(self.coors, self.left_idx, self.right_idx, self.v[index])
        if index % 100==0:
            plot_interpolated(self.coors, interpolated_tensor_u, index)
        node_features = np.concatenate([interpolated_tensor_u, interpolated_tensor_v], axis=-1)
        data_dict = {
            # 'x': node_features,
            'x'  : interpolated_tensor_u,
            'f_BC' : self.params[index],
            'flag_BC_xy': self.flag_BCxy,
            'flag_BC_y': self.flag_BCy,
            'flag_load': self.flag_load,
            'y': self.y[index],
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index' : self.edge_index,
            'edge_weight' : self.edge_weight,
            'edge_dist'  : self.dist,
            'lifshitz_embedding': self.lips_embed,
            'pos': self.coors
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples




        
if __name__ == "__main__":
    
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-DCON/plate_dis_high/plane_dis_high.mat'
    ntrain = 800
    ntest = 200
    k = 20
    dataset_name = 'darcy_star'
    normalized = False
    dist_weighted_laplacian = False
    dataset = PlateDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    print('dataset[0]', dataset[0])
    print('dataset[0].x.shape', dataset[0]['x'].shape)
    print('dataset loaded')