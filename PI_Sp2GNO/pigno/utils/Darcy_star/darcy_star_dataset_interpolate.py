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
from utils.Darcy_star.interpolate import *

class DarcyStarDataset(torch.utils.data.Dataset):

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
        self.path_to_data =  f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if self.dist_weighted_laplacian:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'

        elif self.dist_weighted_laplacian is False:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            
        #===================directory to save processed data=============================    
        mat_contents = loadmat(data_path)
        self.f_bc = torch.tensor( mat_contents['BC_input_var'],dtype=torch.float)  # (K, N, 3)
        self.u = torch.tensor(mat_contents['u_field'] ,dtype=torch.float)    # (K, M)
        self.coor = torch.tensor(mat_contents['coor'] ,dtype=torch.float) # (M, 2)
        self.BC_flags = mat_contents['IC_flag'].T  #(M, 1)
        self.num_bc_nodes = self.f_bc.shape[1]
        self.N = self.coor.shape[0]
            # print('raw data shape check:', f_bc.shape, u.shape, coor.shape, BC_flags.shape)
            # print('number of nodes on boundary:', num_bc_nodes)
        if not os.path.exists(os.path.join(self.data_dir, 'data.pt')):
            pos_ = self.coor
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

    def get_indices_within_radius_range(self, pos, e=0.01):
        # Compute the squared distance for each row
        squared_distances = pos[:, 0]**2 + pos[:, 1]**2
        
        # Apply the condition: 3-e <= x^2 + y^2 <= 3+e
        # condition = (squared_distances >= 1 - e) & (squared_distances <= 1 + e)
        # condition = (squared_distances < 1 - e) | (squared_distances > 1 + e)
        condition = (squared_distances > 1 + e)
        
        # Get the row indices where the condition is satisfied
        indices = torch.nonzero(condition, as_tuple=False).squeeze()
        
        return indices
    
    def process_and_save_graph_fno(self, index):
        
        
        
        # x = torch.zeros(self.N, 3)
        # x[:, :2]= self.coor
        # x[np.where(self.BC_flags==1)[0] ,2] = self.f_bc[index][:, 2]
        # breakpoint()

        BC_coors = self.f_bc[index][..., [0,1]]
        out_indices_f_bc = self.get_indices_within_radius_range( BC_coors)
        out_indices_pos = self.get_indices_within_radius_range(self.coor)

        x_interpolated = interpolate_to_interior(self.coor, self.BC_flags, out_indices_f_bc, out_indices_pos, self.f_bc[index][out_indices_f_bc])
        # x_interpolated[self.BC_flags.flatten()==1]= self.f_bc[index][...,-1].unsqueeze(-1)

        # breakpoint()

        data_dict = {
            'x': x_interpolated,
            'BC_flags': self.BC_flags,
            'f_bc': self.f_bc[index],
            'y': self.u[index],
            'lambdas': self.lambdas,
            'U': self.U,
            'edge_index' : self.edge_index,
            'edge_weight' : self.edge_weight,
            'edge_dist'  : self.dist,
            'lifshitz_embedding': self.lips_embed,
            'pos': self.coor
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples
















        
if __name__ == "__main__":
    
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-DCON/Darcy_star/Darcy_star.mat'
    ntrain = 800
    ntest = 200
    k = 20
    dataset_name = 'darcy_star'
    normalized = False
    dist_weighted_laplacian = False
    dataset = DarcyStarDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    print('dataset[0]', dataset[0])
    print('dataset[0].x.shape', dataset[0]['x'].shape)
    print('dataset loaded')