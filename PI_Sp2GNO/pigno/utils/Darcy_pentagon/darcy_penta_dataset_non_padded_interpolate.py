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
import torch.nn.functional as F
from utils.Darcy_pentagon.interpolate import *
from utils.Darcy_pentagon.darcy_pentagon_edge_interpolation_final import *
# from utils.Darcy_pentagon.darcy_pentagon_data_interpolation import *
from utils.Darcy_pentagon.darcy_pentarpolation_perpendicular_improved import *

import matplotlib.pyplot as plt

class DarcyPentagonDataset(torch.utils.data.Dataset):

    def __init__(self,data_path, ntrain, ntest, k, dataset_name, normalized =False, dist_weighted_laplacian = False):
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        self.k = k
        current_dir = os.getcwd()
        print(current_dir)
        #================directory to save processed data=============================
        # self.path_to_data =  f'../../../../processed_data/'
        self.path_to_data =  f'../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))  
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if self.dist_weighted_laplacian:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_interpolate_normalized_{self.normalized}_k_{self.k}_dist_laplace'

        elif self.dist_weighted_laplacian is False:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_interpolate_normalized_{self.normalized}_k_{self.k}'
            
        #===================directory to save processed data=============================    
        # mat_contents = loadmat(data_path)
        # f_bc = torch.tensor( mat_contents['BC_input_var'][0],dtype=torch.float)  # list of M elements
        # u = torch.tensor(mat_contents['u_field'][0] ,dtype=torch.float)    # list of M elements
        # coor = torch.tensor(mat_contents['coors'][0] ,dtype=torch.float) # list of M elements
        # BC_flags = mat_contents['totoal_ic_flag'][0]  # list of M elements
        # num_bc_nodes = self.f_bc.shape[1]
        # N = self.coor.shape[0]
        
        self.read_raw_data(data_path)
        self.make_and_save_data()
        
        
            # print('raw data shape check:', f_bc.shape, u.shape, coor.shape, BC_flags.shape)
            # print('number of nodes on boundary:', num_bc_nodes)

    
    
    def make_and_save_data(self):
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
            self.N = self.processed_data[0]['pos'].shape[0]
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
            data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
        self.N = self.processed_data[0]['pos'].shape[0]
    
    
    def read_raw_data(self, data_path):
        
        mat_contents = loadmat(data_path)
        u = mat_contents['u_field'][0]    # list of M elements
        # print('u.shape', u.shape)
        coors = mat_contents['coors'][0]    # list of M elements
        par = mat_contents['BC_input_var'][0]    # list of M elements
        ic_flag = mat_contents['totoal_ic_flag'][0]   # list of M elements 

        '''
        prepare the data to support batchwise training
        '''
        # find the maximum number of nodes
        datasize = len(u)
        max_pde_nodes = 0
        max_par_nodes = 0
        max_bc_nodes = 0
        for i in range(datasize):
            num_pde = np.sum(1-ic_flag[i])
            if num_pde > max_pde_nodes:
                max_pde_nodes = num_pde
            num_par_ = par[i].shape[0]
            if num_par_ > max_par_nodes:
                max_par_nodes = num_par_
            num_bc = np.sum(ic_flag[i])
            if num_bc > max_bc_nodes:
                max_bc_nodes = num_bc
                
        max_pde_nodes = int(max_pde_nodes)
        max_bc_nodes = int(max_bc_nodes)
        max_par_nodes = int(max_par_nodes)
        
        self.max_pde_nodes = max_pde_nodes
        self.max_bc_nodes = max_bc_nodes
        self.max_par_nodes = max_par_nodes
        self.max_num_nodes = max_pde_nodes + max_bc_nodes

        # append zeros to the data 
        uT = []
        coorT = []
        parT = []
        par_flagT = []
        flagT = []
        pde_idx_orig_lst = []
        bc_idx_orig_lst = []
        
        for i in range(datasize):
            # extract the index of pde nodes and bc nodes
            pde_idx = np.where(ic_flag[i]==0)[1]
            bc_idx = np.where(ic_flag[i]==1)[1]

            pde_idx_orig_lst.append(pde_idx)
            bc_idx_orig_lst.append(bc_idx)

            num_pde = np.size(pde_idx)
            num_bc = np.size(bc_idx)
            # re-organize solution
            up = u[i]
            # up = np.concatenate((up[:,pde_idx], np.zeros((1,max_pde_nodes-num_pde)), up[:,bc_idx], np.zeros((1,max_bc_nodes-num_bc))), -1)    # (1, max_pde+max_bc)
            uT.append(torch.tensor(up).flatten())
            # re-organize coors
            coorp = coors[i]
            # coorp = np.concatenate((coorp[pde_idx,:], np.zeros((max_pde_nodes-num_pde,2)), coorp[bc_idx,:], np.zeros((max_bc_nodes-num_bc,2))), 0)    # (max_pde+max_bc,2)
            # coorp = np.expand_dims(coorp, 0)    # (1,max_pde+max_bc,2)
            coorT.append(torch.tensor(coorp)) 
            # re-organize parameters
            parpv = par[i]
            num_par = parpv.shape[0]
            parp = np.concatenate((parpv, np.zeros((max_par_nodes-num_par,3))), 0)    # (max_par,3)
            par_flag = np.concatenate((np.ones_like(parpv), np.zeros((max_par_nodes-num_par,3))), 0)    # (max_par,3)
            # parp = np.expand_dims(parp, 0)    # (1,max_par,3)
            # par_flag = np.expand_dims(par_flag, 0)    # (1,max_par,3)
            parT.append(torch.tensor(parp))
            par_flagT.append(torch.tensor(par_flag).squeeze(0))
            # re-organize ic flag
            flagp = ic_flag[i]
            # flagp = np.concatenate((flagp[:,pde_idx], -np.ones((1,max_pde_nodes-num_pde)), flagp[:,bc_idx], -np.ones((1,max_bc_nodes-num_bc))), -1)    # (1, max_pde+max_bc)
            flagT.append(torch.tensor(flagp).squeeze(0))
            
            
        # uT = np.concatenate(tuple(uT), 0)    # (M, max_node)
        # coorT = np.concatenate(tuple(coorT), 0)    # (M, max_node, 2)
        # parT = np.concatenate(tuple(parT), 0)    # (M, max_par_nodes,3)
        # flagT = np.concatenate(tuple(flagT), 0)    # (M, max_node)
        # par_flagT = np.concatenate(tuple(par_flagT), 0)[:,:,0]    # (M, max_par_nodes)
        
        # self.u = torch.from_numpy(uT).float()
        # self.coor = torch.from_numpy(coorT).float()
        # self.f_bc = torch.from_numpy(parT).float()
        # self.BC_flags = torch.from_numpy(flagT)
        # self.par_flags = torch.from_numpy(par_flagT)
        # self.bc_idx_orig = bc_idx_orig_lst
        # self.pde_idx_orig = pde_idx_orig_lst


        self.u = uT
        self.coor = coorT
        self.f_bc = parT
        self.BC_flags = flagT
        self.par_flags = par_flagT
        self.bc_idx_orig = bc_idx_orig_lst
        self.pde_idx_orig = pde_idx_orig_lst
        # breakpoint()
        
    def process_and_save_graph_fno(self, index):

        
                
        # pos_ = self.coor[index]
        BC_flags = self.BC_flags[index]
        # breakpoint()
        # pos_ = self.coor[index][np.where((BC_flags==0)|(BC_flags==1))[0],:]
        # pos_ = torch.cat([self.coor[index][np.where(BC_flags==0)[0],:] , self.coor[index][np.where(BC_flags==1)[0],:]], dim = 0)
        pos_ = self.coor[index]        
        num_nodes = pos_.shape[0]
        # pos_ = self.coor[index] #[np.where(BC_flags==0)[0],:]
        edge_index = knn_graph(pos_,  k = self.k , loop=False)            
        edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
        dist = (pos_[edge_index[0]] - pos_[edge_index[1]]).norm(dim=-1)


        # Interpolate boundary edges and get results
        interpolated_values_perpendicular, edge_labels = interpolate_boundary_edges(pos_, BC_flags, self.u[index])
        interpolated_values_non_perpendicular, edge_labels = interpolate_boundary_edges_non_perpendicular(pos_, BC_flags, self.u[index])

        interpolated_values = np.concatenate([interpolated_values_non_perpendicular, interpolated_values_perpendicular], axis=-1)

        # Plot the results
        if index %100 == 0:
            boundary_indices = np.where(BC_flags.squeeze() == 1)[0]
            boundary_positions = pos_[boundary_indices]
            boundary_values = self.u[index][boundary_indices].squeeze()
            all_positions = pos_
            plot_interpolated_edges(interpolated_values_perpendicular, all_positions, BC_flags, self.u[index])
            plot_interpolated_edges_non_perpendicular(interpolated_values, all_positions, BC_flags, self.u[index])
            # plot_interpolated_edges(interpolated_values, boundary_positions, boundary_values, all_positions, edge_labels)

        
        
        # edge_weight = 1.0 / (self.dist + 1e-6)
        # threshold = 5000

        # # Clip outliers in edge weights
        # edge_weight_clipped = edge_weight.clip(min=None, max=threshold)

        # # Normalize the clipped edge weights
        # min_weight = edge_weight_clipped.min()
        # max_weight = edge_weight_clipped.max()
        # self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
        
        
        t1 = time.time()
        lips_embed = lifshitz_embedding(edge_index, dist, 16)
        print("lips_embedding.shape", lips_embed.shape)
        t2 = time.time()
        print(f"Time taken for lipschitz embedding: {t2-t1}")
        pos_ = pos_.cpu()
        # dm = plot_graph(pos_, edge_index, 0)

        self.N = pos_.shape[0]
        if self.dist_weighted_laplacian:
            lambdas, U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, dist, self.N)
        else:
            lambdas, U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)
                
        
        # U_padded = F.pad(U, (0, 0, 0, self.max_num_nodes - U.shape[0]))
        # lips_embed_padded = F.pad(torch.tensor(lips_embed), (0, 0, 0, self.max_num_nodes - lips_embed.shape[0]))
        # breakpoint()
        # x_interpolated = interpolate_to_interior(pos_, BC_flags, self.f_bc[index])
        data_dict = {
            'x': interpolated_values,
            'pde_idx_orig': self.pde_idx_orig[index],
            'bc_idx_orig': self.bc_idx_orig[index],
            'BC_flags': self.BC_flags[index],
            'par_flags': self.par_flags[index],
            'f_bc': self.f_bc[index],
            'y': self.u[index],
            'lambdas': lambdas,
            'U': U,
            'edge_index' : edge_index,
            'edge_weight' : dist,
            'edge_dist'  : dist,
            'lifshitz_embedding': lips_embed,
            'pos': pos_
        }
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples
















        
if __name__ == "__main__":
    
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-GANO/Darcy/Darcy_DG.mat'
    ntrain = 10
    ntest = 2
    k = 20
    dataset_name = 'darcy_pentagon'
    normalized = False
    dist_weighted_laplacian = False
    dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    print('dataset[0]', dataset[0])
    print('dataset[0].x.shape', dataset[0]['x'].shape)
    print('dataset loaded')
























# import torch
# from torch.utils.data import Dataset
# import numpy as np
# import os
# import sys
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.abspath(os.path.join(current_dir, "../../"))
# sys.path.append(parent_dir)
# from scipy.io import loadmat
# from torch_geometric.nn import radius_graph
# from torch_geometric.nn import knn_graph
# from torch_geometric.utils import to_undirected
# from torch_geometric.data import Data
# from utils.utilities import *
# from utils.utilities3 import *
# from utils.plotting import plot_graph
# from utils.lipschitz import lifshitz_embedding
# import torch.nn.functional as F
# from utils.Darcy_pentagon.interpolate import *
# from utils.Darcy_pentagon.darcy_pentagon_edge_interpolation_final import *
# import matplotlib.pyplot as plt

# class DarcyPentagonDataset(torch.utils.data.Dataset):

#     def __init__(self,data_path, ntrain, ntest, k, dataset_name, normalized =False, dist_weighted_laplacian = False):
#         self.dist_weighted_laplacian = dist_weighted_laplacian
#         self.normalized = normalized
#         self.dataset_name = dataset_name
#         self.ntrain = ntrain
#         self.ntest = ntest
#         self.N_samples = ntrain + ntest
#         self.k = k
#         current_dir = os.getcwd()
#         print(current_dir)
#         #================directory to save processed data=============================
#         # self.path_to_data =  f'../../../../processed_data/'
#         self.path_to_data =  f'../../processed_data/'
#         print("processed_data_dir", os.path.abspath(self.path_to_data))  
#         os.makedirs(self.path_to_data, exist_ok=True)
        
#         if self.dist_weighted_laplacian:
#             # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'
#             self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace'

#         elif self.dist_weighted_laplacian is False:
#             # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
#             self.data_dir = f'../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            
#         #===================directory to save processed data=============================    
#         # mat_contents = loadmat(data_path)
#         # f_bc = torch.tensor( mat_contents['BC_input_var'][0],dtype=torch.float)  # list of M elements
#         # u = torch.tensor(mat_contents['u_field'][0] ,dtype=torch.float)    # list of M elements
#         # coor = torch.tensor(mat_contents['coors'][0] ,dtype=torch.float) # list of M elements
#         # BC_flags = mat_contents['totoal_ic_flag'][0]  # list of M elements
#         # num_bc_nodes = self.f_bc.shape[1]
#         # N = self.coor.shape[0]
        
#         self.read_raw_data(data_path)
#         self.make_and_save_data()
        
        
#             # print('raw data shape check:', f_bc.shape, u.shape, coor.shape, BC_flags.shape)
#             # print('number of nodes on boundary:', num_bc_nodes)

    
    
#     def make_and_save_data(self):
        
#         if not os.path.exists(self.data_dir):
#             os.makedirs(self.data_dir)

#         all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
#         if all_files_exist:
#             self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
#             self.N = self.processed_data[0]['pos'].shape[0]
#             print("Data files already exist. Skipping data generation.")
#             return
        
#         data_list = []
#         for index in range(self.N_samples):
#             data = self.process_and_save_graph_fno(index)
#             data_list.append(data)
#             data_path = os.path.join(self.data_dir, f"data.pt")
#         torch.save(data_list, data_path)
#         self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
#         self.N = self.processed_data[0]['pos'].shape[0]
    
    
#     def read_raw_data(self, data_path):
        
#         mat_contents = loadmat(data_path)
#         u = mat_contents['u_field'][0]    # list of M elements
#         # print('u.shape', u.shape)
#         coors = mat_contents['coors'][0]    # list of M elements
#         par = mat_contents['BC_input_var'][0]    # list of M elements
#         ic_flag = mat_contents['totoal_ic_flag'][0]   # list of M elements 

#         '''
#         prepare the data to support batchwise training
#         '''
#         # find the maximum number of nodes
#         datasize = len(u)
#         max_pde_nodes = 0
#         max_par_nodes = 0
#         max_bc_nodes = 0
#         for i in range(datasize):
#             num_pde = np.sum(1-ic_flag[i])
#             if num_pde > max_pde_nodes:
#                 max_pde_nodes = num_pde
#             num_par_ = par[i].shape[0]
#             if num_par_ > max_par_nodes:
#                 max_par_nodes = num_par_
#             num_bc = np.sum(ic_flag[i])
#             if num_bc > max_bc_nodes:
#                 max_bc_nodes = num_bc
                
#         max_pde_nodes = int(max_pde_nodes)
#         max_bc_nodes = int(max_bc_nodes)
#         max_par_nodes = int(max_par_nodes)
        
#         self.max_pde_nodes = max_pde_nodes
#         self.max_bc_nodes = max_bc_nodes
#         self.max_par_nodes = max_par_nodes
#         self.max_num_nodes = max_pde_nodes + max_bc_nodes

#         # append zeros to the data 
#         uT = []
#         coorT = []
#         parT = []
#         par_flagT = []
#         flagT = []
#         pde_idx_orig_lst = []
#         bc_idx_orig_lst = []
        
#         for i in range(datasize):
#             # extract the index of pde nodes and bc nodes
#             pde_idx = np.where(ic_flag[i]==0)[1]
#             bc_idx = np.where(ic_flag[i]==1)[1]

#             pde_idx_orig_lst.append(pde_idx)
#             bc_idx_orig_lst.append(bc_idx)

#             num_pde = np.size(pde_idx)
#             num_bc = np.size(bc_idx)
#             # re-organize solution
#             up = u[i]
#             # up = np.concatenate((up[:,pde_idx], np.zeros((1,max_pde_nodes-num_pde)), up[:,bc_idx], np.zeros((1,max_bc_nodes-num_bc))), -1)    # (1, max_pde+max_bc)
#             uT.append(torch.tensor(up).flatten())
#             # re-organize coors
#             coorp = coors[i]
#             # coorp = np.concatenate((coorp[pde_idx,:], np.zeros((max_pde_nodes-num_pde,2)), coorp[bc_idx,:], np.zeros((max_bc_nodes-num_bc,2))), 0)    # (max_pde+max_bc,2)
#             # coorp = np.expand_dims(coorp, 0)    # (1,max_pde+max_bc,2)
#             coorT.append(torch.tensor(coorp)) 
#             # re-organize parameters
#             parpv = par[i]
#             num_par = parpv.shape[0]
#             parp = np.concatenate((parpv, np.zeros((max_par_nodes-num_par,3))), 0)    # (max_par,3)
#             par_flag = np.concatenate((np.ones_like(parpv), np.zeros((max_par_nodes-num_par,3))), 0)    # (max_par,3)
#             # parp = np.expand_dims(parp, 0)    # (1,max_par,3)
#             # par_flag = np.expand_dims(par_flag, 0)    # (1,max_par,3)
#             parT.append(torch.tensor(parp))
#             par_flagT.append(torch.tensor(par_flag).squeeze(0))
#             # re-organize ic flag
#             flagp = ic_flag[i]
#             # flagp = np.concatenate((flagp[:,pde_idx], -np.ones((1,max_pde_nodes-num_pde)), flagp[:,bc_idx], -np.ones((1,max_bc_nodes-num_bc))), -1)    # (1, max_pde+max_bc)
#             flagT.append(torch.tensor(flagp).squeeze(0))
            
            
#         # uT = np.concatenate(tuple(uT), 0)    # (M, max_node)
#         # coorT = np.concatenate(tuple(coorT), 0)    # (M, max_node, 2)
#         # parT = np.concatenate(tuple(parT), 0)    # (M, max_par_nodes,3)
#         # flagT = np.concatenate(tuple(flagT), 0)    # (M, max_node)
#         # par_flagT = np.concatenate(tuple(par_flagT), 0)[:,:,0]    # (M, max_par_nodes)
        
#         # self.u = torch.from_numpy(uT).float()
#         # self.coor = torch.from_numpy(coorT).float()
#         # self.f_bc = torch.from_numpy(parT).float()
#         # self.BC_flags = torch.from_numpy(flagT)
#         # self.par_flags = torch.from_numpy(par_flagT)
#         # self.bc_idx_orig = bc_idx_orig_lst
#         # self.pde_idx_orig = pde_idx_orig_lst


#         self.u = uT
#         self.coor = coorT
#         self.f_bc = parT
#         self.BC_flags = flagT
#         self.par_flags = par_flagT
#         self.bc_idx_orig = bc_idx_orig_lst
#         self.pde_idx_orig = pde_idx_orig_lst
#         # breakpoint()
        
#     def process_and_save_graph_fno(self, index):

        
                
#         # pos_ = self.coor[index]
#         BC_flags = self.BC_flags[index]
#         # breakpoint()
#         # pos_ = self.coor[index][np.where((BC_flags==0)|(BC_flags==1))[0],:]
#         # pos_ = torch.cat([self.coor[index][np.where(BC_flags==0)[0],:] , self.coor[index][np.where(BC_flags==1)[0],:]], dim = 0)
#         pos_ = self.coor[index]        
#         num_nodes = pos_.shape[0]
#         # pos_ = self.coor[index] #[np.where(BC_flags==0)[0],:]
#         edge_index = knn_graph(pos_,  k = self.k , loop=False)            
#         edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
#         dist = (pos_[edge_index[0]] - pos_[edge_index[1]]).norm(dim=-1)


#         # Interpolate boundary edges and get results
#         interpolated_values, edge_labels = interpolate_boundary_edges(pos_, BC_flags, self.u[index])

#         # Plot the results
#         if index %100 == 0:
#             boundary_indices = np.where(BC_flags.squeeze() == 1)[0]
#             boundary_positions = pos_[boundary_indices]
#             boundary_values = self.u[index][boundary_indices].squeeze()
#             all_positions = pos_
#             plot_interpolated_edges(interpolated_values, all_positions, BC_flags, self.u[index])

        
        
#         # edge_weight = 1.0 / (self.dist + 1e-6)
#         # threshold = 5000

#         # # Clip outliers in edge weights
#         # edge_weight_clipped = edge_weight.clip(min=None, max=threshold)

#         # # Normalize the clipped edge weights
#         # min_weight = edge_weight_clipped.min()
#         # max_weight = edge_weight_clipped.max()
#         # self.edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
        
        
#         t1 = time.time()
#         lips_embed = lifshitz_embedding(edge_index, dist, 16)
#         print("lips_embedding.shape", lips_embed.shape)
#         t2 = time.time()
#         print(f"Time taken for lipschitz embedding: {t2-t1}")
#         pos_ = pos_.cpu()
#         # dm = plot_graph(pos_, edge_index, 0)

#         self.N = pos_.shape[0]
#         if self.dist_weighted_laplacian:
#             lambdas, U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, dist, self.N)
#         else:
#             lambdas, U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.N)
                
        
#         # U_padded = F.pad(U, (0, 0, 0, self.max_num_nodes - U.shape[0]))
#         # lips_embed_padded = F.pad(torch.tensor(lips_embed), (0, 0, 0, self.max_num_nodes - lips_embed.shape[0]))
#         # breakpoint()
#         # x_interpolated = interpolate_to_interior(pos_, BC_flags, self.f_bc[index])
#         data_dict = {
#             'x': interpolated_values,
#             'pde_idx_orig': self.pde_idx_orig[index],
#             'bc_idx_orig': self.bc_idx_orig[index],
#             'BC_flags': self.BC_flags[index],
#             'par_flags': self.par_flags[index],
#             'f_bc': self.f_bc[index],
#             'y': self.u[index],
#             'lambdas': lambdas,
#             'U': U,
#             'edge_index' : edge_index,
#             'edge_weight' : dist,
#             'edge_dist'  : dist,
#             'lifshitz_embedding': lips_embed,
#             'pos': pos_
#         }
#         return data_dict
        
#     def __getitem__(self, index):
#         return self.processed_data[index]

#     def __len__(self):
#         return self.N_samples
















        
# if __name__ == "__main__":
    
#     data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-GANO/Darcy/Darcy_DG.mat'
#     ntrain = 10
#     ntest = 2
#     k = 20
#     dataset_name = 'darcy_pentagon'
#     normalized = False
#     dist_weighted_laplacian = False
#     dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
#     print('dataset[0]', dataset[0])
#     print('dataset[0].x.shape', dataset[0]['x'].shape)
#     print('dataset loaded')