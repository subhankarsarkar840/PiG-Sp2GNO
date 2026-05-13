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
from utils.plate_GANO.interpolate import *

class PlateGANODataset(torch.utils.data.Dataset):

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
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_dist_laplace_interpolate_u_v'

        elif self.dist_weighted_laplacian is False:
            # self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}'
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_normalized_{self.normalized}_k_{self.k}_interpolate_u_v'
            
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
    
    
    def read_raw_data(self, data_path):
        
        mat_contents = loadmat(data_path)
        u = mat_contents['final_u'][0]    # list of M elements
        v = mat_contents['final_v'][0]    # list of M elements
        coors = mat_contents['coors_dict'][0]    # list of M elements
        flag_BC_load = mat_contents['flag_BC_load_dict'][0]
        flag_BCxy = mat_contents['flag_BCxy_dict'][0]
        flag_BCy = mat_contents['flag_BCy_dict'][0]
        self.nu = mat_contents['poisson'][0][0]    # scalar
        young = mat_contents['young'][0][0]   # scalar
        element_size = mat_contents['element_size'][0][0]   # scalar

        # scale the young's module
        scalar_factor = 1e-4
        self.young = young * scalar_factor

        '''
        prepare the data to support batchwise training
        '''
        # find the maximum number of nodes
        datasize = len(u)
        max_pde_nodes = 0
        max_par_nodes = 0
        max_bcy_nodes = 0
        max_bcxy_nodes = 0
        for i in range(datasize):
            num_pde = np.sum((1-flag_BC_load[i])*(1-flag_BCxy[i])*(1-flag_BCy[i]))
            if num_pde > max_pde_nodes:
                max_pde_nodes = num_pde
            num_par_ = np.sum((flag_BC_load[i]))
            if num_par_ > max_par_nodes:
                max_par_nodes = num_par_
            num_bcy = np.sum(flag_BCy[i])
            if num_bcy > max_bcy_nodes:
                max_bcy_nodes = num_bcy
            num_bcxy = np.sum(flag_BCxy[i])
            if num_bcxy > max_bcxy_nodes:
                max_bcxy_nodes = num_bcxy

        max_pde_nodes = int(max_pde_nodes)
        max_bcxy_nodes = int(max_bcxy_nodes)
        max_bcy_nodes = int(max_bcy_nodes)
        max_par_nodes = int(max_par_nodes)


        par = []
        for i in range(datasize):
            id_param = np.where(flag_BC_load[i]==1)[0]
            params = np.concatenate((coors[i][id_param,:],
                                    u[i][id_param,:],
                                    v[i][id_param,:]), -1)    # (B, M', 4)
            par.append(params)

            
        uT = []
        vT = []
        coorT = []
        parT = []
        par_flagT = []
        # flagT = []
        flag_BC_loadT = []
        flag_BC_yT = []
        flag_BC_xyT = []
        for i in range(datasize):
            # extract the index of pde nodes and bc nodes
            pde_idx = np.where((1-flag_BC_load[i])*(1-flag_BCxy[i])*(1-flag_BCy[i])==1)[0]
            bc_load_idx = np.where(flag_BC_load[i]==1)[0]
            bcy_idx = np.where(flag_BCy[i]==1)[0]
            bcxy_idx = np.where(flag_BCxy[i]==1)[0]

            # get the number
            # num_pde = np.size(pde_idx)
            # num_load = np.size(bc_load_idx)
            # num_bcy = np.size(bcy_idx)
            # num_bcxy = np.size(bcxy_idx)

            # re-organize solution
            up = u[i]
            # up = np.concatenate((
            #                     up[pde_idx,:], np.zeros((max_pde_nodes-num_pde,1)), 
            #                     up[bc_load_idx,:], np.zeros((max_par_nodes-num_load,1)),
            #                     up[bcy_idx,:], np.zeros((max_bcy_nodes-num_bcy,1)),
            #                     up[bcxy_idx,:], np.zeros((max_bcxy_nodes-num_bcxy,1))
            #                     ), 0)    # (max_pde+max_load+max_bcy+max_bcxy,1)
            uT.append(torch.tensor(up))
            vp = v[i]
            # vp = np.concatenate((
            #                     vp[pde_idx,:], np.zeros((max_pde_nodes-num_pde,1)), 
            #                     vp[bc_load_idx,:], np.zeros((max_par_nodes-num_load,1)),
            #                     vp[bcy_idx,:], np.zeros((max_bcy_nodes-num_bcy,1)),
            #                     vp[bcxy_idx,:], np.zeros((max_bcxy_nodes-num_bcxy,1))
            #                     ), 0)    # (max_pde+max_load+max_bcy+max_bcxy,1)
            vT.append(torch.tensor(vp))

            # re-organize coors
            coorp = coors[i]
            # coorp = np.concatenate((
            #                     coorp[pde_idx,:], np.zeros((max_pde_nodes-num_pde,2)), 
            #                     coorp[bc_load_idx,:], np.zeros((max_par_nodes-num_load,2)),
            #                     coorp[bcy_idx,:], np.zeros((max_bcy_nodes-num_bcy,2)),
            #                     coorp[bcxy_idx,:], np.zeros((max_bcxy_nodes-num_bcxy,2))
            #                     ), 0)    # (max_pde+max_load+max_bcy+max_bcxy,2)  
            # coorp = np.expand_dims(coorp, 0)    # (1, max_pde+max_load+max_bcy+max_bcxy,2) 
            coorT.append(torch.tensor(coorp)) 


            parpv = par[i]
            num_par = parpv.shape[0]
            parp = np.concatenate((parpv, np.zeros((max_par_nodes-num_par,4))), 0)    # (max_par,4)
            par_flag = np.concatenate((np.ones_like(parpv), np.zeros((max_par_nodes-num_par,4))), 0)    # (max_par,4)
            parp = np.expand_dims(parp, 0)    # (1,max_par,4)
            par_flag = np.expand_dims(par_flag, 0)    # (1,max_par,4)
            parT.append(torch.tensor(parp))
            par_flagT.append(torch.tensor(par_flag).squeeze(0))

            # re-organize node flags
            # flagp = np.concatenate((
            #                     np.ones_like(pde_idx), np.zeros((max_pde_nodes-num_pde)), 
            #                     np.ones_like(bc_load_idx), np.zeros((max_par_nodes-num_load)),
            #                     np.ones_like(bcy_idx), np.zeros((max_bcy_nodes-num_bcy)),
            #                     np.ones_like(bcxy_idx), np.zeros((max_bcxy_nodes-num_bcxy))
            #                     ), 0)    # (max_pde+max_load+max_bcy+max_bcxy)  
            
            flag_BC_xyT.append(torch.tensor(flag_BCxy[i]).squeeze(0))
            flag_BC_yT.append(torch.tensor(flag_BCy[i]).squeeze(0))
            flag_BC_loadT.append(torch.tensor(flag_BC_load[i]).squeeze(0))


        self.u = uT
        self.v = vT
        self.coor = coorT
        self.f_bc = parT
        self.flag_BC_y = flag_BC_yT
        self.flag_BC_xy = flag_BC_xyT
        self.flag_BC_load = flag_BC_loadT
        self.par_flags = par_flagT
        # breakpoint()
        # self.bc_idx_orig = bc_idx_orig_lst
        # self.pde_idx_orig = pde_idx_orig_lst
        # breakpoint()
        
    def process_and_save_graph_fno(self, index):

        
                
        # pos_ = self.coor[index]
        # BC_flags = self.BC_flags[index]
        # breakpoint()
        # pos_ = self.coor[index][np.where((BC_flags==0)|(BC_flags==1))[0],:]
        # pos_ = torch.cat([self.coor[index][np.where(BC_flags==0)[0],:] , self.coor[index][np.where(BC_flags==1)[0],:]], dim = 0)
        pos_ = self.coor[index]        
        num_nodes = pos_.shape[0]
        # pos_ = self.coor[index] #[np.where(BC_flags==0)[0],:]
        edge_index = knn_graph(pos_,  k = self.k , loop=False)            
        edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
        dist = (pos_[edge_index[0]] - pos_[edge_index[1]]).norm(dim=-1)
        
        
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

        # coors_= self.coor[index]
        # Interpolation
        left_idx = np.where(pos_[:,0]==-10.0)[0]
        right_idx = np.where(pos_[:,0]==10.0)[0]



        interpolated_tensor_u = interpolate_boundary_conditions(pos_, left_idx, right_idx, self.u[index].flatten())
        interpolated_tensor_v = interpolate_boundary_conditions(pos_, left_idx, right_idx, self.v[index].flatten())
        interpolated_tensor = np.concatenate([interpolated_tensor_u, interpolated_tensor_v], axis=-1)
        if index % 100==0:
            plot_interpolated(pos_, interpolated_tensor, index)



        # breakpoint()
        data_dict = {
            'x': interpolated_tensor,
            # 'pde_idx_orig': self.pde_idx_orig[index],
            # 'bc_idx_orig': self.bc_idx_orig[index],
            'flag_BC_y': self.flag_BC_y[index],
            'flag_BC_xy': self.flag_BC_xy[index],
            'flag_BC_load': self.flag_BC_load[index],
            'par_flags': self.par_flags[index],
            'f_bc': self.f_bc[index],
            'y': torch.cat([self.u[index], self.v[index]], dim = -1),
            'lambdas': lambdas,
            'U': U,
            'edge_index' : edge_index,
            'edge_weight' : dist,
            'edge_dist'  : dist,
            'lifshitz_embedding': lips_embed,
            'pos': pos_
        }
        # breakpoint()
        return data_dict
        
    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples
















        
if __name__ == "__main__":
    pass
    
    # data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-GANO/Darcy/Darcy_DG.mat'
    # ntrain = 10
    # ntest = 2
    # k = 20
    # dataset_name = 'darcy_pentagon'
    # normalized = False
    # dist_weighted_laplacian = False
    # dataset = DarcyPentagonDataset(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    # print('dataset[0]', dataset[0])
    # print('dataset[0].x.shape', dataset[0]['x'].shape)
    # print('dataset loaded')