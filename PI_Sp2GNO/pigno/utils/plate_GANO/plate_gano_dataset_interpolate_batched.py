"""
Batched plate GANO dataset with interpolation.
Combines interpolate preprocessing with batching support (padding + collate function).
"""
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


class PlateGANODatasetInterpolateBatched(torch.utils.data.Dataset):

    def __init__(self, data_path, ntrain, ntest, k, dataset_name, normalized=False, dist_weighted_laplacian=False):
        self.dist_weighted_laplacian = dist_weighted_laplacian
        self.normalized = normalized
        self.dataset_name = dataset_name
        self.ntrain = ntrain
        self.ntest = ntest
        self.N_samples = ntrain + ntest
        self.k = k
        
        self.path_to_data = f'../../../../processed_data/'
        print("processed_data_dir", os.path.abspath(self.path_to_data))
        os.makedirs(self.path_to_data, exist_ok=True)
        
        if self.dist_weighted_laplacian:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_interpolate_batched_normalized_{self.normalized}_k_{self.k}_dist_laplace'
        else:
            self.data_dir = f'../../../../processed_data/processed_graphs_{self.dataset_name}_interpolate_batched_normalized_{self.normalized}_k_{self.k}'

        self.read_raw_data(data_path)
        self.compute_max_nodes()
        self.make_and_save_data()

    def compute_max_nodes(self):
        max_pde_nodes = 0
        max_par_nodes = 0
        max_bcy_nodes = 0
        max_bcxy_nodes = 0
        max_total_nodes = 0
        
        for i in range(self.N_samples):
            flag_BC_load = self.flag_BC_load_raw[i]
            flag_BCxy = self.flag_BC_xy_raw[i]
            flag_BCy = self.flag_BC_y_raw[i]
            
            num_pde = int(np.sum((1 - flag_BC_load) * (1 - flag_BCxy) * (1 - flag_BCy)))
            num_par = int(np.sum(flag_BC_load))
            num_bcy = int(np.sum(flag_BCy))
            num_bcxy = int(np.sum(flag_BCxy))
            num_total = self.coor_raw[i].shape[0]
            
            max_pde_nodes = max(max_pde_nodes, num_pde)
            max_par_nodes = max(max_par_nodes, num_par)
            max_bcy_nodes = max(max_bcy_nodes, num_bcy)
            max_bcxy_nodes = max(max_bcxy_nodes, num_bcxy)
            max_total_nodes = max(max_total_nodes, num_total)
        
        self.max_pde_nodes = max_pde_nodes
        self.max_par_nodes = max_par_nodes
        self.max_bcy_nodes = max_bcy_nodes
        self.max_bcxy_nodes = max_bcxy_nodes
        self.max_total_nodes = max_total_nodes
        self.max_nodes = max_pde_nodes + max_par_nodes + max_bcy_nodes + max_bcxy_nodes
        
        print(f"Max nodes - PDE: {max_pde_nodes}, Load: {max_par_nodes}, BCy: {max_bcy_nodes}, BCxy: {max_bcxy_nodes}")
        print(f"Total max padded nodes: {self.max_nodes}, Max original nodes: {max_total_nodes}")

    def read_raw_data(self, data_path):
        mat_contents = loadmat(data_path)
        u = mat_contents['final_u'][0]
        v = mat_contents['final_v'][0]
        coors = mat_contents['coors_dict'][0]
        flag_BC_load = mat_contents['flag_BC_load_dict'][0]
        flag_BCxy = mat_contents['flag_BCxy_dict'][0]
        flag_BCy = mat_contents['flag_BCy_dict'][0]
        self.nu = mat_contents['poisson'][0][0]
        young = mat_contents['young'][0][0]
        self.element_size = mat_contents['element_size'][0][0]
        
        scalar_factor = 1e-4
        self.young = young * scalar_factor
        
        self.u_raw = u
        self.v_raw = v
        self.coor_raw = coors
        self.flag_BC_load_raw = flag_BC_load
        self.flag_BC_xy_raw = flag_BCxy
        self.flag_BC_y_raw = flag_BCy

    def make_and_save_data(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        all_files_exist = os.path.exists(os.path.join(self.data_dir, f"data.pt"))
        if all_files_exist:
            self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
            self.N = self.max_nodes
            print("Data files already exist. Skipping data generation.")
            return
        
        data_list = []
        for index in range(self.N_samples):
            data = self.process_and_save_graph_fno(index)
            data_list.append(data)
        
        data_path = os.path.join(self.data_dir, f"data.pt")
        torch.save(data_list, data_path)
        self.processed_data = torch.load(os.path.join(self.data_dir, f"data.pt"), map_location='cpu')
        self.N = self.max_nodes

    def process_and_save_graph_fno(self, index):
        u = self.u_raw[index]
        v = self.v_raw[index]
        coors = self.coor_raw[index]
        flag_BC_load = self.flag_BC_load_raw[index].flatten()
        flag_BCxy = self.flag_BC_xy_raw[index].flatten()
        flag_BCy = self.flag_BC_y_raw[index].flatten()
        
        # Extract indices for different node types
        pde_idx = np.where((1 - flag_BC_load) * (1 - flag_BCxy) * (1 - flag_BCy) == 1)[0]
        bc_load_idx = np.where(flag_BC_load == 1)[0]
        bcy_idx = np.where(flag_BCy == 1)[0]
        bcxy_idx = np.where(flag_BCxy == 1)[0]
        
        num_pde = len(pde_idx)
        num_load = len(bc_load_idx)
        num_bcy = len(bcy_idx)
        num_bcxy = len(bcxy_idx)
        num_original = coors.shape[0]
        
        # Pad solutions
        up = np.concatenate([
            u[pde_idx, :], np.zeros((self.max_pde_nodes - num_pde, 1)),
            u[bc_load_idx, :], np.zeros((self.max_par_nodes - num_load, 1)),
            u[bcy_idx, :], np.zeros((self.max_bcy_nodes - num_bcy, 1)),
            u[bcxy_idx, :], np.zeros((self.max_bcxy_nodes - num_bcxy, 1))
        ], axis=0)
        
        vp = np.concatenate([
            v[pde_idx, :], np.zeros((self.max_pde_nodes - num_pde, 1)),
            v[bc_load_idx, :], np.zeros((self.max_par_nodes - num_load, 1)),
            v[bcy_idx, :], np.zeros((self.max_bcy_nodes - num_bcy, 1)),
            v[bcxy_idx, :], np.zeros((self.max_bcxy_nodes - num_bcxy, 1))
        ], axis=0)
        
        # Pad coordinates
        coorp = np.concatenate([
            coors[pde_idx, :], np.zeros((self.max_pde_nodes - num_pde, 2)),
            coors[bc_load_idx, :], np.zeros((self.max_par_nodes - num_load, 2)),
            coors[bcy_idx, :], np.zeros((self.max_bcy_nodes - num_bcy, 2)),
            coors[bcxy_idx, :], np.zeros((self.max_bcxy_nodes - num_bcxy, 2))
        ], axis=0)
        
        # Create padded flags
        flag_BC_load_padded = np.concatenate([
            np.zeros(self.max_pde_nodes),
            np.ones(num_load), np.zeros(self.max_par_nodes - num_load),
            np.zeros(self.max_bcy_nodes),
            np.zeros(self.max_bcxy_nodes)
        ], axis=0)
        
        flag_BC_y_padded = np.concatenate([
            np.zeros(self.max_pde_nodes),
            np.zeros(self.max_par_nodes),
            np.ones(num_bcy), np.zeros(self.max_bcy_nodes - num_bcy),
            np.zeros(self.max_bcxy_nodes)
        ], axis=0)
        
        flag_BC_xy_padded = np.concatenate([
            np.zeros(self.max_pde_nodes),
            np.zeros(self.max_par_nodes),
            np.zeros(self.max_bcy_nodes),
            np.ones(num_bcxy), np.zeros(self.max_bcxy_nodes - num_bcxy)
        ], axis=0)
        
        valid_mask = np.concatenate([
            np.ones(num_pde), np.zeros(self.max_pde_nodes - num_pde),
            np.ones(num_load), np.zeros(self.max_par_nodes - num_load),
            np.ones(num_bcy), np.zeros(self.max_bcy_nodes - num_bcy),
            np.ones(num_bcxy), np.zeros(self.max_bcxy_nodes - num_bcxy)
        ], axis=0)
        
        pde_mask = np.concatenate([
            np.ones(num_pde), np.zeros(self.max_pde_nodes - num_pde),
            np.zeros(self.max_par_nodes),
            np.zeros(self.max_bcy_nodes),
            np.zeros(self.max_bcxy_nodes)
        ], axis=0)
        
        # Boundary parameters
        id_param = np.where(flag_BC_load == 1)[0]
        params = np.concatenate([
            coors[id_param, :],
            u[id_param, :],
            v[id_param, :]
        ], axis=-1)
        num_par = params.shape[0]
        parp = np.concatenate([params, np.zeros((self.max_par_nodes - num_par, 4))], axis=0)
        par_flag = np.concatenate([np.ones(num_par), np.zeros(self.max_par_nodes - num_par)], axis=0)
        
        pos_ = torch.tensor(coorp, dtype=torch.float32)
        valid_idx = np.where(valid_mask == 1)[0]
        pos_valid = pos_[valid_idx]
        
        # Build KNN graph on valid nodes only
        if len(valid_idx) > 0:
            edge_index_local = knn_graph(pos_valid, k=self.k, loop=False)
            edge_index_local = to_undirected(edge_index_local, num_nodes=len(valid_idx))
            
            # Map back to padded indices
            reverse_map = torch.tensor(valid_idx, dtype=torch.long)
            edge_index = reverse_map[edge_index_local]
            
            dist = (pos_[edge_index[0]] - pos_[edge_index[1]]).norm(dim=-1)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            dist = torch.zeros(0)
        
        # Compute Lipschitz embedding
        t1 = time.time()
        if len(valid_idx) > 0:
            lips_embed = lifshitz_embedding(edge_index, dist, 16)
            lips_embed_padded = torch.zeros((self.max_nodes, 16), dtype=torch.float32)
            lips_embed_padded[:lips_embed.shape[0], :] = torch.tensor(lips_embed, dtype=torch.float32)
        else:
            lips_embed_padded = torch.zeros((self.max_nodes, 16), dtype=torch.float32)
        t2 = time.time()
        print(f"Sample {index}: Time taken for lipschitz embedding: {t2-t1:.4f}s")
        
        # Compute graph Laplacian eigenvectors
        if self.dist_weighted_laplacian:
            lambdas, U = calculate_lambdas_U_truncated_edgeweight_sparse(edge_index, dist, self.max_nodes)
        else:
            lambdas, U = calculate_lambdas_U_truncated_sparse(edge_index, num_nodes=self.max_nodes)
        
        # Interpolation for boundary conditions (same as non-batched interpolate version)
        # Find left and right boundary indices in padded coordinates
        left_idx = np.where(coorp[:, 0] == -10.0)[0]
        right_idx = np.where(coorp[:, 0] == 10.0)[0]
        
        # Use original coordinates and solution for interpolation
        pos_original = torch.tensor(coors, dtype=torch.float32)
        left_idx_orig = np.where(coors[:, 0] == -10.0)[0]
        right_idx_orig = np.where(coors[:, 0] == 10.0)[0]
        
        interpolated_tensor_u = interpolate_boundary_conditions(pos_original, left_idx_orig, right_idx_orig, u.flatten())
        interpolated_tensor_v = interpolate_boundary_conditions(pos_original, left_idx_orig, right_idx_orig, v.flatten())
        # interpolated_tensor_u has shape [N, 2] (left_interp, right_interp for u)
        # interpolated_tensor_v has shape [N, 2] (left_interp, right_interp for v)
        interpolated_tensor = np.concatenate([interpolated_tensor_u, interpolated_tensor_v], axis=-1)  # [N, 4]
        
        # Pad interpolated tensor to match padded structure
        # Shape is [max_nodes, 4] where 4 = [u_left_interp, u_right_interp, v_left_interp, v_right_interp]
        interpolated_padded = np.zeros((self.max_nodes, 4))
        
        # Fill in the data according to the padded structure
        # PDE nodes
        interpolated_padded[:num_pde, :] = interpolated_tensor[pde_idx, :]
        
        # Load nodes
        offset = self.max_pde_nodes
        interpolated_padded[offset:offset+num_load, :] = interpolated_tensor[bc_load_idx, :]
        
        # BCy nodes
        offset = self.max_pde_nodes + self.max_par_nodes
        interpolated_padded[offset:offset+num_bcy, :] = interpolated_tensor[bcy_idx, :]
        
        # BCxy nodes
        offset = self.max_pde_nodes + self.max_par_nodes + self.max_bcy_nodes
        interpolated_padded[offset:offset+num_bcxy, :] = interpolated_tensor[bcxy_idx, :]
        
        if index % 100 == 0:
            plot_interpolated(pos_original, interpolated_tensor, index)
        
        data_dict = {
            'x': torch.tensor(interpolated_padded, dtype=torch.float32),  # [u_left_interp, u_right_interp, v_left_interp, v_right_interp]
            'f_bc': torch.tensor(parp, dtype=torch.float32).unsqueeze(0),
            'y': torch.cat([torch.tensor(up, dtype=torch.float32), torch.tensor(vp, dtype=torch.float32)], dim=-1),
            'flag_BC_y': torch.tensor(flag_BC_y_padded, dtype=torch.float32),
            'flag_BC_xy': torch.tensor(flag_BC_xy_padded, dtype=torch.float32),
            'flag_BC_load': torch.tensor(flag_BC_load_padded, dtype=torch.float32),
            'par_flags': torch.tensor(par_flag, dtype=torch.float32).unsqueeze(-1).expand(-1, 4),
            'valid_mask': torch.tensor(valid_mask, dtype=torch.float32),
            'pde_mask': torch.tensor(pde_mask, dtype=torch.float32),
            'lambdas': lambdas,
            'U': U,
            'edge_index': edge_index,
            'edge_weight': dist,
            'edge_dist': dist,
            'lifshitz_embedding': lips_embed_padded,
            'pos': pos_.unsqueeze(0),
            'num_original_nodes': num_original,
            'num_pde': num_pde,
            'num_load': num_load,
            'num_bcy': num_bcy,
            'num_bcxy': num_bcxy,
        }
        return data_dict

    def __getitem__(self, index):
        return self.processed_data[index]

    def __len__(self):
        return self.N_samples


def collate_batch_plate_gano_interpolate(batch_list):
    """Collate function for batching plate GANO interpolate dataset."""
    B = len(batch_list)
    
    x = torch.stack([b['x'] for b in batch_list], dim=0)
    f_bc = torch.stack([b['f_bc'] for b in batch_list], dim=0)
    y = torch.stack([b['y'] for b in batch_list], dim=0)
    flag_BC_y = torch.stack([b['flag_BC_y'] for b in batch_list], dim=0)
    flag_BC_xy = torch.stack([b['flag_BC_xy'] for b in batch_list], dim=0)
    flag_BC_load = torch.stack([b['flag_BC_load'] for b in batch_list], dim=0)
    par_flags = torch.stack([b['par_flags'] for b in batch_list], dim=0)
    valid_mask = torch.stack([b['valid_mask'] for b in batch_list], dim=0)
    pde_mask = torch.stack([b['pde_mask'] for b in batch_list], dim=0)
    U = torch.stack([b['U'] for b in batch_list], dim=0)
    lambdas = torch.stack([b['lambdas'] for b in batch_list], dim=0)
    pos = torch.stack([b['pos'] for b in batch_list], dim=0)
    lifshitz_embedding = torch.stack([b['lifshitz_embedding'] for b in batch_list], dim=0)
    
    # Pad edge indices and weights
    max_edges = max(b['edge_index'].shape[1] for b in batch_list)
    edge_index_list = []
    edge_weight_list = []
    edge_dist_list = []
    for b in batch_list:
        ei = b['edge_index']
        ew = b['edge_weight']
        ed = b['edge_dist']
        pad_size = max_edges - ei.shape[1]
        if pad_size > 0:
            ei = F.pad(ei, (0, pad_size), value=0)
            ew = F.pad(ew, (0, pad_size), value=0)
            ed = F.pad(ed, (0, pad_size), value=0)
        edge_index_list.append(ei)
        edge_weight_list.append(ew)
        edge_dist_list.append(ed)
    
    edge_index = torch.stack(edge_index_list, dim=0)
    edge_weight = torch.stack(edge_weight_list, dim=0)
    edge_dist = torch.stack(edge_dist_list, dim=0)
    
    num_pde = torch.tensor([b['num_pde'] for b in batch_list])
    num_load = torch.tensor([b['num_load'] for b in batch_list])
    num_bcy = torch.tensor([b['num_bcy'] for b in batch_list])
    num_bcxy = torch.tensor([b['num_bcxy'] for b in batch_list])
    num_original_nodes = torch.tensor([b['num_original_nodes'] for b in batch_list])
    
    return {
        'x': x,  # (B, N, 4) - [interp_u, interp_v, x, y]
        'f_bc': f_bc.squeeze(1),
        'y': y,
        'flag_BC_y': flag_BC_y,
        'flag_BC_xy': flag_BC_xy,
        'flag_BC_load': flag_BC_load,
        'par_flags': par_flags,
        'valid_mask': valid_mask,
        'pde_mask': pde_mask,
        'U': U,
        'lambdas': lambdas,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'edge_dist': edge_dist,
        'pos': pos.squeeze(1),
        'lifshitz_embedding': lifshitz_embedding,
        'num_pde': num_pde,
        'num_load': num_load,
        'num_bcy': num_bcy,
        'num_bcxy': num_bcxy,
        'num_original_nodes': num_original_nodes,
    }


if __name__ == "__main__":
    data_path = '/home/subhankar/PI-Sp2GNO/raw_data/PI-GANO/Plate/plate_stress_DG.mat'
    ntrain = 10
    ntest = 2
    k = 20
    dataset_name = 'Plate_GANO_interpolate_batched'
    normalized = False
    dist_weighted_laplacian = False
    dataset = PlateGANODatasetInterpolateBatched(data_path, ntrain, ntest, k, dataset_name, normalized, dist_weighted_laplacian)
    print('dataset[0]', dataset[0])
    print('dataset[0]["x"].shape', dataset[0]['x'].shape)
    print('dataset loaded')
