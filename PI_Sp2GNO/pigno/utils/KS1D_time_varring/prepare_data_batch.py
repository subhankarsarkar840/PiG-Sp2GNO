from utils.utilities import *
from utils.utilities3 import *
import os
import sys
import torch
import numpy as np
import scipy.io
# from utils.plotting import plot_graph_1d
import h5py
from torch_geometric.data import Data
from utils.lipschitz import lifshitz_embedding
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected

class InputPrepSp2GNO:
    def __init__(self, s= 512, k_=8):
        n= s-1
        pos_ = 22*torch.pi* torch.linspace(-n / 2, n / 2, n + 1) / n

        edge_index = knn_graph(pos_,  k = k_ , loop=False)            
        self.edge_index = to_undirected(edge_index, num_nodes=pos_.shape[0])
        
        self.dist = torch.abs(pos_[self.edge_index[0]] - pos_[self.edge_index[1]])
        # edge_weight = 1.0 / (dist + 1e-6)
        # threshold = 5000

        # # Clip outliers in edge weights
        # edge_weight_clipped = edge_weight.clip(min=None, max=threshold)

        # # Normalize the clipped edge weights
        # min_weight = edge_weight_clipped.min()
        # max_weight = edge_weight_clipped.max()
        # edge_weight = (edge_weight_clipped - min_weight) / (max_weight - min_weight)
        t1 = time.time()
        edge_values = torch.ones(self.edge_index.shape[1], dtype=torch.float32)
        lips_embed = lifshitz_embedding(self.edge_index, edge_values, 16)
        self.lips_embed = torch.tensor(lips_embed)
        print("lips_embedding.shape", self.lips_embed.shape)
        t2 = time.time()
        print(f"Time taken for lipschitz embedding: {t2-t1}")
        self.pos_ = pos_.cpu()
        # dm = plot_graph_1d(pos_, edge_index, 0)

        self.N = pos_.shape[0]


        self.lambdas, self.U = calculate_lambdas_U_truncated_sparse_1d(self.edge_index, num_nodes=self.N)

    def make_input(self,input):
        B, T, N = input.shape
        data_dict = {
                'x': input.permute(0,2,1),
                'lambdas': self.lambdas.unsqueeze(0).repeat(B, 1, 1).squeeze(1),
                'U': self.U.unsqueeze(0).repeat(B, 1, 1),
                'edge_index' : self.edge_index.unsqueeze(0).repeat(B, 1, 1),
                'edge_weight' : self.dist.unsqueeze(0).repeat(B, 1, 1).squeeze(1),
                'edge_dist'  : self.dist.unsqueeze(0).repeat(B, 1, 1).squeeze(1),
                'lifshitz_embedding': self.lips_embed.unsqueeze(0).repeat(B, 1, 1),
                'pos': self.pos_.unsqueeze(0).repeat(B, 1, 1).squeeze(1)
            }
        return Data(**data_dict)
