"""
TRUE Batched version of Sp2GNO_frigate_variable_nodes.py

This model uses the SAME architecture as the non-batched version:
- PI_GANO encoder (not Encoder1)
- 3*width projection (not 2*width)
- Same FrigateConv for spatial convolution

The only difference is it handles batched inputs with padding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, dense_to_sparse
import torch_geometric.nn as gnn
import inspect
import os
from timeit import default_timer
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
import numpy as np
from torch_geometric.nn.conv import MessagePassing
import math
from models.darcy_pentagon.encoders import *


class GraphFourierLayer(nn.Module):
    """
    Batched Graph Fourier Layer - handles (B, N, C) inputs with padded eigenvectors.
    """
    def __init__(self, in_channels, out_channels, width, N, num_freq, device):
        super(GraphFourierLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.device = device
        self.num_nodes = N
        self.no_low_freq = num_freq
        self.w = nn.Linear(self.width, self.width)

        self.scale = (1 / (in_channels * out_channels))
        self.p = 0.0
        self.mlp = MLP(self.width, self.width, self.width)

        self.weights = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.no_low_freq, dtype=torch.float))
        self.norm1 = nn.LayerNorm(self.width)
        self.norm2 = nn.LayerNorm(self.width)
        self.mlp_dropout = MLPDropout(self.width, self.width, self.width)
        self.mlp_dropout1 = MLPDropout1(self.width, self.width, self.width)

        self.ft_dropout = nn.Dropout(0.1)

    def compl_mul2d(self, input, weights):
        # input: (B, N_freq, in_channels)
        # weights: (in_channels, out_channels, N_freq)
        # out: (B, N_freq, out_channels)
        out = torch.einsum("bmi,iom->bmo", input, weights)
        return out
    
    def graph_fourier_transform(self, x, U):
        # x: (B, N, in_channels)
        # U: (B, N, N_freq)
        # Output: (B, N_freq, in_channels)
        x_wt = torch.bmm(U.transpose(1, 2), x)
        return x_wt
    
    def inverse_graph_fourier_transform(self, x_wt, U):
        # x_wt: (B, N_freq, in_channels)
        # U: (B, N, N_freq)
        # Output: (B, N, in_channels)
        out = torch.bmm(U, x_wt)
        return out

    def forward(self, x, U, edge_index):
        # x: (B, N, width)
        # U: (B, N, N_freq)
        
        U = U[:, :, :self.no_low_freq]

        x_ft = self.graph_fourier_transform(x, U)
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :self.no_low_freq, :] = self.compl_mul2d(x_ft[:, :self.no_low_freq, :], self.weights)
        x1 = self.inverse_graph_fourier_transform(out_ft, U)

        x_out = x1 + self.w(x)
        x_out = F.gelu(x_out)
        x_out = self.norm2(x_out)

        return x_out


class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLP, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, out_channels)

    def forward(self, x):
        x = self.mlp1(x)
        x = F.relu(x)
        x = self.mlp2(x)
        return x
    
class MLPDropout(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLPDropout, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, out_channels)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        x = self.mlp1(x)
        x = self.dropout1(x)
        x = F.relu(x)
        x = self.mlp2(x)
        x = self.dropout2(x)
        return x

class MLPDropout1(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLPDropout1, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, out_channels)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        x = self.mlp1(x)
        x = self.dropout1(x)
        x = F.relu(x)
        return x
    

class GraphFNO(nn.Module):
    """
    TRUE Batched GraphFNO - uses SAME architecture as non-batched version:
    - PI_GANO encoder
    - 3*width projection (concatenates x_fourier, x_spatial, enc_downlifted)
    """
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNO, self).__init__()

        self.num_fourier_layers = num_fourier_layers
        self.width = width
        self.num_nodes = N
        self.device = device
        self.dataset = dataset
        
        # SAME encoder as non-batched version: PI_GANO
        pigano_config = {'model': {'fc_dim': 128, 'out_dim': self.width, 'N_layer': 3}}
        self.encoder = PI_GANO(pigano_config)
        self.enc_mask_down_lift = nn.Linear(256, self.width)

        self.graph_fourier_layers = nn.ModuleList()
        self.no_low_freq = num_freq
        for _ in range(num_fourier_layers):
            self.graph_fourier_layers.append(GraphFourierLayer(self.width, self.width, self.width,
                                                               self.num_nodes, self.no_low_freq, self.device))

        self.spatial_convs = nn.ModuleList()
        for i in range(num_fourier_layers):
            self.spatial_convs.append(FrigateConv(self.width, self.width))
        
        # SAME projection as non-batched: 3*width -> width
        self.projection = nn.Linear(3*self.width, self.width)

        self.eig_decoder = nn.Linear(self.width, 1)
        self.q = MLP(self.width, 1, 128)

    def forward(self, batch):
        """
        Forward pass for batched input.
        
        Expected batch attributes:
        - x: (B, N, 2) - node coordinates (used as pos in non-batched)
        - pos: (B, N, 2) - same as x for this dataset
        - U: (B, N, num_freq) - eigenvector matrices
        - f_bc: (B, M, 3) - boundary condition parameters
        - par_flags: (B, M, 3) - boundary parameter masks
        - BC_flags: (B, N) - node type flags (0=interior, 1=boundary, -1=padding)
        - edge_index: (2, total_edges) - concatenated edge indices with offsets
        - edge_dist: (total_edges,) - edge distances
        - lifshitz_embedding: (B, N, 16) - Lipschitz embeddings
        """
        # Get inputs - use x as coordinates (same as non-batched which uses batch.x)
        pos = batch.x.float()  # (B, N, 2) - coordinates
        U = batch.U
        x_BC = batch.f_bc.float()  # (B, M, 3)
        
        BC_mask = batch.par_flags[..., 0]  # (B, M)
        Node_flags = batch.BC_flags  # (B, N)
        
        # Handle node flags for masking
        max_num_nodes = Node_flags.size(1)
        Node_flags_processed = torch.where(
            Node_flags == -1, 
            torch.tensor(0.0, dtype=Node_flags.dtype, device=Node_flags.device),
            torch.where(Node_flags == 0, torch.tensor(1.0, dtype=Node_flags.dtype, device=Node_flags.device), Node_flags)
        )

        U = U[:, :, :self.no_low_freq]
        edge_index = batch.edge_index
        edge_dist = batch.edge_dist.float()
        
        batch_size = pos.size(0)
        num_nodes = pos.size(1)
        self.num_nodes = num_nodes
        
        lif_embed = batch.lifshitz_embedding.float()  # (B, N, 16)
        lif_embed_flat = lif_embed.view(-1, lif_embed.shape[-1])  # (B*N, 16)

        # Encoder - SAME as non-batched: PI_GANO encoder
        # PI_GANO expects: (x_coor, y_coor, par, par_flag, shape_coor, shape_flag)
        x, enc = self.encoder(
            pos[..., 0],      # x_coor: (B, N)
            pos[..., 1],      # y_coor: (B, N)
            x_BC,             # par: (B, M, 3)
            BC_mask,          # par_flag: (B, M)
            x_BC[..., [0, 1]], # shape_coor: (B, M, 2)
            BC_mask           # shape_flag: (B, M)
        )
        
        # Downlift encoder output - SAME as non-batched
        enc_downlifted = self.enc_mask_down_lift(enc.float())  # (B, 1, width)
        
        # x is (B, N, width) from encoder
        
        for i, graph_fourier_layer in enumerate(self.graph_fourier_layers):
            # Spectral Conv: (B, N, width) -> (B, N, width)
            x_fourier = graph_fourier_layer(x, U, edge_index)
            
            # Spatial Conv: needs flattened input (B*N, width)
            x_flat = x.view(-1, self.width)
            x_spatial_flat = self.spatial_convs[i](x_flat, edge_index, edge_dist, lif_embed_flat)
            x_spatial = x_spatial_flat.view(batch_size, num_nodes, self.width)
            
            # SAME concatenation as non-batched: [x_fourier, x_spatial, enc_downlifted]
            # enc_downlifted is (B, 1, width), repeat to (B, N, width)
            enc_repeated = enc_downlifted.repeat(1, num_nodes, 1)
            x = torch.cat([x_fourier, x_spatial, enc_repeated], dim=2)  # (B, N, 3*width)
            x = self.projection(x)  # (B, N, width)
            
        x = self.q(x)  # (B, N, 1)
        return x


class FrigateConv(MessagePassing):
    def __init__(this, in_channels, out_channels):
        super(FrigateConv, this).__init__(aggr='add')
        this.lin = nn.Linear(in_channels, out_channels)
        this.lin_r = nn.Linear(in_channels, out_channels)
        this.lin_rout = nn.Linear(out_channels, out_channels)
        this.lin_ew = nn.Linear(1, 16)
        this.gate = nn.Sequential(
                nn.Linear(16 + 2*16, 3),
                nn.ReLU(),
                nn.Linear(3, 1),
                nn.Sigmoid(),
                )

    def forward(this, x, edge_index, edge_weight, lipschitz_embeddings):
        x = this.lin(x)
        out = this.propagate(edge_index, x=x, edge_weight=edge_weight, lipschitz_embeddings=lipschitz_embeddings)
        out = F.normalize(out, p=2., dim=-1)
        return out
    
    def message(this, x_j, edge_index_i, edge_index_j, edge_weight, lipschitz_embeddings):
        edge_weight_j = edge_weight.view(-1, 1)
        edge_weight_j = this.lin_ew(edge_weight_j)
        gating_input = torch.cat((edge_weight_j, lipschitz_embeddings[edge_index_i],
            lipschitz_embeddings[edge_index_j]), dim=1)

        gating = this.gate(gating_input)
        output = x_j * gating
        return output


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("TRUE Batched Model loaded successfully")
