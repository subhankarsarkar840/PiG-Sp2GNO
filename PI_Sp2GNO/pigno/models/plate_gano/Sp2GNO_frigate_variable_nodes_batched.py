import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, dense_to_sparse
import torch_geometric.nn as gnn
import inspect
import os
import matplotlib.pyplot as plt
from timeit import default_timer
from torch_geometric.nn import radius_graph
from torch_geometric.nn import knn_graph
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
import numpy as np
from torch_geometric.nn.conv import MessagePassing
import math
from .encoders import *

class GraphFourierLayer(nn.Module):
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
        out = torch.einsum("bmi,iom->bmo", input, weights)
        return out
    
    def graph_fourier_transform(self, x, U):
        batch_size = U.shape[0]
        num_nodes = U.shape[1]
        x = x.view(batch_size, num_nodes, self.in_channels)
        x_wt = torch.bmm(U.transpose(1, 2), x)
        return x_wt
    
    def inverse_graph_fourier_transform(self, x_wt, U):
        batch_size = x_wt.shape[0]
        num_nodes = U.shape[1]
        x_wt = torch.bmm(U, x_wt)
        x_wt = x_wt.view(batch_size * num_nodes, self.in_channels)
        return x_wt

    def forward(self, x, U, edge_index, batch_size, num_nodes):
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
    
class MLP3Layer(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLP3Layer, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, mid_channels)
        self.mlp3 = nn.Linear(mid_channels, out_channels)

    def forward(self, x):
        x = self.mlp1(x)
        x = F.relu(x)
        x = self.mlp2(x)
        x = F.relu(x)
        x = self.mlp3(x)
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
    
class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder, self).__init__()
        self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        
    def forward(self, x, coor):
        x = self.BC_enc(x)
        x = x.repeat(coor.size(1), 1).unsqueeze(0)
        coor = self.coor_pde_enc(coor)
        x = torch.cat([x, coor], dim=-1)
        x = self.decoder(x)
        return x  
        

class GraphFNOBatched(nn.Module):
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNOBatched, self).__init__()

        self.num_fourier_layers = num_fourier_layers
        self.width = width
        self.num_nodes = N
        self.device = device
        self.dataset = dataset
        
        pigano_config = {'model': {'fc_dim': 128, 'out_dim': self.width, 'N_layer': 3}}
        self.encoder = PI_GANO(pigano_config)
        self.enc_mask_down_lift = nn.Linear(256, self.width)
        
        self.no_low_freq = num_freq
        self.graph_fourier_layers = nn.ModuleList()
        for _ in range(num_fourier_layers):
            self.graph_fourier_layers.append(GraphFourierLayer(self.width, self.width, self.width,
                                                               self.num_nodes, self.no_low_freq, self.device))
        
        self.spatial_convs = nn.ModuleList()
        for i in range(num_fourier_layers):
            self.spatial_convs.append(FrigateConvBatched(self.width, self.width))
        
        self.projection = nn.Linear(3 * self.width, self.width)
        self.eig_decoder = nn.Linear(self.width, 1)
        self.q = MLP(self.width, 2, 128)

    def forward(self, batch):
        U = batch.U
        x_BC = batch.f_bc.float()
        pos = batch.pos.float()
        
        batch_size = pos.size(0)
        num_nodes = pos.size(1)
        
        U = U[:, :, :self.no_low_freq]
        edge_index = batch.edge_index
        edge_weight = batch.edge_weight
        edge_dist = batch.edge_dist
        eig = batch.lambdas[:, :self.no_low_freq]
        lif_embed = batch.lifshitz_embedding.float()
        valid_mask = batch.valid_mask
        
        par_flag = batch.par_flags.float()
        flag_BC_y = batch.flag_BC_y.float()
        flag_BC_xy = batch.flag_BC_xy.float()
        flag_BC_load = batch.flag_BC_load.float()
        
        encoded_list = []
        enc_list = []
        for b in range(batch_size):
            shape_flag_b = torch.ones_like(torch.tensor(np.where(flag_BC_xy[b].flatten().cpu() == 1)[0])).unsqueeze(-1).unsqueeze(0).to(self.device)
            shape_coor_b = pos[b:b+1, np.where(shape_flag_b.flatten().cpu() == 1)[0], :]
            
            x_b, enc_b = self.encoder(
                pos[b:b+1, ..., 0], 
                pos[b:b+1, ..., 1],
                x_BC[b:b+1].squeeze(0),
                par_flag[b:b+1, ..., 0],
                shape_coor_b,
                shape_flag_b
            )
            encoded_list.append(x_b)
            enc_list.append(enc_b)
        
        x = torch.cat(encoded_list, dim=0)
        enc = torch.cat(enc_list, dim=0)
        enc_downlifted = self.enc_mask_down_lift(enc.float())
        
        x = x.view(batch_size * num_nodes, -1)
        enc_downlifted = enc_downlifted.squeeze(1).repeat_interleave(num_nodes, dim=0)
        
        offset = torch.arange(batch_size, device=self.device) * num_nodes
        offset = offset.view(-1, 1, 1)
        edge_index_batched = edge_index + offset
        edge_index_batched = edge_index_batched.view(2, -1)
        
        edge_weight_batched = edge_dist.view(-1).float()
        
        lif_embed_batched = lif_embed.view(batch_size * num_nodes, -1)
        
        for i, graph_fourier_layer in enumerate(self.graph_fourier_layers):
            x_fourier = graph_fourier_layer(x, U, edge_index_batched, batch_size, num_nodes)
            x_spatial = self.spatial_convs[i](x, edge_index_batched, edge_weight_batched, lif_embed_batched)
            x = torch.cat([x_fourier, x_spatial, enc_downlifted], dim=1)
            x = self.projection(x)
        
        x = self.q(x)
        x = x.view(batch_size, num_nodes, 2)
        
        return x


class FrigateConvBatched(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super(FrigateConvBatched, self).__init__(aggr='add')
        self.lin = nn.Linear(in_channels, out_channels)
        self.lin_r = nn.Linear(in_channels, out_channels)
        self.lin_rout = nn.Linear(out_channels, out_channels)
        self.lin_ew = nn.Linear(1, 16)
        self.gate = nn.Sequential(
            nn.Linear(16 + 2 * 16, 3),
            nn.ReLU(),
            nn.Linear(3, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_weight, lipschitz_embeddings):
        x = self.lin(x)
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight, lipschitz_embeddings=lipschitz_embeddings)
        out = F.normalize(out, p=2., dim=-1)
        return out
    
    def message(self, x_j, edge_index_i, edge_index_j, edge_weight, lipschitz_embeddings):
        edge_weight_j = edge_weight.view(-1, 1)
        edge_weight_j = self.lin_ew(edge_weight_j)
        gating_input = torch.cat((edge_weight_j, lipschitz_embeddings[edge_index_i],
            lipschitz_embeddings[edge_index_j]), dim=1)
        gating = self.gate(gating_input)
        output = x_j * gating
        return output


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Encoder(684, 32, 32).to(device)
    x = torch.randn(1, 684, 3).to(device)
    pos = torch.randn(1, 3128, 2).to(device)
    out = model(x, pos)
    print('out.shape:', out.shape)
