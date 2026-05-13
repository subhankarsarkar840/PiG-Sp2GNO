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
"""Batched version of Sp2GNO_frigate with specialized encoder for plate problem"""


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
        # input: (B, K, C), weights: (C, C, K)
        out = torch.einsum("bmi,iom->bmo", input, weights)
        return out
    
    def graph_fourier_transform(self, x, U):
        # x: (B*N, C) -> (B, N, C)
        # U: (B, N, K) where K is number of eigenvectors
        batch_size = int(x.shape[0] / self.num_nodes)
        x = x.view(batch_size, self.num_nodes, self.in_channels)
        # Batched matrix multiplication: U^T @ x for each batch
        x_wt = torch.bmm(U.transpose(1, 2), x)  # (B, K, C)
        return x_wt
    
    def inverse_graph_fourier_transform(self, x_wt, U):
        # x_wt: (B, K, C)
        # U: (B, N, K)
        batch_size = x_wt.shape[0]
        x_wt = torch.bmm(U, x_wt)  # (B, N, C)
        x_wt = x_wt.view(batch_size * self.num_nodes, self.in_channels)
        return x_wt

    def forward(self, x, U, edge_index):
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
    """Specialized encoder for plate problem: encodes BC features with coordinates"""
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder, self).__init__()
        
        self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        
    def forward(self, x, coor):
        """
        Args:
            x: BC features (B, in_channels) or (B, N_bc, features)
            coor: coordinates (B, N, 2)
        Returns:
            encoded features (B, N, out_channels)
        """
        batch_size = coor.size(0)
        num_nodes = coor.size(1)
        
        # Encode BC features
        x = self.BC_enc(x)  # (B, mid_channels)
        
        # Repeat BC encoding for all nodes
        x = x.unsqueeze(1).repeat(1, num_nodes, 1)  # (B, N, mid_channels)
        
        # Encode coordinates
        coor_enc = self.coor_pde_enc(coor)  # (B, N, mid_channels)
        
        # Concatenate and decode
        x = torch.cat([x, coor_enc], dim=-1)  # (B, N, 2*mid_channels)
        x = self.decoder(x)  # (B, N, out_channels)
        
        return x  
        

class FrigateConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super(FrigateConv, self).__init__(aggr='add')
        self.lin = nn.Linear(in_channels, out_channels)
        self.lin_r = nn.Linear(in_channels, out_channels)
        self.lin_rout = nn.Linear(out_channels, out_channels)
        self.lin_ew = nn.Linear(1, 16)
        self.gate = nn.Sequential(
                nn.Linear(16 + 2*16, 3),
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


class GraphFNO(nn.Module):
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNO, self).__init__()

        self.num_fourier_layers = num_fourier_layers
        self.width = width
        self.num_nodes = N
        self.device = device
        self.dataset = dataset
        self.no_low_freq = num_freq
        
        # Specialized encoder for plate problem (same as original)
        self.encoder = Encoder(162*2, self.width, 32)
        
        # Graph Fourier layers
        self.graph_fourier_layers = nn.ModuleList()
        for _ in range(num_fourier_layers):
            self.graph_fourier_layers.append(
                GraphFourierLayer(self.width, self.width, self.width,
                                  self.num_nodes, self.no_low_freq, self.device)
            )
        
        # Spatial convolution layers
        self.spatial_convs = nn.ModuleList()
        for i in range(num_fourier_layers):
            self.spatial_convs.append(FrigateConv(self.width, self.width))
        
        self.projection = nn.Linear(2*self.width, self.width)
        self.eig_decoder = nn.Linear(self.width, 1)
        self.q = MLP(self.width, 2, 128)

    def forward(self, batch):
        """
        Batched forward pass.
        
        Args:
            batch: PyG-like batch with:
                - x: input features (B, N, F) or (B*N, F)
                - U: eigenvectors (B, N, K) 
                - pos: node positions (B, N, 2)
                - f_BC: boundary condition features (B, N_bc, F_bc)
                - edge_index: edge indices (B, 2, E) per graph
                - edge_weight: edge weights (B, E)
                - edge_dist: edge distances (B, E)
                - lifshitz_embedding: Lipschitz embeddings (N, d) - shared across batch
                - lambdas: eigenvalues (K,)
        """
        U = batch.U
        
        # Get BC features - same processing as original
        x_BC = batch.f_BC.float()
        x_BC = x_BC[..., 2:].flatten(1, 2)  # (B, 162*2)
        
        pos = batch.pos.float()  # (B, N, 2)
        
        U = U[:, :, :self.no_low_freq]  # (B, N, K)
        edge_index = batch.edge_index
        edge_weight = batch.edge_weight
        edge_dist = batch.edge_dist
        
        batch_size = pos.size(0)
        num_nodes = pos.size(1)
        
        eig = batch.lambdas.squeeze(0)[:self.no_low_freq]
        
        # Handle Lipschitz embedding - it's shared across all samples (N, d)
        # When batched by DataLoader, it becomes (B, N, d), we take first one since it's the same
        lif_embed = batch.lifshitz_embedding
        if lif_embed.dim() == 3:
            lif_embed = lif_embed[0].float()  # (N, d) - shared across batch
        else:
            lif_embed = lif_embed.squeeze(0).float()
        
        # Combine edge indices for all batches (shift indices appropriately)
        edge_index_combined = torch.cat(
            [edge_index[i] + i * num_nodes for i in range(batch_size)],
            dim=1
        )
        edge_weight_combined = torch.cat(
            [edge_dist[i] for i in range(batch_size)],
            dim=0
        ).float()
        
        # Repeat Lipschitz embeddings for batched processing
        lif_embed_batched = lif_embed.repeat(batch_size, 1)  # (B*N, d)
        
        self.edge_index = edge_index_combined
        self.edge_weight = edge_weight_combined
        
        # Encode BC features with coordinates - batched version
        x = self.encoder(x_BC, pos)  # (B, N, width)
        
        # Reshape for layer processing
        x = x.view(-1, x.size(-1))  # (B*N, width)
        
        # Process through Graph Fourier and Spatial layers
        for i, graph_fourier_layer in enumerate(self.graph_fourier_layers):
            x_fourier = graph_fourier_layer(x, U, edge_index_combined)
            x_spatial = self.spatial_convs[i](x, edge_index_combined, edge_weight_combined, lif_embed_batched)
            x = torch.cat([x_fourier, x_spatial], dim=1)
            x = self.projection(x)
        
        # Final projection
        x = self.q(x)  # (B*N, 2)
        
        return x.view(batch_size, num_nodes, -1)  # (B, N, 2)


    def positional_encoding(self, x):
        width_ = 32
        self.center = torch.tensor([0.0001, 0.0001], device=self.device).reshape(1, 1, 2)
        self.B = torch.pi * torch.pow(2, torch.arange(0, width_//4, dtype=torch.float, device=self.device)).reshape(1, 1, 1, width_//4)
        angle = torch.atan2(x[:, :, 1] - self.center[:, :, 1], x[:, :, 0] - self.center[:, :, 0])
        radius = torch.norm(x - self.center, dim=-1, p=2)
        xd = torch.stack([x[:, :, 0], x[:, :, 1], angle, radius], dim=-1)

        b, n, d = xd.shape[0], xd.shape[1], xd.shape[2]
        x_sin = torch.sin(self.B * xd.view(b, n, d, 1)).view(b, n, d*width_//4)
        x_cos = torch.cos(self.B * xd.view(b, n, d, 1)).view(b, n, d*width_//4)

        xd = torch.cat([xd, x_sin, x_cos], dim=-1).reshape(b, n, 2*width_ + d)
        return xd
    
    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test Encoder
    model = Encoder(324, 48, 32).to(device)
    x = torch.randn(4, 324).to(device)  # Batch of 4
    pos = torch.randn(4, 6724, 2).to(device)
    out = model(x, pos)
    print('Encoder output shape:', out.shape)  # Expected: (4, 6724, 48)
    
    # Test full model
    class DummyDataset:
        def __init__(self):
            self.dataset_name = 'plate'
            self.normalized = False
            self.s = 6724
    
    B, N, E = 4, 6724, 134480
    num_freq = 64
    lif_dim = 16
    
    batch = Data(
        x=torch.randn(B, N, 2).to(device),
        U=torch.randn(B, N, num_freq).to(device),
        pos=torch.rand(B, N, 2).to(device),
        f_BC=torch.randn(B, 162, 4).to(device),  # 162 BC points with 4 features (x, y, u, v)
        edge_index=torch.randint(0, N, (B, 2, E)).to(device),
        edge_weight=torch.rand(B, E).to(device),
        edge_dist=torch.rand(B, E).to(device),
        y=torch.randn(B, N, 2).to(device),
        lambdas=torch.randn(num_freq).to(device),
        lifshitz_embedding=torch.randn(N, lif_dim).to(device)
    )
    
    model = GraphFNO(num_fourier_layers=6, width=48, N=N, num_freq=num_freq, 
                     device=device, dataset=DummyDataset()).to(device)
    out = model(batch)
    print("GraphFNO output shape:", out.shape)  # Expected: (B, N, 2)
