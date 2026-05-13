"""
Batched version of Sp2GNO model for Poisson's equation.
This version supports batch processing with batch_size > 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data
import numpy as np

# Set seeds
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)


class GraphFourierLayer(nn.Module):
    """
    Graph Fourier Transform layer with batched support.
    """
    def __init__(self, in_channels, out_channels, width, N, num_freq, device):
        super(GraphFourierLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.device = device
        self.num_nodes = N
        self.no_low_freq = num_freq
        
        self.w = nn.Linear(width, width)
        self.scale = (1 / (in_channels * out_channels))
        self.weights = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.no_low_freq))
        self.norm2 = nn.LayerNorm(width)

    def compl_mul2d(self, input, weights):
        return torch.einsum("bmi,iom->bmo", input, weights)

    def graph_fourier_transform(self, x, U):
        """
        Batched Graph Fourier Transform.
        
        Args:
            x: Node features (B*N, width)
            U: Eigenvector matrix (B, N, K)
            
        Returns:
            Spectral representation (B, K, width)
        """
        B = U.shape[0]
        x = x.view(B, self.num_nodes, self.in_channels)
        # x_ft = U^T @ x for each batch
        return torch.bmm(U.transpose(1, 2), x)

    def inverse_graph_fourier_transform(self, x_wt, U):
        """
        Batched Inverse Graph Fourier Transform.
        
        Args:
            x_wt: Spectral representation (B, K, width)
            U: Eigenvector matrix (B, N, K)
            
        Returns:
            Node features (B*N, width)
        """
        # x = U @ x_wt for each batch
        x = torch.bmm(U, x_wt)
        return x.view(-1, self.in_channels)

    def forward(self, x, U, edge_index):
        U = U[:, :, :self.no_low_freq]
        x_ft = self.graph_fourier_transform(x, U)
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :self.no_low_freq, :] = self.compl_mul2d(x_ft[:, :self.no_low_freq, :], self.weights)
        x1 = self.inverse_graph_fourier_transform(out_ft, U)
        x_out = F.gelu(x1 + self.w(x))
        return self.norm2(x_out)


class MLP(nn.Module):
    """Simple MLP block."""
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLP, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, out_channels)

    def forward(self, x):
        return self.mlp2(F.relu(self.mlp1(x)))


class FrigateConv(MessagePassing):
    """
    Frigate Convolution layer for spatial message passing.
    """
    def __init__(self, in_channels, out_channels):
        super(FrigateConv, self).__init__(aggr='add')
        self.lin = nn.Linear(in_channels, out_channels)
        self.lin_ew = nn.Linear(1, 16)
        self.gate = nn.Sequential(
            nn.Linear(16 + 2 * 16, 3),
            nn.ReLU(),
            nn.Linear(3, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_weight, lipschitz_embeddings):
        x = self.lin(x)
        out = self.propagate(edge_index=edge_index, x=x, edge_weight=edge_weight, 
                            lipschitz_embeddings=lipschitz_embeddings)
        return F.normalize(out, p=2., dim=-1)

    def message(self, x_j, edge_index_i, edge_index_j, edge_weight, lipschitz_embeddings):
        ew_j = self.lin_ew(edge_weight.view(-1, 1))
        gate_input = torch.cat((ew_j, lipschitz_embeddings[edge_index_i], 
                               lipschitz_embeddings[edge_index_j]), dim=1)
        gate = self.gate(gate_input)
        return x_j * gate


class GraphFNOBatched(nn.Module):
    """
    Batched Graph Fourier Neural Operator for Poisson's equation.
    
    This model supports batch_size > 1 with proper handling of graph structure.
    """
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNOBatched, self).__init__()
        self.width = width
        self.num_nodes = N
        self.no_low_freq = num_freq
        self.device = device
        self.dataset = dataset
        
        # Input projection: (x, pos_x, pos_y) -> width
        self.p = nn.Linear(3, width)
        
        # Graph Fourier layers
        self.graph_fourier_layers = nn.ModuleList([
            GraphFourierLayer(width, width, width, N, num_freq, device)
            for _ in range(num_fourier_layers)
        ])
        
        # Spatial convolution layers
        self.spatial_convs = nn.ModuleList([
            FrigateConv(width, width)
            for _ in range(num_fourier_layers)
        ])
        
        # Projection layer to combine spectral and spatial features
        self.projection = nn.Linear(2 * width, width)
        
        # Output MLP
        self.q = MLP(width, 1, 128)

    def forward(self, batch):
        """
        Forward pass with batched input.
        
        Args:
            batch: Data object containing:
                - x: Node features (B, N, 1)
                - U: Eigenvector matrix (B, N, K)
                - pos: Node positions (B, N, 2)
                - edge_index: Edge indices (B, 2, E)
                - edge_weight: Edge weights (B, E)
                - lifshitz_embedding: Lipschitz embeddings (N, d)
                
        Returns:
            Output tensor (B, N, 1)
        """
        B, N = batch.x.shape[:2]
        x = batch.x                              # [B, N, 1]
        U = batch.U[:, :, :self.no_low_freq]     # [B, N, K]
        pos = batch.pos                          # [B, N, 2]
        
        # Concatenate input features with position
        grid = pos
        x = torch.cat([x, grid], dim=-1).float()  # [B, N, 3]
        x = x.view(B * N, -1)
        x = self.p(x)  # [B*N, width]
        
        # Build batched edge index by shifting indices for each batch
        edge_index_all, edge_weight_all = [], []
        for b in range(B):
            ei = batch.edge_index[b] + b * N  # [2, E], shift indices
            edge_index_all.append(ei)
            edge_weight_all.append(batch.edge_weight[b])
        
        edge_index = torch.cat(edge_index_all, dim=1)       # [2, total_E]
        edge_weight = torch.cat(edge_weight_all, dim=0).float()  # [total_E]
        
        # Expand Lipschitz embeddings for all batches
        lif_embed_single = batch.lifshitz_embedding[0].float()  # [N, d]
        lif_embed = lif_embed_single.repeat(B, 1)  # [B*N, d]
        
        # Apply Graph Fourier and Spatial layers
        for i, layer in enumerate(self.graph_fourier_layers):
            x_fourier = layer(x, U, edge_index)
            x_spatial = self.spatial_convs[i](x, edge_index, edge_weight, lif_embed)
            x = self.projection(torch.cat([x_fourier, x_spatial], dim=1))
        
        x = self.q(x)  # [B*N, 1]
        return x.view(B, N, 1)

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)
