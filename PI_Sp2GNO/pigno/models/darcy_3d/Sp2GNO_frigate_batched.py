import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data

# Set seeds
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

# -----------------------------
# Graph Fourier Layer (Batched)
# -----------------------------
class GraphFourierLayer(nn.Module):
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
        B = U.shape[0]
        x = x.view(B, self.num_nodes, self.in_channels)
        return torch.bmm(U.transpose(1, 2), x)

    def inverse_graph_fourier_transform(self, x_wt, U):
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


# -----------------------------
# Simple MLP
# -----------------------------
class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(MLP, self).__init__()
        self.mlp1 = nn.Linear(in_channels, mid_channels)
        self.mlp2 = nn.Linear(mid_channels, out_channels)

    def forward(self, x):
        return self.mlp2(F.relu(self.mlp1(x)))


# -----------------------------
# Frigate Conv
# -----------------------------
class FrigateConv(MessagePassing):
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
        x = this_lin = self.lin(x)
        return F.normalize(self.propagate(edge_index=edge_index, x=x, edge_weight=edge_weight, lipschitz_embeddings=lipschitz_embeddings), p=2., dim=-1)

    def message(self, x_j, edge_index_i, edge_index_j, edge_weight, lipschitz_embeddings):
        ew_j = self.lin_ew(edge_weight.view(-1, 1))
        gate_input = torch.cat((ew_j, lipschitz_embeddings[edge_index_i], lipschitz_embeddings[edge_index_j]), dim=1)
        gate = self.gate(gate_input)
        return x_j * gate


# -----------------------------
# GraphFNO Model (Batched)
# -----------------------------
class GraphFNO(nn.Module):
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNO, self).__init__()
        self.width = width
        self.num_nodes = N
        self.no_low_freq = num_freq
        self.device = device
        self.dataset = dataset
        
        # In Darcy 3D, input is Permeability (1) + Coords (3) = 4 channels
        self.p = nn.Linear(4, width)

        self.graph_fourier_layers = nn.ModuleList([
            GraphFourierLayer(width, width, width, N, num_freq, device)
            for _ in range(num_fourier_layers)
        ])
        self.spatial_convs = nn.ModuleList([
            FrigateConv(width, width)
            for _ in range(num_fourier_layers)
        ])
        self.projection = nn.Linear(2 * width, width)
        self.q = MLP(width, 1, 128)

    def forward(self, batch):
        # Handle batched input
        # batch.x: (B, N, 1) permeability
        # batch.U: (B, N, K) eigenvectors
        # batch.pos: (B, N, 3) positions
        # batch.edge_index: (B, 2, E) or shifted flattened (2, B*E)
        # batch.edge_dist: (B, E) or flattened (B*E,)
        # batch.lifshitz_embedding: (B, N, lif_dim) or (N, lif_dim)
        
        B = batch.x.shape[0]
        N = batch.x.shape[1]
        
        x_perm = batch.x  # (B, N, 1)
        pos = batch.pos.view(B, N, 3)  # (B, N, 3)
        U = batch.U[:, :, :self.no_low_freq]  # (B, N, K)
        
        # Concatenate permeability and positions
        x = torch.cat([x_perm, pos], dim=-1)  # (B, N, 4)
        x = x.view(B * N, -1)  # (B*N, 4)
        x = self.p(x)  # (B*N, width)
        
        # Handle edges
        if batch.edge_index.dim() == 3:
            # (B, 2, E) -> convert to shifted flattened (2, B*E)
            edge_index_all, edge_weight_all = [], []
            for b in range(B):
                ei = batch.edge_index[b] + b * N
                edge_index_all.append(ei)
                edge_weight_all.append(batch.edge_dist[b])
            edge_index = torch.cat(edge_index_all, dim=1)
            edge_weight = torch.cat(edge_weight_all, dim=0).float()
        else:
            # Already flattened (typical if using torch_geometric DataLoader)
            edge_index = batch.edge_index
            edge_weight = batch.edge_dist.float()
        
        # Handle lifshitz embedding
        lif_emb = batch.lifshitz_embedding
        if lif_emb.dim() == 2:
            # Shared across batches: (N, lif_dim) -> (B*N, lif_dim)
            lif_embed = lif_emb.unsqueeze(0).expand(B, -1, -1).reshape(B * N, -1).float()
        else:
            # Per-batch: (B, N, lif_dim) -> (B*N, lif_dim)
            lif_embed = lif_emb.view(B * N, -1).float()
        
        for i, layer in enumerate(self.graph_fourier_layers):
            x_fourier = layer(x, U, edge_index)
            x_spatial = self.spatial_convs[i](x, edge_index, edge_weight, lif_embed)
            x = self.projection(torch.cat([x_fourier, x_spatial], dim=1))

        x = self.q(x)  # (B*N, 1)
        return x.view(B, N, -1)  # (B, N, 1)
