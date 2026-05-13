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
# Encoder for boundary conditions
# -----------------------------
class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder, self).__init__()
        
        self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        
    def forward(self, x_BC, pos):
        # x_BC: (B, num_bc_nodes, 3) - boundary condition values
        # pos: (B, N, 2) - all node positions
        B, N, _ = pos.shape
        
        # Encode boundary condition
        x_bc_enc = x_BC[..., -1]  # (B, num_bc_nodes, 1) -> (B, num_bc_nodes)
        x_bc_enc = self.BC_enc(x_bc_enc)  # (B, mid_channels)
        
        # Expand BC encoding to all nodes
        x_bc_enc = x_bc_enc.unsqueeze(1).expand(-1, N, -1)  # (B, N, mid_channels)
        
        # Encode positions
        pos_enc = self.coor_pde_enc(pos)  # (B, N, mid_channels)
        
        # Concatenate and decode
        x = torch.cat([x_bc_enc, pos_enc], dim=-1)  # (B, N, 2*mid_channels)
        x = self.decoder(x)  # (B, N, out_channels)
        
        return x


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
        x = self.lin(x)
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
        
        # Get the number of BC nodes from dataset
        self.num_bc_nodes = dataset.num_bc_nodes
        
        # Encoder for boundary conditions
        self.encoder = Encoder(self.num_bc_nodes, width, 32)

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
        # batch.x: (B, N, 2) coordinates
        # batch.f_bc: (B, num_bc_nodes, 3) boundary conditions
        # batch.U: (B, N, K) eigenvectors
        # batch.pos: (B, N, 2) positions
        # batch.edge_index: (B, 2, E) edge indices
        # batch.edge_weight: (B, E) edge weights
        # batch.edge_dist: (B, E) edge distances
        # batch.lifshitz_embedding: (B, N, lif_dim) or (N, lif_dim) if shared
        
        B = batch.x.shape[0]
        N = batch.x.shape[1]
        
        x_BC = batch.f_bc  # (B, num_bc_nodes, 3)
        pos = batch.pos  # (B, N, 2)
        U = batch.U[:, :, :self.no_low_freq]  # (B, N, K)
        
        # Encode boundary conditions to all nodes
        x = self.encoder(x_BC, pos)  # (B, N, width)
        x = x.view(B * N, -1)  # (B*N, width)
        
        # Build combined edge index and edge weight for all batches
        edge_index_all, edge_weight_all = [], []
        for b in range(B):
            ei = batch.edge_index[b] + b * N  # Shift indices for batch
            edge_index_all.append(ei)
            edge_weight_all.append(batch.edge_dist[b])

        edge_index = torch.cat(edge_index_all, dim=1)  # (2, total_E)
        edge_weight = torch.cat(edge_weight_all, dim=0).float()  # (total_E,)
        
        # Handle lifshitz embedding - expand if needed
        lif_emb = batch.lifshitz_embedding
        # Convert numpy array to tensor if necessary
        if isinstance(lif_emb, np.ndarray):
            lif_emb = torch.from_numpy(lif_emb).to(self.device)
        elif not isinstance(lif_emb, torch.Tensor):
            lif_emb = torch.tensor(lif_emb, device=self.device)
        else:
            lif_emb = lif_emb.to(self.device)
        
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


# -----------------------------
# Test block
# -----------------------------
if __name__ == "__main__":
    class DummyDataset:
        def __init__(self):
            self.dataset_name = 'darcy_star'
            self.normalized = False
            self.N = 3128
            self.num_bc_nodes = 456

    B, N, E = 4, 3128, 31280
    num_freq = 64
    lif_dim = 16
    num_bc_nodes = 456
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch = Data(
        x=torch.randn(B, N, 2).to(device),
        f_bc=torch.randn(B, num_bc_nodes, 3).to(device),
        U=torch.randn(B, N, num_freq).to(device),
        pos=torch.rand(B, N, 2).to(device),
        edge_index=torch.randint(0, N, (B, 2, E)).to(device),
        edge_weight=torch.rand(B, E).to(device),
        edge_dist=torch.rand(B, E).to(device),
        y=torch.randn(B, N).to(device),
        lambdas=torch.randn(B, num_freq).to(device),
        lifshitz_embedding=torch.randn(N, lif_dim).to(device)  # Shared across batches
    )

    model = GraphFNO(num_fourier_layers=6, width=48, N=N, num_freq=num_freq, device=device, dataset=DummyDataset()).to(device)
    out = model(batch)
    print("Output shape:", out.shape)  # Expected: [B, N, 1]

