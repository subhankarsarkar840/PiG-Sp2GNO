import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.data import Data

# Set seeds
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

# -----------------------------
# Graph Fourier Layer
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
        x = self.lin(x)
        return F.normalize(self.propagate(edge_index=edge_index, x=x, edge_weight=edge_weight, lipschitz_embeddings=lipschitz_embeddings), p=2., dim=-1)

    def message(self, x_j, edge_index_i, edge_index_j, edge_weight, lipschitz_embeddings):
        ew_j = self.lin_ew(edge_weight.view(-1, 1))
        gate_input = torch.cat((ew_j, lipschitz_embeddings[edge_index_i], lipschitz_embeddings[edge_index_j]), dim=1)
        gate = self.gate(gate_input)
        return x_j * gate


# -----------------------------
# GraphFNO Model
# -----------------------------
class GraphFNO(nn.Module):
    def __init__(self, num_fourier_layers, width, N, num_freq, device, dataset):
        super(GraphFNO, self).__init__()
        self.width = width
        self.num_nodes = N
        self.no_low_freq = num_freq
        self.device = device
        self.dataset = dataset
        self.p = nn.Linear(4, width)  # assuming 1 original feature + 1 grid pos

        self.graph_fourier_layers = nn.ModuleList([
            GraphFourierLayer(width, width, width, N, num_freq, device)
            for _ in range(num_fourier_layers)
        ])
        self.spatial_convs = nn.ModuleList([
            FrigateConv(width, width)
            for _ in range(num_fourier_layers)
        ])
        self.projection = nn.Linear(2 * width, width)
        self.q = MLP(width, 2, 128)

    def forward(self, batch):
        B, N = batch.x.shape[:2]
        x = batch.x                     # [B, N]
        U = batch.U[:, :, :self.no_low_freq]     # [B, N, K]
        pos = batch.pos                          # [B, N]
        
        
        grid = batch.pos
        x = torch.cat([x, grid], dim=-1).float()  # [B, N, 2]
        x = x.view(B * N, -1)
        # breakpoint()
        x = self.p(x)  # [B*N, width]

        edge_index_all, edge_weight_all = [], []
        for b in range(B):
            ei = batch.edge_index[b] + b * N  # [2, E], shift indices
            edge_index_all.append(ei)
            edge_weight_all.append(batch.edge_weight[b])

        edge_index = torch.cat(edge_index_all, dim=1)       # [2, total_E]
        edge_weight = torch.cat(edge_weight_all, dim=0).float()     # [total_E]

        lif_embed = batch.lifshitz_embedding.view(B * N, -1).float()  # [B*N, d]
        
        for i, layer in enumerate(self.graph_fourier_layers):

            x_fourier = layer(x, U, edge_index)
            x_spatial = self.spatial_convs[i](x, edge_index, edge_weight, lif_embed)
            x = self.projection(torch.cat([x_fourier, x_spatial], dim=1))

        x = self.q(x)  # [B*N, 1]
        return x.view(B, N, -1)
    
    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(torch.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(torch.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)


# -----------------------------
# Test block
# -----------------------------
if __name__ == "__main__":
    class DummyDataset:
        def __init__(self):
            self.dataset_name = 'darcy'
            self.normalized = False
            self.s = 513  # N

    B, N, E = 8, 513, 5160
    num_freq = 32
    lif_dim = 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch = Data(
        x=torch.randn(B, N, 10).to(device)[..., :1],
        U=torch.randn(B, N, num_freq).to(device),
        pos=torch.rand(B, N).to(device),
        edge_index=torch.randint(0, N, (B, 2, E)).to(device),  # FIXED SHAPE
        edge_weight=torch.rand(B, E).to(device),
        edge_dist=torch.rand(B, E).to(device),
        y=torch.randn(B, N, 50).to(device),
        lambdas=torch.randn(B, num_freq).to(device),
        lifshitz_embedding=torch.randn(B, N, lif_dim).to(device)
    )
    assert batch.edge_index.shape == (B, 2, E), f"Expected edge_index shape [B, 2, E], got {batch.edge_index.shape}"


    model = GraphFNO(num_fourier_layers=4, width=64, N=N, num_freq=num_freq, device=device, dataset=DummyDataset()).to(device)
    out = model(batch)
    print("Output shape:", out.shape)  # Expected: [B, N, 1]
