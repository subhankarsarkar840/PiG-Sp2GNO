import torch
import torch.nn as nn

class PI_DCON(nn.Module):
    def __init__(self, config):
        super().__init__()
        # branch network
        trunk_layers = [nn.Linear(3, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # trunk network 1
        self.FC1u = nn.Linear(2, config['model']['fc_dim'])
        self.FC2u = nn.Linear(config['model']['fc_dim'], config['model']['fc_dim'])
        self.FC3u = nn.Linear(config['model']['fc_dim'], config['model']['fc_dim'])
        self.FC4u = nn.Linear(config['model']['fc_dim_branch'], 1)
        self.act = nn.Tanh()

    def forward(self, x_coor, y_coor, par, par_flag):
        print(f"--- Forward Pass ---")
        enc = self.branch(par)
        print(f"Branch output: Mean={enc.mean().item():.6f}, Std={enc.std().item():.6f}, Max={enc.abs().max().item():.6f}")
        
        enc = torch.amax(enc, 1, keepdim=True)
        print(f"Enc (amax): Mean={enc.mean().item():.6f}, Std={enc.std().item():.6f}, Max={enc.abs().max().item():.6f}")

        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        u = self.FC1u(xy)
        u = self.act(u)
        print(f"Layer 1 act: Mean={u.mean().item():.6f}, Std={u.std().item():.6f}")
        
        u = u * enc
        print(f"Layer 1 * enc: Mean={u.mean().item():.6f}, Std={u.std().item():.6f}")
        
        u = self.FC2u(u)
        u = self.act(u)
        print(f"Layer 2 act: Mean={u.mean().item():.6f}, Std={u.std().item():.6f}")
        
        u = u * enc
        print(f"Layer 2 * enc: Mean={u.mean().item():.6f}, Std={u.std().item():.6f}")
        
        u = self.FC3u(u)
        print(f"Layer 3 linear: Mean={u.mean().item():.6f}, Std={u.std().item():.6f}")
        
        final = torch.mean(u * enc, -1)
        print(f"Final output: Mean={final.mean().item():.6f}, Std={final.std().item():.6f}")
        return final

config = {
    'model': {
        "fc_dim_branch": 64,
        "fc_dim": 64,
        "fc_dim_branch": 64,
        "N_layer": 3,
        "n_head": 1
    }
}

torch.manual_seed(0)
model = PI_DCON(config)

B = 4
M = 1000 # Dummy size
par_dim = 3
par = torch.randn(B, M, par_dim) # Random inputs (normalized)
x_coor = torch.rand(B, M)
y_coor = torch.rand(B, M)
par_flag = torch.ones(B, M)

model(x_coor, y_coor, par, par_flag)
