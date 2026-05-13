import torch
import torch.nn as nn
import torch.nn.functional as F




# experiment order : [ Encoder_mid_channels_by_4:32, Encoder:32, Encoder:64, Encoder1:32, Encoder1:64, Encoder1:128, Encoder1:256, Encioder1_linear:256, Encoder1 Non Linear:256, Encoder1 NonLinear:128]
class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder, self).__init__()
        self.bc_geo_enc = nn.Sequential(nn.Linear(3, mid_channels), nn.ReLU(), nn.Linear(mid_channels, 1))
        self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        # self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        
    def forward(self, x, coor):

        # breakpoint()
        # x = x[...,-1]
        x = self.bc_geo_enc(x)
        x = x.flatten()
        x = self.BC_enc(x)

        x = x.repeat(coor.size(1), 1).unsqueeze(0)
        
        coor = self.coor_pde_enc(coor)
        x = torch.cat([x, coor], dim=-1)
        x = self.decoder(x)
        return x
    
class Encoder1(nn.Module): # DIMON style encoder
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder1, self).__init__()
        self.bc_geo_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        # self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        # self.lin = nn.Linear(in_channels, 1)
        # self.lin = nn.Linear(2*mid_channels, mid_channels)
        self.lin = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        
    def forward(self, x, coor, BC_mask):

        # breakpoint()
        num_bc_nodes = x.size(1)
        num_nodes = coor.size(1)
        BC_mask = BC_mask.unsqueeze(-1).float()

        BC_coor = x[...,[0,1]]
        BC_u = x[...,-1]

        BC_coor_enc = self.bc_geo_enc(BC_coor)
        BC_coor_enc = BC_coor_enc* BC_mask
        BC_coor_enc = BC_coor_enc.permute(0, 2, 1)

        # BC_coor_enc = self.lin(BC_coor_enc)
        BC_coor_enc = torch.mean(BC_coor_enc, dim=2, keepdim=True)

        BC_u_enc = self.BC_enc(BC_u).unsqueeze(-1)
        # breakpoint()
        # BC_enc = BC_u_enc*BC_coor_enc
        BC_enc = torch.cat( [BC_u_enc.squeeze(-1),BC_coor_enc.squeeze(-1)], dim = -1)
        # breakpoint()
        BC_enc = self.lin(BC_enc).unsqueeze(-1)

        coor_enc = self.coor_pde_enc(coor)

        # enc = torch.cat([BC_coor_enc.permute(0,2,1).repeat(1, num_nodes, 1),
        #                   coor_enc,
        #                     BC_coor_enc.permute(0,2,1).repeat(1, num_nodes, 1)  ], dim=-1)
        enc = torch.cat([BC_enc.permute(0,2,1).repeat(1, num_nodes, 1),coor_enc], dim=-1)
    
        x = self.decoder(enc)
        return x


class Encoder2(nn.Module): # DIMON style encoder
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder2, self).__init__()
        self.bc_geo_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.BC_enc = nn.Sequential(nn.Linear(3, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        # self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        self.lin = nn.Linear(in_channels, 1)
        
    def forward(self, x, coor, BC_mask, Node_mask):

        # breakpoint()
        num_bc_nodes = x.size(1)
        num_nodes = coor.size(1)
        BC_mask = BC_mask.unsqueeze(-1).float()

        BC_coor = x[...,[0,1]]
        # BC_u = x[...,-1]

        BC_coor_enc = self.bc_geo_enc(BC_coor)
        BC_coor_enc = BC_coor_enc* BC_mask

        # BC_coor_enc = BC_coor_enc.permute(0, 2, 1)

        # BC_coor_enc = self.lin(BC_coor_enc)
        BC_coor_enc = torch.mean(BC_coor_enc, dim=1, keepdim=True)

        BC_u_enc = self.BC_enc(x)
        enc_masked = BC_u_enc * BC_mask    # (B, M, F)

        BC_u_enc = torch.amax(enc_masked, 1, keepdim=True)   

        BC_enc = BC_u_enc*BC_coor_enc

        coor_enc = self.coor_pde_enc(coor)
        coor_enc = coor_enc*Node_mask.unsqueeze(-1).float()
        coor_enc[coor_enc==-0.] = 0.
        # breakpoint()

        # enc = torch.cat([BC_coor_enc.permute(0,2,1).repeat(1, num_nodes, 1),
        #                   coor_enc,
        #                     BC_coor_enc.permute(0,2,1).repeat(1, num_nodes, 1)  ], dim=-1)
        # enc = torch.cat([BC_enc.permute(0,2,1).repeat(1, num_nodes, 1),coor_enc], dim=-1)

        enc = torch.cat([BC_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float(),coor_enc], dim=-1)
        enc[enc==-0.] = 0.
    
        x = self.decoder(enc)
        return x         

class Encoder3(nn.Module): # PI-GANO style encoder
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder3, self).__init__()
        self.bc_geo_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.BC_enc = nn.Sequential(nn.Linear(3, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        # self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))

        self.intermediate_decoder =nn.Linear(2*mid_channels, mid_channels)
        self.lin = nn.Linear(in_channels, 1)
        
    def forward(self, x, coor, BC_mask, Node_mask):

        # breakpoint()
        num_bc_nodes = x.size(1)
        num_nodes = coor.size(1)
        BC_mask = BC_mask.unsqueeze(-1).float()

        BC_coor = x[...,[0,1]]
        # BC_u = x[...,-1]

        BC_coor_enc = self.bc_geo_enc(BC_coor)
        BC_coor_enc = BC_coor_enc* BC_mask
        BC_coor_enc = torch.mean(BC_coor_enc, dim=1, keepdim=True)

        BC_u_enc = self.BC_enc(x)
        enc_masked = BC_u_enc * BC_mask    # (B, M, F)
        BC_u_enc = torch.amax(enc_masked, 1, keepdim=True)   

        # BC_enc = BC_u_enc*BC_coor_enc

        coor_enc = self.coor_pde_enc(coor)
        coor_enc = coor_enc*Node_mask.unsqueeze(-1).float()
        coor_enc[coor_enc==-0.] = 0.


        # enc = torch.cat([BC_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float(),coor_enc], dim=-1)

        enc = torch.cat([BC_coor_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float(),coor_enc], dim=-1)
        # enc[enc==-0.] = 0.

        enc = self.intermediate_decoder(enc)

        enc = F.relu(enc)

        concat = torch.cat([enc, BC_u_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float()], dim=-1)
    
        x = self.decoder(concat)

        return x


class Encoder4(nn.Module): # PI-GANO style encoder
    def __init__(self, in_channels, out_channels, mid_channels):
        super(Encoder4, self).__init__()
        self.bc_geo_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.BC_enc = nn.Sequential(nn.Linear(3, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        # self.BC_enc = nn.Sequential(nn.Linear(in_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.coor_pde_enc = nn.Sequential(nn.Linear(2, mid_channels), nn.ReLU(), nn.Linear(mid_channels, mid_channels))
        self.decoder = nn.Sequential(nn.Linear(2*mid_channels, mid_channels), nn.ReLU(), nn.Linear(mid_channels, out_channels))
        self.decoder1 = nn.Linear(mid_channels, out_channels)

        self.intermediate_decoder =nn.Linear(2*mid_channels, mid_channels)
        self.lin = nn.Linear(in_channels, 1)
        
    def forward(self, x, coor, BC_mask, Node_mask):

        # breakpoint()
        num_bc_nodes = x.size(1)
        num_nodes = coor.size(1)
        BC_mask = BC_mask.unsqueeze(-1).float()

        BC_coor = x[...,[0,1]]
        # BC_u = x[...,-1]

        BC_coor_enc = self.bc_geo_enc(BC_coor)
        BC_coor_enc = BC_coor_enc* BC_mask
        BC_coor_enc = torch.mean(BC_coor_enc, dim=1, keepdim=True)

        BC_u_enc = self.BC_enc(x)
        enc_masked = BC_u_enc * BC_mask    # (B, M, F)
        BC_u_enc = torch.amax(enc_masked, 1, keepdim=True)   

        # BC_enc = BC_u_enc*BC_coor_enc

        coor_enc = self.coor_pde_enc(coor)
        coor_enc = coor_enc*Node_mask.unsqueeze(-1).float()
        # coor_enc[coor_enc==-0.] = 0.


        # enc = torch.cat([BC_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float(),coor_enc], dim=-1)

        # enc = torch.cat([BC_coor_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float(),coor_enc], dim=-1)
        enc = torch.cat([BC_coor_enc.repeat(1, num_nodes, 1),coor_enc], dim=-1)
        # enc[enc==-0.] = 0.

        enc = self.intermediate_decoder(enc)

        enc = F.relu(enc)

        # concat = torch.cat([enc, BC_u_enc.repeat(1, num_nodes, 1)*Node_mask.unsqueeze(-1).float()], dim=-1)
    
        # x = self.decoder(concat)

        x = torch.einsum('ijk,ipk->ijk', enc, BC_u_enc)

        x = self.decoder1(x)

        return x
    
class DG(nn.Module):

    def __init__(self, config):
        super().__init__()

        # branch network
        trunk_layers = [nn.Linear(2, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)
        
    def forward(self, shape_coor, shape_flag):
        '''
        shape_coor: (B, M'', 2)
        shape_flag: (B, M'')

        return u: (B, 1, F)
        '''
        # breakpoint()
        # get the first kernel
        enc = self.branch(shape_coor)    # (B, M, F)
        # breakpoint()
        enc_masked = enc * shape_flag    # (B, M, F)
        Domain_enc = torch.sum(enc_masked, 1, keepdim=True) / torch.sum(shape_flag, 1, keepdim=True)    # (B, 1, F)

        return Domain_enc

class PI_GANO(nn.Module):

    def __init__(self, config):
        super().__init__()

        # define the geometry encoder
        self.DG = DG(config)

        # branch network
        trunk_layers = [nn.Linear(4, 2*config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # parlifting layer
        self.xy_lift1 = nn.Linear(2, config['model']['fc_dim'])
        self.xy_lift2 = nn.Linear(2, config['model']['fc_dim'])

        # trunk network 1
        self.FC1u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u = nn.Linear(2*config['model']['fc_dim'], config['model']['out_dim']//2)
        # self.FC3u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        # self.FC4u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        # self.FC5u = nn.Linear(2*config['model']['fc_dim'], 1)
        self.act = nn.Tanh()

        # trunk network 2
        self.FC1v = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2v = nn.Linear(2*config['model']['fc_dim'], config['model']['out_dim']//2)
        # self.FC3v = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        # self.FC4v = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        # self.FC5v = nn.Linear(2*config['model']['fc_dim'], 1)
    
    def predict_geometry_embedding(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):

        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        return Domain_enc
  
    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)
        shape_coor: (B, M'', 2)

        return u: (B, M)
        '''

        # extract number of points
        B, mD = x_coor.shape

        # forward to get the domain embedding
        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # lift the dimension of coordinate embedding
        xy_local_u = self.xy_lift1(xy)   # (B,M,F)
        xy_local_v = self.xy_lift2(xy)   # (B,M,F)
         
        # breakpoint()
        # combine with global embedding
        xy_global_u = torch.cat((xy_local_u, Domain_enc.repeat(1,mD,1)), -1)    # (B,M,2F)
        xy_global_v = torch.cat((xy_local_v, Domain_enc.repeat(1,mD,1)), -1)    # (B,M,2F)

        # get the kernels
        
        enc = self.branch(par)    # (B, M, F)

        if par_flag.dim() == 2:
            par_flag = par_flag.unsqueeze(-1)

        enc_masked = enc * par_flag#.unsqueeze(-1)    # (B, M, F)

        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # predict u
        u = self.FC1u(xy_global_u)   # (B,M,F)
        u = self.act(u)

        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        # u = self.act(u)
        # u = u * enc
        # u = self.FC3u(u)   # (B,M,F)
        # u = self.act(u)
        # # u = u * enc
        # u = self.FC4u(u)   # (B,M,F)
        # # u = self.act(u)
        # u = torch.mean(u * enc, -1)    # (B, M)

        # predict v
        v = self.FC1v(xy_global_v)   # (B,M,F)
        v = self.act(v)
        v = v * enc
        v = self.FC2v(v)   # (B,M,F)
        # v = self.act(v)
        # v = v * enc
        # v = self.FC3v(v)   # (B,M,F)
        # v = self.act(v)
        # # v = v * enc
        # v = self.FC4v(v)   # (B,M,F)
        # # v = self.act(v)
        # v = torch.mean(v * enc, -1)    # (B, M)
        
        return torch.cat([u, v], dim =-1) , enc