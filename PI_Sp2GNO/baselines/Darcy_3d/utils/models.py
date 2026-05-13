import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

''' ------------------------- FNO2d Model -------------------------- '''

class SpectralConv2d(nn.Module):
    """
    2D Fourier layer. It does FFT, linear transform, and Inverse FFT.
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to multiply, at most floor(N/2) + 1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coefficients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft2(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1, dtype=torch.cfloat,
                             device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # Return to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class FNO2d(nn.Module):
    """
    Fourier Neural Operator for 2D problems.
    
    The overall network contains 4 layers of the Fourier layer:
    1. Lift the input to the desired channel dimension by self.fc0
    2. 4 layers of the integral operators u' = (W + K)(u)
       W defined by self.w; K defined by self.conv
    3. Project from the channel space to the output space by self.fc1 and self.fc2
    
    For Poisson equation:
        input: coefficient field a(x, y) with shape (batchsize, x=s, y=s, c=1)
        output: solution u(x, y) with shape (batchsize, x=s, y=s, c=1)
    """

    def __init__(self, modes1, modes2, width, in_channels=1):
        super(FNO2d, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.padding = 8  # pad the domain if input is non-periodic
        
        # Input channel is in_channels (coefficient field) + 2 (grid coordinates)
        self.fc0 = nn.Linear(in_channels + 2, self.width)

        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.w0 = nn.Conv2d(self.width, self.width, 1)
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)
        self.w3 = nn.Conv2d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        """
        Forward pass of FNO2d.
        
        Args:
            x: Input tensor of shape (B, H, W, C) where C is the number of input channels
               (typically 1 for coefficient field)
        
        Returns:
            Output tensor of shape (B, H, W, 1)
        """
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)

        x = F.pad(x, [0, self.padding, 0, self.padding])

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x[..., :-self.padding, :-self.padding]
        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)


''' ------------------------- baselines -------------------------- '''

# physics-informed DCON

class Vanilla_DeepONet_darcy(nn.Module):
    """
    Flattened DeepONet for Poisson/Darcy problem.
    Takes flattened input (e.g., 65*65 grid values) to the branch network.
    """

    def __init__(self, config, input_dim):
        super().__init__()

        # branch network
        branch_layers = [nn.Linear(input_dim, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            branch_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            branch_layers.append(nn.Tanh())
        branch_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.branch = nn.Sequential(*branch_layers)

        # trunk network
        trunk_layers = [nn.Linear(2, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.trunk = nn.Sequential(*trunk_layers)
        
    def forward(self, x_coor, y_coor, par):
        '''
        model input:
            x_coor (B, M): x-axis coordinates of the collocation points
            y_coor (B, M): y-axis coordinates of the collocation points
            par (B, N, 3): boundary coordinates and the function values, each row is (x,y,u) of one collocation point
                           N is the total number of BC points
        
        model output:
            u (B, M): PDE solution fucntion values over the whole domain
        '''

        # only extract the function values information to represent the PDE parameters
        # breakpoint()
        enc = self.branch(par)   

        # compute the PDE solution prediction
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)
        x = self.trunk(xy)    # (B,M,F)
        u = torch.einsum('bij,bj->bi', x, enc)    

        return u


class DIMON_nonflat(nn.Module):
    """
    Non-flattened DeepONet for Poisson/Darcy problem with variable geometry.
    Uses per-point processing with masked max pooling for variable-length inputs.
    
    - Branch 1: Encodes shape/geometry coordinates (variable length with masking)
    - Branch 2: Encodes parameter values (variable length with masking)  
    - Trunk: Encodes evaluation point coordinates
    """

    def __init__(self, config):
        super().__init__()
        
        fc_dim = config['model'].get('fc_dim', 128)
        N_layer = config['model'].get('N_layer', 3)

        # Branch 1: Shape/geometry encoder (input: x, y coordinates)
        branch1_layers = [nn.Linear(2, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            branch1_layers.append(nn.Linear(fc_dim, fc_dim))
            branch1_layers.append(nn.GELU())
            # branch1_layers.append(nn.Tanh())
        branch1_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch1 = nn.Sequential(*branch1_layers)

        # Branch 2: Parameter encoder (input: x, y, u for Poisson/Darcy)
        branch2_layers = [nn.Linear(3, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            branch2_layers.append(nn.Linear(fc_dim, fc_dim))
            branch2_layers.append(nn.GELU())
            # branch2_layers.append(nn.Tanh())

        branch2_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch2 = nn.Sequential(*branch2_layers)

        # Trunk network (input: x, y evaluation coordinates)
        trunk_layers = [nn.Linear(2, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(fc_dim, fc_dim))
            trunk_layers.append(nn.GELU())
            #trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(fc_dim, fc_dim))
        self.trunk = nn.Sequential(*trunk_layers)

    def masked_max_pool(self, x, mask):
        """
        Masked max pooling over sequence dimension.
        
        Args:
            x: (B, N, D) - feature tensor
            mask: (B, N) - binary mask (1 for valid, 0 for padded)
            
        Returns:
            pooled: (B, D) - max pooled features over valid positions
        """
        mask_expanded = mask.unsqueeze(-1)  # (B, N, 1)
        x_masked = x.clone()
        x_masked[mask_expanded.expand_as(x) == 0] = -1e9
        pooled, _ = torch.max(x_masked, dim=1)  # (B, D)
        return pooled
        
    def forward(self, x_coor, y_coor, par, par_flag=None, shape_coor=None, shape_flag=None):
        '''
        model input:
            x_coor (B, M): x-axis coordinates of the evaluation points
            y_coor (B, M): y-axis coordinates of the evaluation points
            par (B, M', 3): boundary parameters (x, y, u) - padded
            par_flag (B, M'): mask for valid parameter points
            shape_coor (B, M'', 2): shape coordinates - padded (optional, uses par[:,:,:2] if None)
            shape_flag (B, M''): mask for valid shape points (optional, uses par_flag if None)
        
        model output:
            u (B, M): PDE solution function values over the whole domain
        '''
        # Handle optional arguments for backward compatibility
        if shape_coor is None:
            shape_coor = par[:, :, :2]  # Use par coordinates as shape
        if shape_flag is None:
            shape_flag = par_flag if par_flag is not None else torch.ones(par.shape[0], par.shape[1], device=par.device)
        if par_flag is None:
            par_flag = torch.ones(par.shape[0], par.shape[1], device=par.device)

        # Branch 1: Process shape coordinates
        y_br1 = self.branch1(shape_coor)  # (B, M', fc_dim)
        y_br1_pooled = self.masked_max_pool(y_br1, shape_flag)  # (B, fc_dim)

        # Branch 2: Process parameters
        y_br2 = self.branch2(par)  # (B, M'', fc_dim)
        y_br2_pooled = self.masked_max_pool(y_br2, par_flag)  # (B, fc_dim)

        # Combine branch outputs via element-wise multiplication
        y_br = y_br1_pooled * y_br2_pooled  # (B, fc_dim)

        # Trunk network processes evaluation points
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)  # (B, M, 2)
        y_tr = self.trunk(xy)  # (B, M, fc_dim)

        # Combine branch and trunk via inner product
        u = torch.einsum("bz,bmz->bm", y_br, y_tr)  # (B, M)

        return u


class DeepONet_nonflat(nn.Module):
    """
    DIMON (DeepONet with Masked pooling) for Poisson problem.
    Non-flattened version with per-point processing and masked aggregation.
    Similar to DeepONet_nonflat but with a single branch for parameters.
    """

    def __init__(self, config):
        super().__init__()
        
        fc_dim = config['model'].get('fc_dim', 128)
        N_layer = config['model'].get('N_layer', 3)

        # Branch network: Parameter encoder (input: x, y, u for Poisson)
        branch_layers = [nn.Linear(3, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            branch_layers.append(nn.Linear(fc_dim, fc_dim))
            branch_layers.append(nn.Tanh())
        branch_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch = nn.Sequential(*branch_layers)

        # Trunk network (input: x, y evaluation coordinates)
        trunk_layers = [nn.Linear(2, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(fc_dim, fc_dim))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(fc_dim, fc_dim))
        self.trunk = nn.Sequential(*trunk_layers)

    def masked_max_pool(self, x, mask):
        """Masked max pooling over sequence dimension."""
        mask_expanded = mask.unsqueeze(-1)
        x_masked = x.clone()
        x_masked[mask_expanded.expand_as(x) == 0] = -1e9
        pooled, _ = torch.max(x_masked, dim=1)
        return pooled
        
    def forward(self, x_coor, y_coor, par, par_flag=None, shape_coor=None, shape_flag=None):
        '''
        model input:
            x_coor (B, M): x-axis coordinates of the evaluation points
            y_coor (B, M): y-axis coordinates of the evaluation points
            par (B, M', 3): boundary parameters (x, y, u) - padded
            par_flag (B, M'): mask for valid parameter points
            shape_coor, shape_flag: ignored (for interface compatibility)
        
        model output:
            u (B, M): PDE solution function values over the whole domain
        '''
        if par_flag is None:
            par_flag = torch.ones(par.shape[0], par.shape[1], device=par.device)

        # Branch: Process parameters with masked max pooling
        enc = self.branch(par)  # (B, M', fc_dim)
        enc_pooled = self.masked_max_pool(enc, par_flag)  # (B, fc_dim)

        # Trunk network processes evaluation points
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)  # (B, M, 2)
        y_tr = self.trunk(xy)  # (B, M, fc_dim)

        # Combine branch and trunk via inner product
        u = torch.einsum("bz,bmz->bm", enc_pooled, y_tr)  # (B, M)

        return u
    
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

        
    def forward(self, x_coor, y_coor, par, par_flag, shape_coor = None, shape_flag= None):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''
        # breakpoint()
        # get the first kernel
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc #* par_flag.unsqueeze(-1)    # (B, M, F)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # predict u
        u = self.FC1u(xy)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)

        return u

# physics-informed pointNet
class PI_PN(nn.Module):

    def __init__(self, config):
        super().__init__()

        # encoder network
        trunk_layers = [nn.Linear(3, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.encoder = nn.Sequential(*trunk_layers)

        # decoder network
        trunk_layers = [nn.Linear(2 * config['model']['fc_dim'], config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], 1))
        self.decoder = nn.Sequential(*trunk_layers)
        
    def forward(self, x_coor, y_coor, par, par_flag):
        '''
        par: (B, M)
        x_coor: (B, M)
        y_coor: (B, M)

        return u: (B, M)
        '''

        # get the hidden embeddings
        xyf = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1), par.unsqueeze(-1)), -1)
        enc = self.encoder(xyf)    # (B, M, F)

        # global feature embeddings
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        F_G = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)
        enc = torch.cat((enc, F_G.repeat(1,enc.shape[1],1)), -1)    # (B, M, 2F)

        # decode
        pred = self.decoder(enc)    # (B, M, 1)
        u = pred.squeeze(-1)    # (B, M)

        return u

# physics-informed pointNet for fixed PDE parameters
class PI_PN_only_geo(nn.Module):

    def __init__(self, config):
        super().__init__()

        # encoder network
        trunk_layers = [nn.Linear(2, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.encoder = nn.Sequential(*trunk_layers)

        # decoder network
        trunk_layers = [nn.Linear(2 * config['model']['fc_dim'], config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], 1))
        self.decoder = nn.Sequential(*trunk_layers)
        
    def forward(self, x_coor, y_coor, par, par_flag):
        '''
        par: (B, M)
        x_coor: (B, M)
        y_coor: (B, M)

        return u: (B, M)
        '''

        # get the hidden embeddings
        xyf = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)
        enc = self.encoder(xyf)    # (B, M, F)

        # global feature embeddings
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        F_G = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)
        enc = torch.cat((enc, F_G.repeat(1,enc.shape[1],1)), -1)    # (B, M, 2F)

        # decode
        pred = self.decoder(enc)    # (B, M, 1)
        u = pred.squeeze(-1)    # (B, M)

        return u

''' ------------------------- PI-GANO -------------------------- '''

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
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''
        # get the first kernel
        enc = self.branch(shape_coor)    # (B, M, F)
        enc_masked = enc * shape_flag.unsqueeze(-1)    # (B, M, F)
        Domain_enc = torch.sum(enc_masked, 1, keepdim=True) / torch.sum(shape_flag.unsqueeze(-1), 1, keepdim=True)    # (B, 1, F)

        return Domain_enc

class PI_GANO(nn.Module):

    def __init__(self, config):
        super().__init__()

        # define the geometry encoder
        self.DG = DG(config)

        # branch network
        trunk_layers = [nn.Linear(3, 2*config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # trunk network 1
        self.xy_lift = nn.Linear(2, config['model']['fc_dim'])
        self.FC1u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4u = nn.Linear(2*config['model']['fc_dim'], 1)
        self.act = nn.Tanh()
        
    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''
        # extract number of points
        B, mD = x_coor.shape

        # forward to get the domain embedding
        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # lift the dimension of coordinate embedding
        xy_local = self.xy_lift(xy)   # (B,M,F)

        # combine with global embedding
        xy_global = torch.cat((xy_local, Domain_enc.repeat(1,mD,1)), -1)    # (B,M,2F)

        # get the kernels
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # predict u
        u = self.FC1u(xy_global)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)
        
        return u

''' ------------------------- study of geometry embedding -------------------------- '''

class DG_other_embedding(nn.Module):

    def __init__(self, config):
        super().__init__()

        # branch network
        trunk_layers = [nn.Linear(2, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], 2 * config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)
        
    def forward(self, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''

        # get the first kernel
        enc = self.branch(shape_coor)    # (B, M, F)
        enc_masked = enc * shape_flag.unsqueeze(-1)    # (B, M, F)
        Domain_enc = torch.sum(enc_masked, 1, keepdim=True) / torch.sum(shape_flag.unsqueeze(-1), 1, keepdim=True)    # (B, 1, F)

        return Domain_enc

# Use addition as feature coupling
class PI_GANO_add(nn.Module):

    def __init__(self, config):
        super().__init__()

        
        self.DG = DG_other_embedding(config)

        # branch network
        trunk_layers = [nn.Linear(3, 2*config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # trunk network 1
        self.xy_lift = nn.Linear(2, 2*config['model']['fc_dim'])
        self.FC1u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4u = nn.Linear(2*config['model']['fc_dim'], 1)
        self.act = nn.Tanh()
        
    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''

        # extract number of points
        B, mD = x_coor.shape

        # forward to get the domain embedding
        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # lift the dimension of coordinate embedding
        xy_local = self.xy_lift(xy)   # (B,M,F)

        # combine with global embedding
        xy_global = xy_local + Domain_enc.repeat(1,mD,1)    # (B,M,2F)

        # get the kernels
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # predict u
        u = self.FC1u(xy_global)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)
        
        return u

# Use elementwise multiplication as feature coupling
class PI_GANO_mul(nn.Module):

    def __init__(self, config):
        super().__init__()

        
        self.DG = DG_other_embedding(config)

        # branch network
        trunk_layers = [nn.Linear(3, 2*config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # trunk network 1
        self.xy_lift = nn.Linear(2, 2*config['model']['fc_dim'])
        self.FC1u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4u = nn.Linear(2*config['model']['fc_dim'], 1)
        self.act = nn.Tanh()
        
    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''

        # extract number of points
        B, mD = x_coor.shape

        # forward to get the domain embedding
        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # lift the dimension of coordinate embedding
        xy_local = self.xy_lift(xy)   # (B,M,F)

        # combine with global embedding
        xy_global = xy_local * Domain_enc.repeat(1,mD,1)    # (B,M,2F)

        # get the kernels
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # predict u
        u = self.FC1u(xy_global)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)
        
        return u

''' ------------------------- boundary embedding -------------------------- '''

# use high-level feature parameters to represent domain geometry
class PI_GANO_geo(nn.Module):

    def __init__(self, config, geo_feature_dim):
        super().__init__()

        
        # branch network
        trunk_layers = [nn.Linear(geo_feature_dim, config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(config['model']['fc_dim'], config['model']['fc_dim']))
        self.geo_encoder = nn.Sequential(*trunk_layers)

        # branch network
        trunk_layers = [nn.Linear(3, 2*config['model']['fc_dim']), nn.Tanh()]
        for _ in range(config['model']['N_layer'] - 1):
            trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim']))
        self.branch = nn.Sequential(*trunk_layers)

        # trunk network 1
        self.xy_lift = nn.Linear(2, config['model']['fc_dim'])
        self.FC1u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC2u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC3u = nn.Linear(2*config['model']['fc_dim'], 2*config['model']['fc_dim'])
        self.FC4u = nn.Linear(2*config['model']['fc_dim'], 1)
        self.act = nn.Tanh()
        
    def forward(self, x_coor, y_coor, par, par_flag, geo_feature):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''

        # extract number of points
        B, mD = x_coor.shape

        # forward to get the domain embedding
        Domain_enc = self.geo_encoder(geo_feature).unsqueeze(1)    # (B,1,F)

        # concat coors
        xy = torch.cat((x_coor.unsqueeze(-1), y_coor.unsqueeze(-1)), -1)

        # lift the dimension of coordinate embedding
        xy_local = self.xy_lift(xy)   # (B,M,F)

        # combine with global embedding
        xy_global = torch.cat((xy_local, Domain_enc.repeat(1,mD,1)), -1)    # (B,M,2F)

        # get the kernels
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc * par_flag.unsqueeze(-1)    # (B, M, F)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # predict u
        u = self.FC1u(xy_global)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)
        
        return u

''' ------------------------- 3D Models for Darcy 3D -------------------------- '''

class ModifiedMLP(nn.Module):
    """Modified MLP with gating mechanism for PI-DeepONet."""

    def __init__(self, layers, activation='tanh'):
        super().__init__()
        self.activation_fn = torch.relu if activation == 'relu' else torch.tanh

        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])

        self.hidden_layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.hidden_layers.append(nn.Linear(layers[i], layers[i + 1]))

        self._reset_parameters()

    def _reset_parameters(self):
        for layer in [self.U1, self.U2] + list(self.hidden_layers):
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        U = self.activation_fn(self.U1(x))
        V = self.activation_fn(self.U2(x))

        for layer in self.hidden_layers[:-1]:
            outputs = self.activation_fn(layer(x))
            x = outputs * U + (1.0 - outputs) * V

        return self.hidden_layers[-1](x)


class PIDeepONet_3d(nn.Module):
    """
    Physics-informed DeepONet for 3D Darcy equation.
    
    Branch network: encodes permeability field (sensors)
    Trunk network: encodes spatial coordinates (x, y, z)
    """

    def __init__(self, config):
        super().__init__()
        
        branch_layers = config['model'].get('branch_layers', [500, 100, 100, 100, 100])
        trunk_layers = config['model'].get('trunk_layers', [3, 100, 100, 100, 100])
        activation = config['model'].get('activation', 'tanh')
        
        self.branch_net = ModifiedMLP(branch_layers, activation)
        self.trunk_net = ModifiedMLP(trunk_layers, activation)
        
        self.n_sensors = branch_layers[0]

    def forward(self, k_sensors, x_coor, y_coor, z_coor):
        """
        Args:
            k_sensors: (B, n_sensors) permeability values at sensor locations
            x_coor: (B, N) x-coordinates of evaluation points
            y_coor: (B, N) y-coordinates of evaluation points
            z_coor: (B, N) z-coordinates of evaluation points
            
        Returns:
            u: (B, N) predicted pressure field
        """
        B, N = x_coor.shape
        
        # Branch network: (B, n_sensors) -> (B, hidden_dim)
        branch_out = self.branch_net(k_sensors)  # (B, hidden_dim)
        
        # Trunk network: (B*N, 3) -> (B*N, hidden_dim)
        # Normalize coordinates to [0, 1]
        x_norm = x_coor / 100.0  # Assuming domain [0, 100]
        y_norm = y_coor / 100.0
        z_norm = z_coor / 20.0   # Assuming domain [0, 20]
        
        xyz = torch.stack([x_norm, y_norm, z_norm], dim=-1)  # (B, N, 3)
        xyz_flat = xyz.view(B * N, 3)  # (B*N, 3)
        
        trunk_out = self.trunk_net(xyz_flat)  # (B*N, hidden_dim)
        trunk_out = trunk_out.view(B, N, -1)  # (B, N, hidden_dim)
        
        # Combine: inner product
        branch_out_expanded = branch_out.unsqueeze(1)  # (B, 1, hidden_dim)
        u = torch.sum(branch_out_expanded * trunk_out, dim=-1)  # (B, N)
        
        return u


class SpectralConv3d(nn.Module):
    """
    3D Fourier layer. It does FFT, linear transform, and Inverse FFT.
    """
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to multiply along x
        self.modes2 = modes2  # Number of Fourier modes to multiply along y
        self.modes3 = modes3  # Number of Fourier modes to multiply along z

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x,y,z ), (in_channel, out_channel, x,y,z) -> (batch, out_channel, x,y,z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coefficients
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1) // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        # Return to physical space
        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x


class FNO3d(nn.Module):
    """
    Fourier Neural Operator for 3D Darcy flow problems.
    
    The overall network contains 4 layers of the Fourier layer:
    1. Lift the input to the desired channel dimension by self.fc0
    2. 4 layers of the integral operators u' = (W + K)(u)
       W defined by self.w; K defined by self.conv
    3. Project from the channel space to the output space by self.fc1 and self.fc2
    
    For 3D Darcy equation:
        input: permeability field k(x, y, z) with shape (batchsize, x, y, z, c=1)
        output: pressure u(x, y, z) with shape (batchsize, x, y, z, c=1)
    """

    def __init__(self, modes1, modes2, modes3, width, in_channels=1):
        super(FNO3d, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.padding = 4  # pad the domain if input is non-periodic
        
        # Input channel is in_channels (permeability field) + 3 (grid coordinates)
        self.fc0 = nn.Linear(in_channels + 3, self.width)

        self.conv0 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv1 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv2 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        self.conv3 = SpectralConv3d(self.width, self.width, self.modes1, self.modes2, self.modes3)
        
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        """
        Forward pass of FNO3d.
        
        Args:
            x: Input tensor of shape (B, X, Y, Z, C) where C is the number of input channels
               (typically 1 for permeability field)
        
        Returns:
            Output tensor of shape (B, X, Y, Z, 1)
        """
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 4, 1, 2, 3)  # (B, C, X, Y, Z)

        x = F.pad(x, [0, self.padding, 0, self.padding, 0, self.padding])

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x[..., :-self.padding, :-self.padding, :-self.padding]
        x = x.permute(0, 2, 3, 4, 1)  # (B, X, Y, Z, C)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)


class DIMON_3d(nn.Module):
    """
    DIMON for 3D Darcy problem.
    Non-flattened version with per-point processing and masked aggregation.
    """

    def __init__(self, config):
        super().__init__()
        
        fc_dim = config['model'].get('fc_dim', 128)
        N_layer = config['model'].get('N_layer', 3)

        # Branch network: Parameter encoder (input: x, y, z, k for 3D Darcy)
        branch_layers = [nn.Linear(4, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            branch_layers.append(nn.Linear(fc_dim, fc_dim))
            branch_layers.append(nn.Tanh())
        branch_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch = nn.Sequential(*branch_layers)

        # Trunk network (input: x, y, z evaluation coordinates)
        trunk_layers = [nn.Linear(3, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(fc_dim, fc_dim))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(fc_dim, fc_dim))
        self.trunk = nn.Sequential(*trunk_layers)

    def masked_max_pool(self, x, mask):
        """Masked max pooling over sequence dimension."""
        mask_expanded = mask.unsqueeze(-1)
        x_masked = x.clone()
        x_masked[mask_expanded.expand_as(x) == 0] = -1e9
        pooled, _ = torch.max(x_masked, dim=1)
        return pooled
        
    def forward(self, x_coor, y_coor, z_coor, par, par_flag=None):
        '''
        model input:
            x_coor (B, M): x-axis coordinates of the evaluation points
            y_coor (B, M): y-axis coordinates of the evaluation points
            z_coor (B, M): z-axis coordinates of the evaluation points
            par (B, M', 4): boundary parameters (x, y, z, k) - padded
            par_flag (B, M'): mask for valid parameter points
        
        model output:
            u (B, M): PDE solution function values over the whole domain
        '''
        if par_flag is None:
            par_flag = torch.ones(par.shape[0], par.shape[1], device=par.device)

        # Branch: Process parameters with masked max pooling
        enc = self.branch(par)  # (B, M', fc_dim)
        enc_pooled = self.masked_max_pool(enc, par_flag)  # (B, fc_dim)

        # Trunk network processes evaluation points
        xyz = torch.stack([x_coor, y_coor, z_coor], dim=-1)  # (B, M, 3)
        y_tr = self.trunk(xyz)  # (B, M, fc_dim)

        # Combine branch and trunk via inner product
        u = torch.einsum("bz,bmz->bm", enc_pooled, y_tr)  # (B, M)

        return u


class PI_DCON_3d(nn.Module):
    """
    PI-DCON for 3D Darcy problem.
    """

    def __init__(self, config):
        super().__init__()

        fc_dim = config['model']['fc_dim']
        fc_dim_branch = config['model'].get('fc_dim_branch', fc_dim)
        N_layer = config['model']['N_layer']

        # Branch network (input: x, y, z, k)
        trunk_layers = [nn.Linear(4, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(fc_dim, fc_dim))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch = nn.Sequential(*trunk_layers)

        # Trunk network (input: x, y, z coordinates)
        self.FC1u = nn.Linear(3, fc_dim)
        self.FC2u = nn.Linear(fc_dim, fc_dim)
        self.FC3u = nn.Linear(fc_dim, fc_dim)
        self.FC4u = nn.Linear(fc_dim_branch, 1)
        self.act = nn.Tanh()

        
    def forward(self, x_coor, y_coor, z_coor, par, par_flag, shape_coor=None, shape_flag=None):
        '''
        par: (B, M', 4) - x, y, z, k
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''
        # Get the branch encoding
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc  # * par_flag.unsqueeze(-1)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # Concat coordinates
        xyz = torch.stack([x_coor, y_coor, z_coor], dim=-1)

        # Predict u
        u = self.FC1u(xyz)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)

        return u


class DG_3d(nn.Module):
    """
    Geometry encoder for 3D domains.
    """

    def __init__(self, config):
        super().__init__()

        fc_dim = config['model']['fc_dim']
        N_layer = config['model']['N_layer']

        # Branch network (input: x, y, z coordinates)
        trunk_layers = [nn.Linear(3, fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(fc_dim, fc_dim))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(fc_dim, fc_dim))
        self.branch = nn.Sequential(*trunk_layers)
        
    def forward(self, shape_coor, shape_flag):
        '''
        shape_coor: (B, M', 3) - x, y, z coordinates
        shape_flag: (B, M')
        '''
        enc = self.branch(shape_coor)    # (B, M, F)
        enc_masked = enc * shape_flag.unsqueeze(-1)
        Domain_enc = torch.sum(enc_masked, 1, keepdim=True) / torch.sum(shape_flag.unsqueeze(-1), 1, keepdim=True)

        return Domain_enc


class PI_GANO_3d(nn.Module):
    """
    PI-GANO for 3D Darcy problem.
    """

    def __init__(self, config):
        super().__init__()

        fc_dim = config['model']['fc_dim']
        N_layer = config['model']['N_layer']

        # Define the geometry encoder
        self.DG = DG_3d(config)

        # Branch network (input: x, y, z, k)
        trunk_layers = [nn.Linear(4, 2*fc_dim), nn.Tanh()]
        for _ in range(N_layer - 1):
            trunk_layers.append(nn.Linear(2*fc_dim, 2*fc_dim))
            trunk_layers.append(nn.Tanh())
        trunk_layers.append(nn.Linear(2*fc_dim, 2*fc_dim))
        self.branch = nn.Sequential(*trunk_layers)

        # Trunk network
        self.xyz_lift = nn.Linear(3, fc_dim)
        self.FC1u = nn.Linear(2*fc_dim, 2*fc_dim)
        self.FC2u = nn.Linear(2*fc_dim, 2*fc_dim)
        self.FC3u = nn.Linear(2*fc_dim, 2*fc_dim)
        self.FC4u = nn.Linear(2*fc_dim, 1)
        self.act = nn.Tanh()
        
    def forward(self, x_coor, y_coor, z_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 4) - x, y, z, k
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)
        shape_coor: (B, M'', 3)
        shape_flag: (B, M'')

        return u: (B, M)
        '''
        # Extract number of points
        B, mD = x_coor.shape

        # Forward to get the domain embedding
        Domain_enc = self.DG(shape_coor, shape_flag)    # (B,1,F)

        # Concat coordinates
        xyz = torch.stack([x_coor, y_coor, z_coor], dim=-1)

        # Lift the dimension of coordinate embedding
        xyz_local = self.xyz_lift(xyz)   # (B,M,F)

        # Combine with global embedding
        xyz_global = torch.cat((xyz_local, Domain_enc.repeat(1, mD, 1)), -1)    # (B,M,2F)

        # Get the kernels
        enc = self.branch(par)    # (B, M, F)
        enc_masked = enc * par_flag.unsqueeze(-1)
        enc = torch.amax(enc_masked, 1, keepdim=True)    # (B, 1, F)

        # Predict u
        u = self.FC1u(xyz_global)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC2u(u)   # (B,M,F)
        u = self.act(u)
        u = u * enc
        u = self.FC3u(u)   # (B,M,F)
        u = torch.mean(u * enc, -1)    # (B, M)
        
        return u


''' ------------------------- New model -------------------------- '''

class New_model_darcy(nn.Module):

    def __init__(self, config):
        super().__init__()

    def forward(self, x_coor, y_coor, par, par_flag, shape_coor, shape_flag):
        '''
        par: (B, M', 3)
        par_flag: (B, M')
        x_coor: (B, M)
        y_coor: (B, M)
        z_coor: (B, M)

        return u: (B, M)
        '''
        
        return None