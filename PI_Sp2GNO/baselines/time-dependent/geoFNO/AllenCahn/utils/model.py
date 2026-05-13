"""
Data-driven GeoFNO (Fourier Neural Operator) for 2D Allen-Cahn Equation
Benchmark against physics-informed approach

Based on FNO2d architecture from Geo-FNO, adapted for 2D time-dependent problems
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """
    2D Fourier layer. It does FFT, linear transform, and Inverse FFT.
    Uses real and imaginary parts separately for compatibility with optimizer.
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes in x
        self.modes2 = modes2  # Number of Fourier modes in y

        self.scale = (1 / (in_channels * out_channels))
        # Use real and imaginary parts separately
        self.weights1_real = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2))
        self.weights1_imag = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2))
        self.weights2_real = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2))
        self.weights2_imag = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2))

    def compl_mul2d(self, input, weights_real, weights_imag):
        # input: (batch, in_channel, x, y) complex
        # weights: (in_channel, out_channel, x, y) real and imag
        
        input_real = input.real
        input_imag = input.imag
        
        # Real part: ac - bd
        real_part = torch.einsum("bixy,ioxy->boxy", input_real, weights_real) - \
                    torch.einsum("bixy,ioxy->boxy", input_imag, weights_imag)
        
        # Imaginary part: ad + bc
        imag_part = torch.einsum("bixy,ioxy->boxy", input_real, weights_imag) + \
                    torch.einsum("bixy,ioxy->boxy", input_imag, weights_real)
        
        return torch.complex(real_part, imag_part)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute 2D Fourier coefficients
        x_ft = torch.fft.rfft2(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, 
                            dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], 
                            self.weights1_real, self.weights1_imag)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], 
                            self.weights2_real, self.weights2_imag)

        # Return to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class FNO2d(nn.Module):
    """
    2D Fourier Neural Operator for time-dependent 2D problems.
    
    Architecture:
    1. Lift input to desired channel dimension by self.fc0
    2. 4 layers of integral operators u' = (W + K)(u)
       W defined by self.w; K defined by self.conv
    3. Project from channel space to output space by self.fc1 and self.fc2
    
    For autoregressive training on 2D Allen-Cahn:
    - Input: previous time steps [batch, H, W, T_in]
    - Output: next time step [batch, H, W, 1]
    """
    def __init__(self, modes1, modes2, width, T_in, H, W):
        super(FNO2d, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.T_in = T_in
        self.H = H
        self.W = W
        self.padding = 8  # pad domain if input is non-periodic

        # Input channel is T_in (previous time steps) + 2 (for spatial grid x, y)
        self.fc0 = nn.Linear(T_in + 2, self.width)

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
        Forward pass
        
        Args:
            x: Input tensor of shape [batch, H, W, T_in]
               Contains previous T_in time steps
        
        Returns:
            Output tensor of shape [batch, H, W, 1]
               Predicted next time step
        """
        batchsize = x.shape[0]
        
        # Add spatial grid as additional channels
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)  # [batch, H, W, T_in + 2]
        
        # Lift to channel dimension
        x = self.fc0(x)  # [batch, H, W, width]
        x = x.permute(0, 3, 1, 2)  # [batch, width, H, W]

        # Pad for non-periodic boundary
        x = F.pad(x, [0, self.padding, 0, self.padding])

        # Fourier layers with residual connections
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

        # Remove padding
        x = x[..., :-self.padding, :-self.padding]
        x = x.permute(0, 2, 3, 1)  # [batch, H, W, width]

        # Project to output
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)

        return x

    def get_grid(self, shape, device):
        """
        Create spatial grid coordinates
        
        Args:
            shape: [batchsize, H, W, T_in]
            device: torch device
        
        Returns:
            grid: [batchsize, H, W, 2] spatial coordinates
        """
        batchsize, H, W = shape[0], shape[1], shape[2]
        gridx = torch.linspace(0, 1, H, dtype=torch.float, device=device)
        gridy = torch.linspace(0, 1, W, dtype=torch.float, device=device)
        gridx, gridy = torch.meshgrid(gridx, gridy, indexing='ij')
        grid = torch.stack([gridx, gridy], dim=-1)  # [H, W, 2]
        grid = grid.unsqueeze(0).repeat([batchsize, 1, 1, 1])  # [batch, H, W, 2]
        return grid
