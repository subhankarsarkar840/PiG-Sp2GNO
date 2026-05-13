"""
Data-driven GeoFNO (Fourier Neural Operator) for 1D Kuramoto-Sivashinsky Equation
Benchmark against physics-informed approach

Based on FNO1d architecture from Geo-FNO, adapted for 1D time-dependent problems
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """
    1D Fourier layer. It does FFT, linear transform, and Inverse FFT.
    Uses real and imaginary parts separately for compatibility with optimizer.
    """
    def __init__(self, in_channels, out_channels, modes):
        super(SpectralConv1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes  # Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels * out_channels))
        # Use real and imaginary parts separately
        self.weights1_real = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes))
        self.weights1_imag = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes))
        self.weights2_real = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes))
        self.weights2_imag = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes))

    # Complex multiplication using real and imaginary parts
    def compl_mul1d(self, input, weights_real, weights_imag):
        # input: (batch, in_channel, x) complex
        # weights: (in_channel, out_channel, x) real and imag
        # Compute complex multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        
        input_real = input.real
        input_imag = input.imag
        
        # Real part: ac - bd
        real_part = torch.einsum("bix,iox->box", input_real, weights_real) - \
                    torch.einsum("bix,iox->box", input_imag, weights_imag)
        
        # Imaginary part: ad + bc
        imag_part = torch.einsum("bix,iox->box", input_real, weights_imag) + \
                    torch.einsum("bix,iox->box", input_imag, weights_real)
        
        return torch.complex(real_part, imag_part)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coefficients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1) // 2 + 1, dtype=torch.cfloat,
                             device=x.device)
        out_ft[:, :, :self.modes] = \
            self.compl_mul1d(x_ft[:, :, :self.modes], self.weights1_real, self.weights1_imag)
        out_ft[:, :, -self.modes:] = \
            self.compl_mul1d(x_ft[:, :, -self.modes:], self.weights2_real, self.weights2_imag)

        # Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x


class FNO1d(nn.Module):
    """
    1D Fourier Neural Operator for time-dependent problems.
    
    Architecture:
    1. Lift input to desired channel dimension by self.fc0
    2. 4 layers of integral operators u' = (W + K)(u)
       W defined by self.w; K defined by self.conv
    3. Project from channel space to output space by self.fc1 and self.fc2
    
    For autoregressive training on 1D KS:
    - Input: previous time steps [batch, x, T_in]
    - Output: next time step [batch, x, 1]
    """
    def __init__(self, modes, width, T_in, num_pts):
        super(FNO1d, self).__init__()

        self.modes = modes
        self.width = width
        self.T_in = T_in
        self.num_pts = num_pts
        self.padding = 8  # pad domain if input is non-periodic

        # Input channel is T_in (previous time steps) + 1 (for spatial grid)
        self.fc0 = nn.Linear(T_in + 1, self.width)

        self.conv0 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes)

        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape [batch, num_pts, T_in]
               Contains previous T_in time steps
        
        Returns:
            Output tensor of shape [batch, num_pts, 1]
               Predicted next time step
        """
        batchsize = x.shape[0]
        
        # Add spatial grid as additional channel
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        
        # Lift to channel dimension
        x = self.fc0(x)
        x = x.permute(0, 2, 1)  # [batch, width, num_pts]

        # Pad for non-periodic boundary
        x = F.pad(x, [0, self.padding])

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
        x = x[..., :-self.padding]
        x = x.permute(0, 2, 1)  # [batch, num_pts, width]

        # Project to output
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)

        return x

    def get_grid(self, shape, device):
        """
        Create spatial grid coordinates
        
        Args:
            shape: [batchsize, num_pts, T_in]
            device: torch device
        
        Returns:
            grid: [batchsize, num_pts, 1] spatial coordinates
        """
        batchsize, num_pts = shape[0], shape[1]
        gridx = torch.linspace(0, 1, num_pts, dtype=torch.float, device=device)
        gridx = gridx.reshape(1, num_pts, 1).repeat([batchsize, 1, 1])
        return gridx
