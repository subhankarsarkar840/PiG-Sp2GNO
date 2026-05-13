import torch
import torch.nn as nn
import numpy as np

class spectralGradients1D(nn.Module):
    def __init__(self, x_f_train, device='cpu'):
        super(spectralGradients1D, self).__init__()
        self.device = device
        
        # Assume x_f_train shape: (N, 1)
        self.x = x_f_train.squeeze(-1).to(device)  # shape: (N,)
        self.N = self.x.shape[0]
        
        # Domain length (assuming periodic)
        L = (self.x[-1] - self.x[0]) + (self.x[1] - self.x[0])
        self.L = L.item() if isinstance(L, torch.Tensor) else L
        
        # Wave numbers k: shape (N,)
        k = 2 * np.pi * torch.fft.fftfreq(self.N, d=self.L/self.N).to(device)
        self.k = k
        
        # Precompute powers of (i*k) for derivatives
        self.ik = 1j * k  # complex
        self.ik2 = self.ik ** 2
        self.ik3 = self.ik ** 3
        self.ik4 = self.ik ** 4

    def _fft(self, u):
        # u shape: (batch, N) or (N,)
        return torch.fft.fft(u, dim=-1)
    
    def _ifft(self, u_hat):
        return torch.fft.ifft(u_hat, dim=-1).real
    
    def _derivative(self, u, order=1):
        """
        Compute spectral derivative of order `order` on input u.
        u shape: (batch, N) or (N,)
        Returns real-valued derivative of same shape.
        """
        u_hat = self._fft(u)
        
        if order == 1:
            deriv_hat = self.ik * u_hat
        elif order == 2:
            deriv_hat = self.ik2 * u_hat
        elif order == 3:
            deriv_hat = self.ik3 * u_hat
        elif order == 4:
            deriv_hat = self.ik4 * u_hat
        else:
            raise ValueError("Order must be 1, 2, 3, or 4.")
        
        deriv = self._ifft(deriv_hat)
        return deriv
    
    def grad1(self, u):
        return self._derivative(u, order=1)
    
    def grad2(self, u):
        return self._derivative(u, order=2)
    
    def grad3(self, u):
        return self._derivative(u, order=3)
    
    def grad4(self, u):
        return self._derivative(u, order=4)

class gradientfreeSpectral(nn.Module):
    def __init__(self, x_f_train, nu=1.0, device='cpu'):
        super(gradientfreeSpectral, self).__init__()
        self.loss_function = nn.MSELoss(reduction='mean')
        self.nu = nu
        self.device = device
        
        self.spectral_grad = spectralGradients1D(x_f_train, device=device)
        
    def loss_PDE(self, u_t, u_t1, x_f_train, dt=0.1):
        """
        Physics loss using Crank-Nicolson scheme.
        u_t, u_t1 shape: (batch, N, 1) or (N, 1)
        """
        # Remove trailing dims for FFT
        u_t = u_t.squeeze(-1) if u_t.dim() == 3 else u_t
        u_t1 = u_t1.squeeze(-1) if u_t1.dim() == 3 else u_t1
        
        # Compute nonlinear and linear terms spectral derivatives
        L_ut = 0.5 * self.spectral_grad.grad1(u_t**2) + self.spectral_grad.grad2(u_t) + self.nu * self.spectral_grad.grad4(u_t)
        L_ut1 = 0.5 * self.spectral_grad.grad1(u_t1**2) + self.spectral_grad.grad2(u_t1) + self.nu * self.spectral_grad.grad4(u_t1)
        
        f = (u_t1 - u_t) - 0.5 * dt * (L_ut + L_ut1)
        f_hat = torch.zeros_like(f)
        
        loss_f = self.loss_function(f, f_hat)
        return loss_f

    def loss_IC(self, u_pred_ic, u_true_ic):
        return self.loss_function(u_pred_ic, u_true_ic)

    def loss(self, u_pred_ic, u_true_ic, u_t, u_t1, x_f_train, lambda_ic=500.0, lambda_pde=1.0):
        loss_ic = self.loss_IC(u_pred_ic, u_true_ic)
        loss_f = self.loss_PDE(u_t, u_t1, x_f_train)
        total_loss = (lambda_pde * loss_f) + (lambda_ic * loss_ic)
        return total_loss, loss_ic, loss_f


# =========================
# Example usage snippet
# =========================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_points = 990
    L = 22 * torch.pi
    x_f_train = torch.linspace(-L/2, L/2, num_points + 1, device=device)[:-1].view(-1, 1)

    model = gradientfreeSpectral(x_f_train, nu=1.0, device=device)
    print(f"Using device: {device}")

    true_ic = torch.cos(x_f_train).squeeze(-1)
    pred_ic = 0.5 * torch.cos(x_f_train).squeeze(-1)
    u_t = torch.zeros_like(true_ic)
    u_t1 = torch.zeros_like(true_ic)

    loss_total, loss_ic, loss_pde = model.loss(pred_ic, true_ic, u_t, u_t1, x_f_train)
    print(f"Total loss: {loss_total.item():.6f}")
    print(f"IC loss: {loss_ic.item():.6f}")
    print(f"PDE loss: {loss_pde.item():.6f}")
