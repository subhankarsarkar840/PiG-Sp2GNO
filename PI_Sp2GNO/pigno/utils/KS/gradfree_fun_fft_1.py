import torch
import numpy as np
import matplotlib.pyplot as plt

# Spectral derivative class from previous answer
class spectralGradients1D(torch.nn.Module):
    def __init__(self, x_f_train, device='cpu'):
        super(spectralGradients1D, self).__init__()
        self.device = device
        
        self.x = x_f_train.squeeze(-1).to(device)  # shape: (N,)
        self.N = self.x.shape[0]
        
        L = (self.x[-1] - self.x[0]) + (self.x[1] - self.x[0])
        self.L = L.item() if isinstance(L, torch.Tensor) else L
        
        k = 2 * np.pi * torch.fft.fftfreq(self.N, d=self.L/self.N).to(device)
        self.k = k
        
        self.ik = 1j * k
        self.ik2 = self.ik ** 2
        self.ik3 = self.ik ** 3
        self.ik4 = self.ik ** 4

    def _fft(self, u):
        return torch.fft.fft(u, dim=-1)
    
    def _ifft(self, u_hat):
        return torch.fft.ifft(u_hat, dim=-1).real
    
    def _derivative(self, u, order=1):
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


# === Test and plot ===
device = 'cpu'
N = 60
L = 2 * np.pi

x = torch.linspace(0, L, N + 1)[:-1].view(-1, 1).to(device)  # periodic domain [0, 2pi)

# Define function u = sin(x)
u = torch.sin(x).squeeze(-1)

# Ground truth derivatives for u=sin(x):
# u' = cos(x)
# u'' = -sin(x)
# u''' = -cos(x)
# u'''' = sin(x)

u1_true = torch.cos(x).squeeze(-1)
u2_true = -torch.sin(x).squeeze(-1)
u3_true = -torch.cos(x).squeeze(-1)
u4_true = torch.sin(x).squeeze(-1)

# Compute spectral derivatives
spectral_grad = spectralGradients1D(x, device=device)

u1_spec = spectral_grad.grad1(u)
u2_spec = spectral_grad.grad2(u)
u3_spec = spectral_grad.grad3(u)
u4_spec = spectral_grad.grad4(u)

# Plotting
plt.figure(figsize=(12, 8))

titles = ["1st derivative", "2nd derivative", "3rd derivative", "4th derivative"]
true_derivs = [u1_true, u2_true, u3_true, u4_true]
spec_derivs = [u1_spec, u2_spec, u3_spec, u4_spec]

for i in range(4):
    plt.subplot(2, 2, i+1)
    plt.plot(x.cpu().numpy(), true_derivs[i].cpu().numpy(), 'k-', label='Ground truth')
    plt.plot(x.cpu().numpy(), spec_derivs[i].cpu().numpy(), 'r--', label='Spectral approx')
    plt.title(titles[i])
    plt.xlabel('x')
    plt.ylabel('Derivative value')
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.savefig('spectral_derivatives.png')
plt.show()
