"""
Physics-Informed DeepONet for 1D Burgers Equation
Adapted from JAX version to PyTorch to benchmark against πG-Sp²GNO on Burgers1D dataset
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
import matplotlib.pyplot as plt
from timeit import default_timer
import scipy.io
import logging
import math

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, "../pigno"))
sys.path.append(parent_dir)

from utils.utilities3 import *
from utils.Burgers1D_time_varring.burgerLoader import BurgerLoader
from utils.logging_utils import create_log_folder, setup_logging
from utils.Burgers1D_time_varring.post import plotPred_1
from types import SimpleNamespace

# ==================== MLP Architecture ====================
class MLP(nn.Module):
    """Vanilla MLP with configurable activation"""
    def __init__(self, layers, activation='relu'):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.activation = torch.relu if activation == 'relu' else torch.tanh
        
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i + 1]))
            nn.init.xavier_uniform_(self.layers[-1].weight)
            
    def forward(self, x):
        if not isinstance(self.layers, nn.ModuleList):
            layers = self.layers
        else:
            layers = list(self.layers)

        for layer in layers[:-1]:
            x = self.activation(layer(x))
        x = layers[-1](x)
        return x


class ModifiedMLP(nn.Module):
    """Modified MLP with gating mechanism (from JAX version)

    The JAX version structure:
    - U1, U2: layers[0] -> layers[1] (gating branches)
    - params: list of (layers[i], layers[i+1]) for i in 0..len-2

    Forward pass:
    - U = activation(x @ U1 + b1)
    - V = activation(x @ U2 + b2)
    - For each hidden layer: outputs = activation(x @ W + b), x = outputs * U + (1-outputs) * V
    - Final: outputs = x @ W_final + b_final
    """
    def __init__(self, layers, activation='tanh', seed=0):
        super(ModifiedMLP, self).__init__()
        self.activation_fn = torch.relu if activation == 'relu' else torch.tanh

        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])

        self.hidden_layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.hidden_layers.append(nn.Linear(layers[i], layers[i + 1]))

        self._reset_parameters(seed)

    def _xavier_normal(self, layer, generator):
        fan_in = layer.in_features
        fan_out = layer.out_features
        std = math.sqrt(2.0 / (fan_in + fan_out))
        with torch.no_grad():
            layer.weight.normal_(0.0, std, generator=generator)
            if layer.bias is not None:
                layer.bias.zero_()

    def _reset_parameters(self, seed):
        generator = torch.Generator()
        generator.manual_seed(seed)

        u1_generator = torch.Generator()
        u1_generator.manual_seed(12345)

        u2_generator = torch.Generator()
        u2_generator.manual_seed(54321)

        self._xavier_normal(self.U1, u1_generator)
        self._xavier_normal(self.U2, u2_generator)

        for layer in self.hidden_layers:
            self._xavier_normal(layer, generator)

    def forward(self, x):
        # Compute gating values (same as original JAX)
        U = self.activation_fn(self.U1(x))
        V = self.activation_fn(self.U2(x))

        for layer in self.hidden_layers[:-1]:
            outputs = self.activation_fn(layer(x))
            x = outputs * U + (1 - outputs) * V

        x = self.hidden_layers[-1](x)
        return x


# ==================== Physics-Informed DeepONet ====================
class PIDeepONet(nn.Module):
    """Physics-informed DeepONet for 1D Burgers equation"""
    
    def __init__(self, branch_layers, trunk_layers, activation='tanh'):
        super(PIDeepONet, self).__init__()
        self.branch_net = ModifiedMLP(branch_layers, activation, seed=1234)
        self.trunk_net = ModifiedMLP(trunk_layers, activation, seed=4321)
        
    def forward(self, u, t, x):
        """
        u: (batch, m) - initial condition at m sensor locations
        t: (batch, 1) - time coordinate
        x: (batch, 1) - spatial coordinate
        returns: (batch, 1) - solution at (t, x)
        """
        B = self.branch_net(u)
        tx = torch.cat([t, x], dim=-1)
        T = self.trunk_net(tx)
        s = torch.sum(B * T, dim=-1, keepdim=True)
        return s
    
    def compute_derivatives(self, u, t, x):
        """Compute s_t, s_x, s_xx for physics loss"""
        s = self.forward(u, t, x)
        s_t = torch.autograd.grad(s.sum(), t, create_graph=True, retain_graph=True)[0]
        s_x = torch.autograd.grad(s.sum(), x, create_graph=True, retain_graph=True)[0]
        s_xx = torch.autograd.grad(s_x.sum(), x, create_graph=True)[0]
        return s, s_t, s_x, s_xx


# ==================== Training Data Generation ====================
def generate_all_ics_training_data(u0_all, m, P=None):
    """Generate initial condition training data for ALL samples at once (like JAX version)

    Args:
        u0_all: (N_train, m) - all initial conditions
        m: number of sensors
        P: number of query points per sample (defaults to m)
    """
    if P is None:
        P = m

    N_train = u0_all.shape[0]

    t_0 = torch.zeros(P, 1)
    x_0 = torch.linspace(0, 1, P).unsqueeze(1)

    u_list = []
    y_list = []
    s_list = []

    for i in range(N_train):
        u0 = u0_all[i]
        u = u0.unsqueeze(0).repeat(P, 1)
        y = torch.cat([t_0, x_0], dim=1)
        s = u0

        u_list.append(u)
        y_list.append(y)
        s_list.append(s)

    u_ics = torch.cat(u_list, dim=0)
    y_ics = torch.cat(y_list, dim=0)
    s_ics = torch.cat(s_list, dim=0).unsqueeze(1)

    return u_ics, y_ics, s_ics


def generate_all_bcs_training_data(u0_all, m, P=100):
    """Generate boundary condition training data for ALL samples at once"""
    N_train = u0_all.shape[0]

    u_list = []
    y_list = []

    for i in range(N_train):
        u0 = u0_all[i]
        t_bc = torch.rand(P, 1)
        x_bc1 = torch.zeros(P, 1)
        x_bc2 = torch.ones(P, 1)

        y1 = torch.cat([t_bc, x_bc1], dim=1)
        y2 = torch.cat([t_bc, x_bc2], dim=1)

        u = u0.unsqueeze(0).repeat(P, 1)
        y = torch.cat([y1, y2], dim=1)

        u_list.append(u)
        y_list.append(y)

    u_bcs = torch.cat(u_list, dim=0)
    y_bcs = torch.cat(y_list, dim=0)

    return u_bcs, y_bcs


def generate_all_res_training_data(u0_all, m, P=2500):
    """Generate PDE residual training data for ALL samples at once"""
    N_train = u0_all.shape[0]

    u_list = []
    y_list = []

    for i in range(N_train):
        u0 = u0_all[i]
        t_res = torch.rand(P, 1)
        x_res = torch.rand(P, 1)

        u = u0.unsqueeze(0).repeat(P, 1)
        y = torch.cat([t_res, x_res], dim=1)

        u_list.append(u)
        y_list.append(y)

    u_res = torch.cat(u_list, dim=0)
    y_res = torch.cat(y_list, dim=0)

    return u_res, y_res


# ==================== Loss Functions ====================
def loss_ics(model, u, y, s_true, device):
    """Initial condition loss - predict u at t=0"""
    t = y[:, 0:1].to(device)
    x = y[:, 1:2].to(device)
    u = u.to(device)
    s_true = s_true.to(device)

    s_pred = model(u, t, x)

    loss = torch.mean((s_true.flatten() - s_pred.flatten()) ** 2)
    return loss


def loss_bcs(model, u, y, device):
    """Boundary condition loss for periodic BC"""
    u = u.to(device)
    
    # Extract and create grad-enabled tensors
    t1 = y[:, 0:1].to(device).requires_grad_(True)
    x1 = y[:, 1:2].to(device).requires_grad_(True)
    s_bc1 = model(u, t1, x1)
    
    t2 = y[:, 2:3].to(device).requires_grad_(True)
    x2 = y[:, 3:4].to(device).requires_grad_(True)
    s_bc2 = model(u, t2, x2)
    
    s_x_bc1 = torch.autograd.grad(s_bc1.sum(), x1, create_graph=True)[0]
    s_x_bc2 = torch.autograd.grad(s_bc2.sum(), x2, create_graph=True)[0]
    
    loss_s_bc = torch.mean((s_bc1 - s_bc2) ** 2)
    loss_s_x_bc = torch.mean((s_x_bc1 - s_x_bc2) ** 2)
    
    return loss_s_bc + loss_s_x_bc


def loss_pde(model, u, y, device, nu=0.01):
    """PDE residual loss for Burgers: u_t + u*u_x - nu*u_xx = 0"""
    u = u.to(device)
    
    # Create grad-enabled tensors
    t = y[:, 0:1].to(device).requires_grad_(True)
    x = y[:, 1:2].to(device).requires_grad_(True)
    
    s, s_t, s_x, s_xx = model.compute_derivatives(u, t, x)
    
    residual = s_t + s * s_x - nu * s_xx
    loss = torch.mean(residual ** 2)
    
    return loss


# ==================== Main Training ====================
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    log_folder, path_model, path_image = create_log_folder('Burgers1D_DeepONet')
    setup_logging(log_folder)
    logger = logging.getLogger(__name__)
    
    # ==================== Domain Settings ====================
    x0 = 0
    x1 = 1.0
    nel = 512
    dx = (x1 - x0) / (nel + 1)
    dt = 0.005
    
    # ==================== Load Data ====================
    ntrain = 195
    batch_size_train = 64
    
    logger.info("Creating training data loader with BurgerLoader")
    burgerLoader = BurgerLoader(dt=dt)
    training_loader = burgerLoader.createTrainingLoaderInitial(
        ntrain, x0, x1, nel, batch_size=batch_size_train
    )
    
    data_dir = '../../raw_data/ArDensED/Burgers1D/validation_data'
    test_cases = np.arange(80, 95, 1).astype(int)
    testing_loader = burgerLoader.createTestingLoader(data_dir, test_cases, batch_size=5)
    
    m = nel
    
    logger.info(f"Data loaded - m: {m}, ntrain: {ntrain}, ntest: {len(test_cases)}")
    logger.info(f"Domain: x0={x0}, x1={x1}, nel={nel}, dx={dx:.6f}, dt={dt}")
    
    # ==================== Collect ALL initial conditions ====================
    all_u0 = []
    for batch_idx, input_batch in enumerate(training_loader):
        u0_batch = input_batch[:, 0, :]
        all_u0.append(u0_batch)
    all_u0 = torch.cat(all_u0, dim=0)
    logger.info(f"Collected {all_u0.shape[0]} initial conditions for training")
    
    # ==================== Generate ALL training data upfront (like JAX version) ====================
    P_ics = m
    P_bcs = 100
    P_res = 2500
    
    logger.info("Generating all training data upfront...")
    u_ics_all, y_ics_all, s_ics_all = generate_all_ics_training_data(all_u0, m, P=P_ics)
    u_bcs_all, y_bcs_all = generate_all_bcs_training_data(all_u0, m, P=P_bcs)
    u_res_all, y_res_all = generate_all_res_training_data(all_u0, m, P=P_res)
    
    logger.info(f"ICS data: {u_ics_all.shape[0]} points")
    logger.info(f"BCS data: {u_bcs_all.shape[0]} points")
    logger.info(f"RES data: {u_res_all.shape[0]} points")
    
    # ==================== Model Setup ====================
    branch_layers = [m, 100, 100, 100, 100, 100, 100, 100]
    trunk_layers = [2, 100, 100, 100, 100, 100, 100, 100]
    
    model = PIDeepONet(branch_layers, trunk_layers, activation='tanh')
    model = model.to(device)
    
    logger.info(f"Model architecture created")
    logger.info(f"Branch net layers: {branch_layers}")
    logger.info(f"Trunk net layers: {trunk_layers}")
    
    # ==================== Training ====================
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    batch_size = 50000
    n_iterations = 200000
    loss_weights = {'ics': 20.0, 'bcs': 1.0, 'pde': 1.0}
    
    logger.info(f"Training config - iterations: {n_iterations}, batch_size: {batch_size}, loss_weights: {loss_weights}")
    
    loss_history = {'total': [], 'ics': [], 'bcs': [], 'pde': []}
    
    N_ics = u_ics_all.shape[0]
    N_bcs = u_bcs_all.shape[0]
    N_res = u_res_all.shape[0]
    
    decay_steps = 2000
    decay_rate = 0.9
    
    for iteration in range(n_iterations):
        model.train()
        
        idx_ics = torch.randperm(N_ics)[:min(batch_size, N_ics)]
        idx_bcs = torch.randperm(N_bcs)[:min(batch_size, N_bcs)]
        idx_res = torch.randperm(N_res)[:min(batch_size, N_res)]
        
        u_ics_batch = u_ics_all[idx_ics]
        y_ics_batch = y_ics_all[idx_ics]
        s_ics_batch = s_ics_all[idx_ics]
        
        u_bcs_batch = u_bcs_all[idx_bcs]
        y_bcs_batch = y_bcs_all[idx_bcs]
        
        u_res_batch = u_res_all[idx_res]
        y_res_batch = y_res_all[idx_res]
        
        optimizer.zero_grad()
        
        l_ics = loss_ics(model, u_ics_batch, y_ics_batch, s_ics_batch, device)
        l_bcs = loss_bcs(model, u_bcs_batch, y_bcs_batch, device)
        l_pde = loss_pde(model, u_res_batch, y_res_batch, device, nu=0.01)
        
        loss = loss_weights['ics'] * l_ics + loss_weights['bcs'] * l_bcs + loss_weights['pde'] * l_pde
        
        loss.backward()
        optimizer.step()
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = 1e-3 * (decay_rate ** (iteration / decay_steps))
        
        if iteration % 100 == 0:
            loss_history['total'].append(loss.item())
            loss_history['ics'].append(l_ics.item())
            loss_history['bcs'].append(l_bcs.item())
            loss_history['pde'].append(l_pde.item())
            
            logger.info(f"Iter {iteration}/{n_iterations} - Loss: {loss.item():.4e}, "
                       f"ICS: {l_ics.item():.4e}, BCS: {l_bcs.item():.4e}, PDE: {l_pde.item():.4e}, "
                       f"LR: {optimizer.param_groups[0]['lr']:.2e}")
    
    # ==================== Save Model ====================
    torch.save(model.state_dict(), os.path.join(path_model, 'deeponet_model.pth'))
    logger.info(f"Model saved to {path_model}")
    
    # ==================== Test ====================
    model.eval()
    test_errors = []
    all_preds = []
    all_targets = []
    
    logger.info("Starting testing...")
    
    with torch.no_grad():
        for batch_idx, (input0, uTarget0) in enumerate(testing_loader):
            input0 = input0.to(device)
            batch_size_test = input0.shape[0]
            n_test_steps = min(uTarget0.shape[1], 401)
            
            for i in range(batch_size_test):
                u0 = input0[i, 0, :]
                u_test = u0.unsqueeze(0).repeat(m, 1)
                
                t_test = torch.linspace(0, (n_test_steps - 1) * dt, n_test_steps).unsqueeze(1)
                x_test = torch.linspace(0, 1, m).unsqueeze(1)
                
                predictions = []
                for t_idx, t_val in enumerate(t_test):
                    s_pred = model(u_test.to(device), 
                                 t_val.to(device).repeat(m, 1),
                                 x_test.to(device)).cpu()
                    predictions.append(s_pred.squeeze(-1))
                
                s_pred_full = torch.stack(predictions, dim=1)
                
                s_true = uTarget0[i, :n_test_steps, :]
                s_true = s_true.permute(1, 0)
                
                if len(all_preds) < 4:
                    all_preds.append(s_pred_full.permute(1, 0))
                    all_targets.append(s_true.permute(1, 0))

                error = torch.norm(s_true - s_pred_full) / torch.norm(s_true)
                test_errors.append(error.item())
    
    mean_error = np.mean(test_errors)
    logger.info(f"Mean test relative L2 error: {mean_error:.4e}")
    logger.info(f"Tested on {len(test_errors)} cases")
    
    # ==================== Plot ====================
    plt.figure(figsize=(10, 6))
    plt.semilogy(loss_history['total'], label='Total Loss')
    plt.semilogy(loss_history['ics'], label='ICS Loss')
    plt.semilogy(loss_history['bcs'], label='BCS Loss')
    plt.semilogy(loss_history['pde'], label='PDE Loss')
    plt.xlabel('Iteration (x100)')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('PI-DeepONet Training Loss')
    plt.tight_layout()
    plt.savefig(os.path.join(path_image, 'loss_history.png'), dpi=150)
    plt.close()
    
    if len(all_preds) > 0:
        uPred_plot = torch.stack(all_preds).numpy()
        uTarget_plot = torch.stack(all_targets).numpy()
        
        t_plot = np.linspace(0, (n_test_steps - 1) * dt, n_test_steps)
        x_plot = np.linspace(x0, x1, m)
        
        plot_args = SimpleNamespace(pred_dir=path_image)
        plotPred_1(plot_args, t_plot, x_plot, uPred_plot, uTarget_plot, mean_error, epoch=n_iterations)
        logger.info(f"Prediction plots saved to {path_image}")
    
    logger.info("Training completed!")


if __name__ == '__main__':
    main()
