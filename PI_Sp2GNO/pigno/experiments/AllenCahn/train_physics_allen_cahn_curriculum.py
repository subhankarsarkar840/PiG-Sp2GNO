"""
Allen-Cahn 2D Physics-Informed Training with Curriculum Learning
================================================================
This script implements curriculum learning strategies for efficient training
of the Allen-Cahn equation using Physics-Informed GraphFNO.

 Boundary: Periodic in both x and y directions
- ε = 0.01 (diffusion parameter)
- Δt = 0.02 (time step)Physics Problem:
- PDE: ∂u/∂t = ε Δu + (u - u³)
- Domain: (x,y) ∈ [0,1] × [0,1], t ∈ [0,1]
-

Curriculum Learning Strategies (adopted from Burgers1D):
1. Progressive time-step (dt) increase - helps stabilize early training
2. Progressive number of prediction steps - gradually increase prediction horizon
3. Intermediate backpropagation - backprop every tback steps for better gradient flow
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io
import matplotlib.pyplot as plt
from models.Allen_Cahn.Sp2GNO_frigate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Allen_Cahn.AllenCahn_dataset_curriculum import AllenCahnDatasetCurriculum
from utils.Allen_Cahn import gradfree_fun
from utils.logging_utils import *
from utils.utilities import *
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
from torch.optim.lr_scheduler import ExponentialLR, StepLR
import random
import json
import argparse


def parse_args():
    """Parse command line arguments for Allen-Cahn training."""
    parser = argparse.ArgumentParser(description='Allen-Cahn 2D Physics-Informed Training with Curriculum Learning')
    
    # Data parameters
    parser.add_argument('--data-path', type=str, 
                        default='../../../../raw_data/PI-WNO/Allen_Cahn/data/Allen_Cahn_T=1_N=50_Dt=0.0200_eps=0.01_S=850.mat',
                        help='Path to the Allen-Cahn dataset')
    parser.add_argument('--ntrain', type=int, default=800, help='Number of training samples')
    parser.add_argument('--ntest', type=int, default=50, help='Number of test samples')
    
    # Model parameters  
    parser.add_argument('--num-fourier-layers', type=int, default=6, help='Number of Fourier layers')
    parser.add_argument('--width', type=int, default=32, help='Model width')
    parser.add_argument('--num-freq', type=int, default=32, help='Number of frequencies to learn')
    parser.add_argument('--k', type=int, default=18, help='k for knn graph')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=12, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='step', choices=['step', 'exponential'],
                        help='LR scheduler type: step (StepLR) or exponential (ExponentialLR)')
    parser.add_argument('--step-size', type=int, default=100, help='LR scheduler step size (for StepLR)')
    parser.add_argument('--gamma', type=float, default=0.65, help='LR scheduler gamma')
    parser.add_argument('--grad-clip', type=float, default=1.0, help='Gradient clipping max norm (0 to disable)')
    
    # Physics parameters (Allen-Cahn)
    parser.add_argument('--epsilon', type=float, default=0.01, help='Diffusion parameter ε')
    parser.add_argument('--dt', type=float, default=0.02, help='Time step Δt')
    parser.add_argument('--T-in', type=int, default=10, help='Number of input time steps')
    parser.add_argument('--T-final', type=int, default=50, help='Final number of time steps to predict')
    
    # Curriculum learning parameters
    parser.add_argument('--dt-warmup-epochs', type=int, default=25, 
                        help='Number of epochs for dt warmup')
    parser.add_argument('--tstep-warmup-epochs', type=int, default=75, 
                        help='Number of epochs to reach full timesteps')
    parser.add_argument('--tback-min', type=int, default=2, 
                        help='Minimum backprop interval')
    parser.add_argument('--tback-max', type=int, default=10, 
                        help='Maximum backprop interval')
    parser.add_argument('--initial-tsteps', type=int, default=10, 
                        help='Initial number of timesteps to predict')
    
    # Logging parameters
    parser.add_argument('--plot-freq', type=int, default=5, help='Plot frequency')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    
    return parser.parse_args()


def Darcy_imshow(Data, vertexCoords, axes, cmap='viridis', vmin=None, vmax=None, title=None):
    """Plot 2D field data using tripcolor."""
    x = vertexCoords[:, 0]
    y = vertexCoords[:, 1]
    z = Data.flatten()
    im = axes.tripcolor(x, y, z, cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')
    return im


def train(model, gf, train_loader, optimizer, tsteps, tback, tstart, dt, 
          T_in, S, N, x_f_train, device, epsilon=0.01, grad_clip=1.0):
    """
    Train the model with curriculum learning strategy.
    
    Args:
        model: GraphFNO model
        gf: Gradient-free loss function object
        train_loader: Training data loader
        optimizer: Optimizer
        tsteps: Array of number of timesteps to predict for each batch
        tback: Array of backprop intervals for each batch
        tstart: Array of timesteps to start training at
        dt: Current time step size
        T_in: Number of input channels
        S: Spatial grid size
        N: Total number of spatial points (S*S)
        x_f_train: Training coordinates
        device: Device to use
        epsilon: Diffusion parameter
        
    Returns:
        loss_total: Average loss over the epoch
    """
    model.train()
    loss_total = 0.0
    step = 1
    
    for batch_idx, batch in enumerate(train_loader):
        batch = Data(**batch)
        batch = batch.to(device)
        
        loss = 0.0
        xx = batch['x'].squeeze(-1).to(device)  # [B, N, T_in]
        yy = batch['y'].to(device)  # [B, S, S, T]
        batch.x = xx
        
        optimizer.zero_grad()
        
        curr_tsteps = tsteps[batch_idx]
        curr_tback = int(tback[batch_idx])
        curr_tstart = int(tstart[batch_idx])
        
        for t in range(0, curr_tsteps, step):
            # Get target for this timestep
            y = yy[..., t:t + step]  # [B, S, S, 1]
            
            # Model prediction
            im = model(batch)  # [B, N, 1]
            
            if t < curr_tstart:
                # Don't calculate residual, just predict forward (warm-up phase)
                xx = torch.cat((xx[..., step:], im.detach()), dim=-1)
                batch.x = xx
            else:
                # Calculate physics-informed loss
                curr_batch_size = im.shape[0]
                y_pred_batch = im.view(curr_batch_size, S, S)
                y_dash_batch = y.view(curr_batch_size, S, S)
                
                # Periodic boundary condition loss
                # Extract boundary values for periodic BC enforcement
                tp_u = y_pred_batch[:, 0, :].unsqueeze(-1)
                bt_u = y_pred_batch[:, -1, :].unsqueeze(-1)
                lt_u = y_pred_batch[:, :, 0].unsqueeze(-1)
                rt_u = y_pred_batch[:, :, -1].unsqueeze(-1)
                all_u_train = torch.cat([tp_u, bt_u, lt_u, rt_u], dim=1)
                
                tp_usol = y_dash_batch[:, 0, :].unsqueeze(-1)
                bt_usol = y_dash_batch[:, -1, :].unsqueeze(-1)
                lt_usol = y_dash_batch[:, :, 0].unsqueeze(-1)
                rt_usol = y_dash_batch[:, :, -1].unsqueeze(-1)
                all_u_sol = torch.cat([tp_usol, bt_usol, lt_usol, rt_usol], dim=1)
                
                # PDE residual computation
                # ut1 (y_pf): current timestep prediction
                # ut (x_pf): previous timestep solution (used for temporal derivative)
                y_pf = im.reshape(curr_batch_size, N, 1)  # u^{n+1}
                x_pf = xx.view(curr_batch_size, S, S, T_in)[:, :, :, -2].reshape(curr_batch_size, N, 1)  # u^{n}
                
                # Compute physics loss: loss(up, usol, ut, x_to_train_f, ut1)
                # up: predicted boundary values, usol: target boundary values
                # ut: u at previous time, x_to_train_f: spatial coords, ut1: u at current time
                physics_loss = gf.loss(all_u_train, all_u_sol, x_pf, x_f_train, y_pf)
                loss = loss + physics_loss
                
                loss_total += physics_loss.item()
                
                # Update xx for next iteration (before potential backprop)
                xx_new = torch.cat((xx[..., step:], im), dim=-1)
                
                # Backprop at intervals (curriculum learning key strategy)
                if (t + 1) % curr_tback == 0:
                    loss.backward()
                    # Gradient clipping to prevent explosion during curriculum transitions
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
                    loss = 0.0
                    
                    # Detach for next segment of computation
                    xx = xx_new.detach()
                    batch.x = xx
                else:
                    # Continue accumulating gradients
                    xx = xx_new
                    batch.x = xx
        
        # Handle remaining loss if not already backpropagated
        if loss != 0.0:
            loss.backward()
            # Gradient clipping to prevent explosion during curriculum transitions
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad()
    
    return loss_total / len(train_loader)


def test(model, test_loader, T_test, S, device, step=1):
    """
    Test the model.
    
    Args:
        model: GraphFNO model
        test_loader: Test data loader
        T_test: Number of timesteps to predict
        S: Spatial grid size
        device: Device to use
        step: Step size
        
    Returns:
        test_mse: Mean squared error on test set
        pred: Predictions
        target: Targets
    """
    model.eval()
    test_l2_full = 0.0
    
    with torch.no_grad():
        for batch in test_loader:
            batch = Data(**batch)
            batch = batch.to(device)
            
            xx = batch['x'].squeeze(-1).to(device)
            yy = batch['y'].to(device)
            batch.x = xx
            
            for t in range(0, T_test, step):
                im = model(batch)
                
                if t == 0:
                    pred = im
                else:
                    pred = torch.cat((pred, im), -1)
                
                xx = torch.cat((xx[..., step:], im), dim=-1)
                batch.x = xx
            
            # Compute relative L2 error
            test_l2_full += (torch.norm(pred - yy[..., :T_test].flatten(1, 2), p=2) / 
                           torch.norm(yy[..., :T_test].flatten(1, 2), p=2)).item()
    
    return test_l2_full / len(test_loader)


def plot_results(model, test_loader, dataset, T_test, path_image, epoch, test_loss, device, step=1):
    """Plot prediction results."""
    plt.close("all")
    model.eval()
    
    batch = test_loader.dataset[0]
    batch = Data(**batch).to(device)
    
    for key in batch.keys():
        value = getattr(batch, key)
        if isinstance(value, torch.Tensor):
            setattr(batch, key, value.unsqueeze(0).to(device))
        else:
            setattr(batch, key, torch.tensor(value).unsqueeze(0).to(device))
    
    xx = batch['x'].squeeze(0).squeeze(-1)
    yy = batch['y']
    
    # Model prediction
    with torch.no_grad():
        batch_pred = Data(**test_loader.dataset[0]).to(device)
        for key in batch_pred.keys():
            value = getattr(batch_pred, key)
            if isinstance(value, torch.Tensor):
                setattr(batch_pred, key, value.unsqueeze(0).to(device))
            else:
                setattr(batch_pred, key, torch.tensor(value).unsqueeze(0).to(device))
        
        xx_pred = batch_pred['x'].squeeze(-1).to(device)
        batch_pred.x = xx_pred
        
        for t in range(0, T_test, step):
            im = model(batch_pred)
            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)
            xx_pred = torch.cat((xx_pred[..., step:], im), dim=-1)
            batch_pred.x = xx_pred
    
    xx = xx.detach().cpu().numpy()
    truth = yy.detach().flatten(1, 2).cpu().numpy()
    approx = pred.reshape(-1, T_test).detach().cpu().numpy()
    mesh_coordinates = dataset.pos.cpu().numpy() if torch.is_tensor(dataset.pos) else dataset.pos
    
    # Select 4 equidistant time steps + Initial Condition = 5 columns
    t_indices = np.linspace(0, T_test - 1, 4, dtype=int)
    
    # Plot settings
    fig, ax = plt.subplots(3, 5, figsize=(25, 12), dpi=200)
    
    row_titles = ["Ground Truth", "Prediction", "Squared Error"]
    column_titles = ["Initial Condition"] + [f"Time Step: {t+1}" for t in t_indices]
    
    cmap_field = 'RdBu_r'
    cmap_error = 'viridis'
    
    # 1. Plot Initial Condition (Column 0)
    init_data = xx[..., 0]
    v_min_init, v_max_init = init_data.min(), init_data.max()
    if v_min_init == v_max_init:
        v_min_init -= 0.1
        v_max_init += 0.1
    
    sc_init_0 = ax[0, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], 
                                  c=init_data, cmap=cmap_field, s=40, edgecolors='none',
                                  vmin=v_min_init, vmax=v_max_init)
    fig.colorbar(sc_init_0, ax=ax[0, 0], fraction=0.046, pad=0.04)
    
    sc_init_1 = ax[1, 0].scatter(mesh_coordinates[:, 0], mesh_coordinates[:, 1], 
                                  c=init_data, cmap=cmap_field, s=40, edgecolors='none',
                                  vmin=v_min_init, vmax=v_max_init)
    fig.colorbar(sc_init_1, ax=ax[1, 0], fraction=0.046, pad=0.04)
    ax[2, 0].axis('off')
    
    # 2. Plot Time Steps (Columns 1-4)
    for i, t in enumerate(t_indices):
        col = i + 1
        gt_frame = truth[..., t].flatten()
        pred_frame = approx[..., t].flatten()
        
        v_min = min(gt_frame.min(), pred_frame.min())
        v_max = max(gt_frame.max(), pred_frame.max())
        if v_min == v_max:
            v_min -= 0.1
            v_max += 0.1
            
        # Ground Truth
        im_gt = ax[0, col].tripcolor(mesh_coordinates[:, 0], mesh_coordinates[:, 1], 
                                      gt_frame, cmap=cmap_field, 
                                      vmin=v_min, vmax=v_max, shading='gouraud')
        fig.colorbar(im_gt, ax=ax[0, col], fraction=0.046, pad=0.04)
        
        # Prediction
        im_pred = ax[1, col].tripcolor(mesh_coordinates[:, 0], mesh_coordinates[:, 1], 
                                        pred_frame, cmap=cmap_field, 
                                        vmin=v_min, vmax=v_max, shading='gouraud')
        fig.colorbar(im_pred, ax=ax[1, col], fraction=0.046, pad=0.04)
        
        # Squared Error
        error_sq = (pred_frame - gt_frame) ** 2
        e_min, e_max = error_sq.min(), error_sq.max()
        if e_min == e_max:
            e_max = e_min + 1e-8
        im_err = ax[2, col].tripcolor(mesh_coordinates[:, 0], mesh_coordinates[:, 1], 
                                       error_sq, cmap=cmap_error, vmin=e_min, vmax=e_max, shading='gouraud')
        cbar = fig.colorbar(im_err, ax=ax[2, col], fraction=0.046, pad=0.04)
        cbar.formatter.set_powerlimits((0, 0))
        cbar.update_ticks()
    
    for r_idx in range(3):
        for c_idx in range(5):
            axes = ax[r_idx, c_idx]
            if axes.axison:
                axes.set_xticks([])
                axes.set_yticks([])
                axes.set_aspect('equal')
                for spine in axes.spines.values():
                    spine.set_visible(False)
            if c_idx == 0 and r_idx < 2:
                axes.set_ylabel(row_titles[r_idx], fontsize=20, fontweight='bold')
            if r_idx == 0:
                axes.set_title(column_titles[c_idx], fontsize=18, fontweight='bold')
        if ax[2, 1].axison:
            ax[2, 1].set_ylabel(row_titles[2], fontsize=20, fontweight='bold')

    plt.tight_layout()
    save_path_base = os.path.join(path_image, f"allen_cahn_epoch_{epoch}_test_loss_{test_loss:.6f}")
    plt.savefig(f"{save_path_base}.png", dpi=200, bbox_inches='tight')
    plt.savefig(f"{save_path_base}.pdf", dpi=200, bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Setup logging
    log_folder, path_model, path_image_test = create_log_folder('AllenCahn_curriculum')
    setup_logging(log_folder)
    
    # Save arguments
    with open(os.path.join(log_folder, "args.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    logging.info("Arguments:")
    for key, value in vars(args).items():
        logging.info(f"  {key}: {value}")
    
    # Grid parameters
    S = 65  # Spatial resolution
    N = S * S  # Total spatial points
    T_in = args.T_in  # Number of input time steps
    T_final = args.T_final  # Final number of time steps to predict
    
    # Load dataset
    logging.info("Loading dataset...")
    dataset = AllenCahnDatasetCurriculum(args.data_path, args.ntrain, args.ntest, args.k, 
                                         'AllenCahn_curriculum', T=T_final, T_in=T_in, 
                                         normalized=False)
    
    train_indices = list(range(args.ntrain))
    test_indices = list(range(args.ntrain, args.ntrain + args.ntest))
    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Setup physics coordinates
    lb = np.array([0, 0])
    ub = np.array([1, 1])
    N_f = S
    xt1 = lb[0] + (ub[0] - lb[0]) * np.linspace(0, 1, N_f)
    yt1 = lb[1] + (ub[1] - lb[1]) * np.linspace(0, 1, N_f)
    Xt1, Yt1 = np.meshgrid(xt1, yt1)
    X_f_train = np.hstack([Xt1.reshape(N_f * N_f, 1), Yt1.reshape(N_f * N_f, 1)])
    x_f_train = torch.tensor(X_f_train, dtype=torch.float).to(device)
    
    # Initialize gradient-free physics loss
    gf = gradfree_fun.gradientfree(x_f_train).to(device)
    
    # Initialize model
    logging.info("Initializing model...")
    model = GraphFNO(args.num_fourier_layers, args.width, N, args.num_freq, device).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Total parameters: {total_params:,}")
    logging.info(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Choose scheduler based on argument
    if args.scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
        logging.info(f"Using StepLR scheduler: step_size={args.step_size}, gamma={args.gamma}")
    else:  # exponential
        scheduler = ExponentialLR(optimizer, gamma=0.99)
        logging.info("Using ExponentialLR scheduler: gamma=0.99")
    
    # Curriculum learning setup
    # 1. Progressive dt increase (like Burgers1D)
    dtStep = args.dt_warmup_epochs
    dtArr = np.linspace(np.log10(args.dt) - 2, np.log10(args.dt), dtStep)
    dtArr = 10 ** dtArr
    
    # Track best model
    best_test_loss = float('inf')
    
    logging.info("=" * 60)
    logging.info("Starting training with curriculum learning...")
    logging.info(f"Target: {T_final} timesteps prediction")
    logging.info(f"dt warmup epochs: {dtStep}")
    logging.info(f"tstep warmup epochs: {args.tstep_warmup_epochs}")
    logging.info("=" * 60)
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        t1 = default_timer()
        
        # Curriculum learning: Progressive dt
        dt = dtArr[min(epoch - 1, dtArr.shape[0] - 1)]
        
        # Curriculum learning: Progressive number of timesteps
        # Gradually increase from initial_tsteps to T_final
        progress = min(epoch / args.tstep_warmup_epochs, 1.0)
        curr_max_tsteps = int(args.initial_tsteps + (T_final - args.initial_tsteps) * progress)
        
        # Number of timesteps to predict for each batch
        tsteps = np.zeros(len(train_loader)).astype(int) + curr_max_tsteps
        
        # Curriculum learning: Random backprop interval
        tback = np.random.randint(args.tback_min, args.tback_max + 1, size=len(train_loader))
        
        # Time-step to start training at (0 for now, could be used for warm-up)
        tstart = np.zeros(len(train_loader))
        
        # Train
        train_loss = train(model, gf, train_loader, optimizer, tsteps, tback, tstart,
                          dt, T_in, S, N, x_f_train, device, args.epsilon, args.grad_clip)
        
        # Update learning rate
        scheduler.step()
        
        # Test
        test_loss = test(model, test_loader, curr_max_tsteps, S, device)
        
        t2 = default_timer()
        
        # Log current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        logging.info(f"Epoch {epoch:4d} | Time: {t2-t1:.2f}s | dt: {dt:.6f} | "
                    f"tsteps: {curr_max_tsteps:3d} | Train Loss: {train_loss:.6e} | "
                    f"Test Loss: {test_loss:.6e} | LR: {current_lr:.6e}")
        
        # Save best model only (removed periodic checkpoint to save space)
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            model_save_path = os.path.join(log_folder, "best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'test_loss': test_loss,
                'train_loss': train_loss,
            }, model_save_path)
            logging.info(f"  -> New best model saved! Test Loss: {test_loss:.6e}")
        
        # Plot results periodically
        if epoch % args.plot_freq == 0:
            plot_results(model, test_loader, dataset, curr_max_tsteps, 
                        path_image_test, epoch, test_loss, device)
    
    # Final evaluation at full timesteps
    logging.info("=" * 60)
    logging.info("Final evaluation at full timesteps...")
    final_test_loss = test(model, test_loader, T_final, S, device)
    logging.info(f"Final Test Loss (T={T_final}): {final_test_loss:.6e}")
    logging.info(f"Best Test Loss during training: {best_test_loss:.6e}")
    
    # Save final model
    final_model_path = os.path.join(log_folder, "final_model.pt")
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_test_loss': final_test_loss,
        'best_test_loss': best_test_loss,
    }, final_model_path)
    
    # Final plot
    plot_results(model, test_loader, dataset, T_final, path_image_test, 
                args.epochs, final_test_loss, device)
    
    logging.info("Training completed!")


if __name__ == '__main__':
    main()
