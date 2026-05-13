"""
Allen-Cahn 2D Physics-Informed Testing Script (3-Column Layout)
==============================================================
This script loads a trained GraphFNO model and tests it for N timesteps.
It generates plots with 3 columns: Initial Condition, T=50, and T=100.

Physics Problem:
- PDE: ∂u/∂t = ε Δu + (u - u³)
- Domain: (x,y) ∈ [0,1] × [0,1], t ∈ [0,1]
- Boundary: Periodic in both x and y directions
- ε = 0.01 (diffusion parameter)
- Δt = 0.02 (time step)
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
from models.Allen_Cahn.Sp2GNO_frigate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.Allen_Cahn.AllenCahn_test_dataset import AllenCahnTestDataset
from utils.logging_utils import *
from utils.utilities import *
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random
import json
import argparse


def parse_args():
    """Parse command line arguments for Allen-Cahn testing."""
    parser = argparse.ArgumentParser(description='Allen-Cahn 2D Physics-Informed Testing (3-Column)')
    
    # Model path
    parser.add_argument('--model-path', type=str, 
                        default='logs/training_logs_2025-12-27_18-18-29/best_model.pt',
                        help='Path to the saved model checkpoint')
    parser.add_argument('--log-folder', type=str,
                        default='logs/training_logs_2025-12-27_18-18-29',
                        help='Path to the log folder where test results will be saved')
    
    # Data parameters
    parser.add_argument('--data-path', type=str, 
                        default='../../../../raw_data/PI-WNO/Allen_Cahn/test_data/Allen_Cahn_test_T=3_N=150_Dt=0.0200_eps=0.01_S=100.mat',
                        help='Path to the Allen-Cahn test dataset')
    parser.add_argument('--ntrain', type=int, default=0, help='Number of training samples (0 for test-only)')
    parser.add_argument('--ntest', type=int, default=100, help='Number of test samples')
    
    # Model parameters (should match training)
    parser.add_argument('--num-fourier-layers', type=int, default=6, help='Number of Fourier layers')
    parser.add_argument('--width', type=int, default=32, help='Model width')
    parser.add_argument('--num-freq', type=int, default=32, help='Number of frequencies to learn')
    parser.add_argument('--k', type=int, default=18, help='k for knn graph')
    
    # Testing parameters
    parser.add_argument('--N', type=int, default=100, help='Number of timesteps to predict')
    parser.add_argument('--T-in', type=int, default=10, help='Number of input time steps')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for testing')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                        help='Device to use for testing')
    parser.add_argument('--sample-index', type=int, default=0, 
                        help='Index of test sample to visualize')
    
    return parser.parse_args()


def Darcy_imshow(Data, vertexCoords, axes, cmap='viridis', vmin=None, vmax=None, title=None):
    """Plot 2D field data using tripcolor."""
    x = vertexCoords[:, 0]
    y = vertexCoords[:, 1]
    z = Data.flatten()
    im = axes.tripcolor(x, y, z, cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')
    return im


def test(model, test_loader, T_test, S, device, step=1):
    """
    Test the model and return both average and individual losses.
    
    Args:
        model: GraphFNO model
        test_loader: Test data loader
        T_test: Number of timesteps to predict
        S: Spatial grid size
        device: Device to use
        step: Step size
        
    Returns:
        avg_loss: Mean relative L2 error
        individual_losses: List of relative L2 errors for each sample
    """
    model.eval()
    individual_losses = []
    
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
            
            # Compute relative L2 error for this sample
            loss = (torch.norm(pred - yy[..., :T_test].flatten(1, 2), p=2) / 
                    torch.norm(yy[..., :T_test].flatten(1, 2), p=2)).item()
            individual_losses.append(loss)
    
    return np.mean(individual_losses), individual_losses


def plot_results(model, test_loader, dataset, T_test, path_image, test_loss, device, 
                 sample_index=0, step=1):
    """
    Plot prediction results for T=50 and T=100 with initial condition.
    
    Columns:
    - Column 0: Initial Condition
    - Column 1: T=50
    - Column 2: T=100
    """
    plt.close("all")
    model.eval()
    
    batch = test_loader.dataset[sample_index]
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
        batch_pred = Data(**test_loader.dataset[sample_index]).to(device)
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
    
    # Select time steps: T=75 and T=100 (indices 74 and 99)
    t_indices = np.array([74, 99], dtype=int)
    
    # Plot settings - 3 columns: Initial Condition + 2 time steps
    fig, ax = plt.subplots(3, 3, figsize=(18, 12), dpi=200)
    
    row_titles = ["Ground Truth", "Prediction", "Squared Error"]
    column_titles = ["Initial Condition", "T = 75", "T = 100"]
    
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
    
    # 2. Plot Time Steps (Columns 1-2)
    for i, t in enumerate(t_indices):
        col = i + 1
        if t >= T_test:
            ax[0, col].text(0.5, 0.5, f"T={t+1} not available\n(T_test={T_test})", 
                            ha='center', va='center')
            ax[1, col].axis('off')
            ax[2, col].axis('off')
            continue
            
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
    
    # Set labels and titles
    for r_idx in range(3):
        for c_idx in range(3):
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
    save_path_base = os.path.join(path_image, f"allen_cahn_test_3col_N_{T_test}_sample_{sample_index}_loss_{test_loss:.6f}")
    plt.savefig(f"{save_path_base}.png", dpi=200, bbox_inches='tight')
    plt.savefig(f"{save_path_base}.pdf", dpi=200, bbox_inches='tight')
    plt.close()
    
    return save_path_base


def main():
    args = parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print("=" * 60)
    print("Allen-Cahn 2D Physics-Informed Testing (3-Column)")
    print("=" * 60)
    print(f"Using device: {device}")
    print(f"Testing for N = {args.N} timesteps")
    print(f"Model path: {args.model_path}")
    print(f"Log folder: {args.log_folder}")
    print(f"Data path: {args.data_path}")
    
    # Grid parameters
    S = 65  # Spatial resolution
    N = S * S  # Total spatial points
    T_in = args.T_in  # Number of input time steps
    T_test = args.N  # Number of timesteps to predict
    
    # Load test dataset with full N timesteps
    print("\nLoading test dataset...")
    dataset = AllenCahnTestDataset(args.data_path, args.ntest, args.k, 
                                   'AllenCahn_curriculum', T=T_test, T_in=T_in, 
                                   normalized=False)
    
    test_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    print("\nInitializing model...")
    model = GraphFNO(args.num_fourier_layers, args.width, N, args.num_freq, device).to(device)
    
    # Load saved model
    print(f"\nLoading model from: {args.model_path}")
    assert os.path.exists(args.model_path), f"Model file not found at {args.model_path}"
    
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Print checkpoint info
    if 'epoch' in checkpoint:
        print(f"Model trained for {checkpoint['epoch']} epochs")
    if 'test_loss' in checkpoint:
        print(f"Best test loss during training: {checkpoint['test_loss']:.6e}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Run testing
    print(f"\nTesting for {T_test} timesteps...")
    t1 = default_timer()
    
    avg_test_loss, individual_losses = test(model, test_loader, T_test, S, device)
    
    t2 = default_timer()
    print(f"\nTest Results (T={T_test}):")
    print(f"  Average Test L2 Error: {avg_test_loss:.6e}")
    print(f"  Testing Time: {t2 - t1:.2f}s")
    
    # Find best and top 10 samples
    best_idx = np.argmin(individual_losses)
    best_loss = individual_losses[best_idx]
    print(f"\nBest Sample Index: {best_idx} with Loss: {best_loss:.6e}")
    
    top_10_indices = np.argsort(individual_losses)[:10].tolist()
    # Add specific indices requested by user (42 and 76)
    extra_indices = [42, 76]
    plot_indices = sorted(list(set(top_10_indices + extra_indices)))
    
    print(f"Plotting Sample Indices: {plot_indices}")
    
    # Plot results for selected samples
    print(f"\nGenerating plots for selected samples...")
    for idx in plot_indices:
        loss = individual_losses[idx]
        save_path = plot_results(model, test_loader, dataset, T_test, args.log_folder, 
                                 loss, device, sample_index=idx)
        print(f"  Sample {idx} plot saved to: {save_path}.png")
    
    # Save test results to JSON
    results = {
        'N_timesteps': T_test,
        'avg_test_l2_error': avg_test_loss,
        'best_sample_index': int(best_idx),
        'best_sample_loss': best_loss,
        'plot_indices': plot_indices,
        'individual_losses': individual_losses,
        'testing_time_seconds': t2 - t1,
        'num_test_samples': args.ntest,
        'model_path': args.model_path,
        'data_path': args.data_path,
        'device': str(device),
    }
    
    results_path = os.path.join(args.log_folder, f'test_results_3col_N_{T_test}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Test results saved to: {results_path}")
    
    print("\n" + "=" * 60)
    print("Testing completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
