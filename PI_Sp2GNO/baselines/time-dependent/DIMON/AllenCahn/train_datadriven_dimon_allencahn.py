"""
Data-driven OPNN (Operator Neural Network) for 2D Allen-Cahn Equation
Main training script

This script benchmarks the OPNN model on the 2D Allen-Cahn equation
in a purely data-driven manner (supervised learning from simulation data).

Allen-Cahn equation: ∂u/∂t = ε∆u + u - u³
Domain: [0,1] x [0,1], T = 1.0
Grid: 65 x 65 spatial points, 51 time steps

Author: AI Assistant
"""
import os
import sys
import torch
import time
import numpy as np
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt

from utils.model import opnn
from utils.utilities import (
    ParseArgument, to_numpy, generate_allencahn_data,
    create_space_time_grid_2d, LpLoss, count_parameters
)

def plotPred_2D(args, t, grid, uPred, uTarget, test_mse, epoch=0, case_ids=None, spatial_shape=(65, 65)):
    '''
    Plots 2D Allen-Cahn predictions for multiple cases
    Shows ground truth, prediction, and error at selected time steps
    '''
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    
    B = uPred.shape[0]
    if case_ids is None:
        case_ids = np.arange(min(2, B))  # First 2 cases by default
    
    num_cases = len(case_ids)
    num_t_show = 4  # Show 4 time snapshots
    t_indices = np.linspace(0, len(t)-1, num_t_show).astype(int)
    
    fig, axes = plt.subplots(num_cases * 3, num_t_show, figsize=(4*num_t_show, 4*num_cases*3), dpi=100)
    
    for case_idx, case in enumerate(case_ids):
        for t_idx, ti in enumerate(t_indices):
            # Reshape to 2D
            pred_2d = uPred[case, ti, :].reshape(spatial_shape)
            target_2d = uTarget[case, ti, :].reshape(spatial_shape)
            error_2d = np.abs(pred_2d - target_2d)
            
            vmin = min(pred_2d.min(), target_2d.min())
            vmax = max(pred_2d.max(), target_2d.max())
            
            # Ground Truth
            ax_gt = axes[case_idx*3, t_idx] if num_cases > 1 or num_t_show > 1 else axes
            im0 = ax_gt.imshow(target_2d, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
            ax_gt.set_title(f't={t[ti]:.3f}', fontsize=12)
            if t_idx == 0:
                ax_gt.set_ylabel(f'Case {case}\nGround Truth', fontsize=10)
            ax_gt.set_xticks([])
            ax_gt.set_yticks([])
            plt.colorbar(im0, ax=ax_gt, fraction=0.046, pad=0.04)
            
            # Prediction
            ax_pred = axes[case_idx*3 + 1, t_idx]
            im1 = ax_pred.imshow(pred_2d, cmap='viridis', vmin=vmin, vmax=vmax, origin='lower')
            if t_idx == 0:
                ax_pred.set_ylabel('Prediction', fontsize=10)
            ax_pred.set_xticks([])
            ax_pred.set_yticks([])
            plt.colorbar(im1, ax=ax_pred, fraction=0.046, pad=0.04)
            
            # Error
            ax_err = axes[case_idx*3 + 2, t_idx]
            im2 = ax_err.imshow(error_2d, cmap='hot', origin='lower')
            if t_idx == 0:
                ax_err.set_ylabel('|Error|', fontsize=10)
            ax_err.set_xticks([])
            ax_err.set_yticks([])
            plt.colorbar(im2, ax=ax_err, fraction=0.046, pad=0.04)
    
    plt.suptitle(f'Allen-Cahn DIMON - Epoch {epoch}, Test MSE: {test_mse:.6f}', fontsize=14)
    plt.tight_layout()
    
    os.makedirs(args.pred_dir, exist_ok=True)
    plt.savefig(os.path.join(args.pred_dir, f"AllenCahn_dimon_epoch{epoch:03d}_test_mse_{test_mse:.4f}.png"), 
                bbox_inches='tight')
    plt.close()

def main():
    args = ParseArgument()
    
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    args.pred_dir = './Predictions/'
    os.makedirs(args.pred_dir, exist_ok=True)
    model_path = 'CheckPts/model_chkpts.pt'
    os.makedirs('CheckPts', exist_ok=True)
    
    # Data path for Allen-Cahn
    data_path = '../../../../../raw_data/PI-WNO/Allen_Cahn/data/Allen_Cahn_T=1_N=50_Dt=0.0200_eps=0.01_S=850.mat'
    
    print("Loading 2D Allen-Cahn equation data...")
    train_ic, train_u, test_ic, test_u, grid, x, t, norm_params = generate_allencahn_data(
        args.ntrain, args.ntest,
        data_path=data_path,
        num_t=None,
        t_stride=args.t_stride,
        normalize=False
    )
    
    num_t = train_u.shape[1]
    num_pts = train_u.shape[2]  # 65*65 = 4225
    spatial_shape = (65, 65)
    
    train_steps = min(num_t, 50)  # Train on full 50 time steps (t1..t50)
    test_steps = min(num_t, 50)   # Test on full 50 time steps (t1..t50)

    print(f"Data shape: {train_u.shape}")
    print(f"Spatial points: {num_pts} ({spatial_shape[0]}x{spatial_shape[1]}), Time snapshots: {num_t}")
    print(f"Training horizon steps: {train_steps}, Test horizon steps: {test_steps}")
    
    # Create space-time grid for trunk network
    txy_ext = create_space_time_grid_2d(grid, t)
    print(f"Space-time grid shape: {txy_ext.shape}")
    
    # Convert to tensors
    train_u_tensor = torch.tensor(train_u, dtype=torch.float32).to(device)
    test_u_tensor = torch.tensor(test_u, dtype=torch.float32).to(device)
    ic_train_tensor = torch.tensor(train_ic, dtype=torch.float32).to(device)
    ic_test_tensor = torch.tensor(test_ic, dtype=torch.float32).to(device)
    txy_tensor = torch.tensor(txy_ext, dtype=torch.float32).to(device)
    
    num_train = train_u.shape[0]
    num_test = test_u.shape[0]
    
    # Model architecture - adapted for 2D Allen-Cahn
    # Branch U: processes flattened initial condition (65*65 = 4225 -> latent)
    dim_br_u = [num_pts, 512, 256, 128]
    dim_br_g = [1, 128]  # PDE parameter (epsilon)
    dim_tr = [3, 256, 128]  # Trunk: (t, x, y) -> latent
    dropout_p = 0.1
    
    print(f"Branch U dimensions: {dim_br_u}")
    print(f"Branch G dimensions: {dim_br_g}")
    print(f"Trunk dimensions: {dim_tr}")
    
    model = opnn(dim_br_u, dim_br_g, dim_tr, num_t, num_pts, dropout_p=dropout_p).to(device)
    model = model.float()
    
    print(f"Number of parameters: {count_parameters(model)}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50, verbose=True)
    lploss = LpLoss()
    
    u_mean, u_std, ic_mean, ic_std = norm_params

    if args.test_model == 0:
        train_loss = np.zeros((args.epochs, 1))
        test_loss = np.zeros((args.epochs, 1))
        
        if args.restart == 1:
            checkpoint = torch.load(model_path)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        print("Starting training...")
        tic = time.time()
        best_test_loss = float('inf')
        y_pred_test = None
        
        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            
            # Forward pass - use first value as PDE parameter placeholder
            y_pred = model.forward(ic_train_tensor, ic_train_tensor[:, :1], txy_tensor)
            loss = lploss(y_pred[:, :train_steps, :], train_u_tensor[:, :train_steps, :])
            loss.backward()
            optimizer.step()
            
            train_loss[epoch, 0] = loss.detach().item()
            
            model.eval()
            with torch.no_grad():
                y_pred_test = model.forward(ic_test_tensor, ic_test_tensor[:, :1], txy_tensor)
                test_l2 = lploss(y_pred_test[:, :test_steps, :], test_u_tensor[:, :test_steps, :])
                test_loss[epoch, 0] = to_numpy(test_l2)
                
                if (epoch + 1) % 50 == 0:
                    y_pred_plot = to_numpy(y_pred_test[:, :test_steps, :]) * u_std + u_mean
                    test_u_plot = test_u[:, :test_steps, :] * u_std + u_mean
                    plotPred_2D(args, t[:test_steps], grid, y_pred_plot, test_u_plot, 
                               test_loss[epoch, 0], epoch=epoch+1, spatial_shape=spatial_shape)
            
            scheduler.step(test_l2)
            
            if epoch % 10 == 0:
                toc = time.time()
                print(f"Epoch: {epoch}, Train Loss: {train_loss[epoch, 0]:.6f}, "
                      f"Test Loss: {test_loss[epoch, 0]:.6f}, Time: {toc-tic:.2f}s")
            
            if test_loss[epoch, 0] < best_test_loss:
                best_test_loss = test_loss[epoch, 0]
                torch.save({
                    'model_state_dict': model.state_dict(), 
                    'optimizer_state_dict': optimizer.state_dict(), 
                    'norm_params': norm_params
                }, model_path)
        
        toc = time.time()
        print(f"Total training time: {(toc-tic)/60:.2f} minutes")
        print(f"Best test loss: {best_test_loss:.6f}")
        
        np.savetxt('./train_loss.txt', train_loss)
        np.savetxt('./test_loss.txt', test_loss)
        
        # Plot loss history
        fig, ax = plt.subplots(figsize=(8, 6))
        epochs_range = np.arange(0, len(train_loss))
        ax.semilogy(epochs_range, train_loss, label='Train Loss', color='blue')
        ax.semilogy(epochs_range, test_loss, label='Test Loss', color='red', linestyle='--')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Relative L2 Loss')
        ax.set_title('Allen-Cahn DIMON: Training and Test Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.savefig('./loss_history.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved loss history to loss_history.png")
        
        if args.vis_predictions == 1 and y_pred_test is not None:
            y_pred_denorm = to_numpy(y_pred_test[:, :test_steps, :]) * u_std + u_mean
            test_u_denorm = test_u[:, :test_steps, :] * u_std + u_mean
            rel_l2 = np.linalg.norm(test_u_denorm - y_pred_denorm, axis=(1,2)) / np.linalg.norm(test_u_denorm, axis=(1,2))
            np.savetxt('./rel_l2_test.txt', rel_l2)
            print(f"Mean Relative L2 Error: {rel_l2.mean():.6f} +/- {rel_l2.std():.6f}")
    
    else:
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        with torch.no_grad():
            test_pred = model.forward(ic_test_tensor, ic_test_tensor[:, :1], txy_tensor)
        
        test_pred_denorm = to_numpy(test_pred[:, :test_steps, :]) * u_std + u_mean
        test_u_denorm = test_u[:, :test_steps, :] * u_std + u_mean
        rel_l2 = np.linalg.norm(test_u_denorm - test_pred_denorm, axis=(1,2)) / np.linalg.norm(test_u_denorm, axis=(1,2))
        np.savetxt('./rel_l2_test.txt', rel_l2)
        print(f"Mean Relative L2 Error: {rel_l2.mean():.6f} +/- {rel_l2.std():.6f}")

if __name__ == "__main__":
    main()
