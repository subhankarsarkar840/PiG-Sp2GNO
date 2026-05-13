"""
Data-driven GeoFNO for 2D Allen-Cahn Equation

This script implements a data-driven Fourier Neural Operator (GeoFNO) for solving
the 2D Allen-Cahn equation in an autoregressive fashion.

The model learns to predict next time step given previous time steps,
and iteratively rolls out predictions for full time horizon.

Allen-Cahn equation: ∂u/∂t = ε∆u + u - u³
Domain: [0,1] x [0,1], T = 1.0
Grid: 65 x 65 spatial points, 51 time steps

Author: AI Assistant
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
from timeit import default_timer

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import FNO2d, ParseArgument, to_numpy, generate_allencahn_data, LpLoss, count_parameters


def plotPred_2D(args, t, uPred, uTarget, test_mse, epoch=0, spatial_shape=(65, 65)):
    '''
    Plots 2D Allen-Cahn predictions for multiple cases
    Shows ground truth, prediction, and error at selected time steps
    '''
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    
    B = uPred.shape[0]
    case_ids = np.arange(min(2, B))  # First 2 cases by default
    
    num_cases = len(case_ids)
    num_t_show = 4  # Show 4 time snapshots
    T_out = uPred.shape[3]
    t_indices = np.linspace(0, T_out-1, num_t_show).astype(int)
    
    fig, axes = plt.subplots(num_cases * 3, num_t_show, figsize=(4*num_t_show, 4*num_cases*3), dpi=100)
    
    for case_idx, case in enumerate(case_ids):
        for t_idx, ti in enumerate(t_indices):
            pred_2d = uPred[case, :, :, ti]
            target_2d = uTarget[case, :, :, ti]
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
    
    plt.suptitle(f'Allen-Cahn GeoFNO - Epoch {epoch}, Test MSE: {test_mse:.6f}', fontsize=14)
    plt.tight_layout()
    
    os.makedirs(args.pred_dir, exist_ok=True)
    plt.savefig(os.path.join(args.pred_dir, f"AllenCahn_geofno_epoch{epoch:03d}_test_mse_{test_mse:.4f}.png"), 
                bbox_inches='tight')
    plt.close()


def train_geofno(args):
    """
    Main training function for GeoFNO on 2D Allen-Cahn equation
    """
    # Set random seeds for reproducibility
    torch.manual_seed(0)
    np.random.seed(0)
    
    # Device setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data path
    data_path = '../../../../../raw_data/PI-WNO/Allen_Cahn/data/Allen_Cahn_T=1_N=50_Dt=0.0200_eps=0.01_S=850.mat'
    
    # Load data
    print("Loading data...")
    train_x, train_y, test_x, test_y, x_grid, t_grid, spatial_shape = generate_allencahn_data(
        args.ntrain, args.ntest, data_path, T_in=args.T_in, T_out=args.T_out, t_stride=args.t_stride
    )
    
    H, W = spatial_shape
    T_in = train_x.shape[3]
    T_out_full = train_y.shape[3]
    args.T_in = T_in
    args.T_out = T_out_full
    max_train_out_steps = min(50, T_out_full)
    
    print(f"Train data shape: {train_x.shape}")
    print(f"Train target shape: {train_y.shape}")
    print(f"Test data shape: {test_x.shape}")
    print(f"Test target shape: {test_y.shape}")
    print(f"Spatial shape: {H}x{W}, T_in: {T_in}, T_out(full): {T_out_full}")
    
    ramp_steps_epochs = 75
    start_steps = 10
    print(f"Training rollout steps: curriculum {start_steps}->{max_train_out_steps} over {ramp_steps_epochs} epochs")
    print("Validation/Test rollout steps: match current curriculum length")
    
    # Convert to tensors
    train_x = torch.from_numpy(train_x).float().to(device)
    train_y = torch.from_numpy(train_y).float().to(device)
    test_x = torch.from_numpy(test_x).float().to(device)
    test_y = torch.from_numpy(test_y).float().to(device)
    
    # Create data loaders
    train_dataset = torch.utils.data.TensorDataset(train_x, train_y)
    test_dataset = torch.utils.data.TensorDataset(test_x, test_y)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )
    
    # Model initialization
    print("\nInitializing GeoFNO model (FNO2d)...")
    model = FNO2d(modes1=args.modes, modes2=args.modes, width=args.width, 
                  T_in=T_in, H=H, W=W).to(device)
    print(f"Model parameters: {count_parameters(model)}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.save_step, gamma=0.5
    )
    
    # Loss function
    myloss = LpLoss(p=2, reduction=True)
    
    # Training history
    train_loss_history = []
    test_loss_history = []
    lowest_test_loss = float('inf')
    
    # Create output directories
    os.makedirs('CheckPts', exist_ok=True)
    os.makedirs('Predictions', exist_ok=True)
    args.pred_dir = 'Predictions'
    
    train_l2 = 0.0
    test_l2 = 0.0
    test_rel_errors = []

    # Training loop
    print("\nStarting training...")
    for ep in range(args.epochs):
        model.train()
        t1 = default_timer()
        train_l2 = 0.0
        ramp_steps = min(ep / max(ramp_steps_epochs, 1), 1.0)
        train_out_steps = min(max_train_out_steps, start_steps + int((max_train_out_steps - start_steps) * ramp_steps))
        
        for xx, yy in train_loader:
            xx = xx.to(device)  # [batch, H, W, T_in]
            yy = yy.to(device)  # [batch, H, W, T_out]
            train_steps = min(train_out_steps, yy.shape[3])
            
            optimizer.zero_grad()
            
            # Autoregressive prediction
            loss = torch.tensor(0.0, device=device)
            pred = xx.clone()
            pred_steps = []
            
            for t in range(train_steps):
                # Predict next time step
                im = model(pred)  # [batch, H, W, 1]
                
                # Accumulate loss
                loss += myloss(im, yy[:, :, :, t:t+1])
                
                # Update input for next step (autoregressive)
                pred_steps.append(im)
                
                # Shift input window: remove oldest, add newest prediction
                pred = torch.cat((pred[:, :, :, 1:], im), dim=-1)
            
            loss = loss / train_steps
            loss.backward()
            optimizer.step()
            
            train_l2 += loss.item()
        
        scheduler.step()
        train_l2 /= len(train_loader)
        train_loss_history.append(train_l2)
        
        # Evaluation on test set (match current curriculum length)
        model.eval()
        test_l2 = 0.0
        test_rel_errors = []
        
        test_preds_to_plot = []
        test_targets_to_plot = []
        test_out_steps = train_out_steps

        with torch.no_grad():
            for xx, yy in test_loader:
                xx = xx.to(device)
                yy = yy.to(device)
                
                # Autoregressive prediction
                pred = xx.clone()
                pred_steps = []
                
                for t in range(test_out_steps):
                    im = model(pred)
                    pred_steps.append(im)
                    
                    # Shift input window
                    pred = torch.cat((pred[:, :, :, 1:], im), dim=-1)
                
                pred_full = torch.cat(pred_steps, dim=-1)
                
                # Compute relative L2 error
                rel_error = torch.norm(pred_full - yy[:, :, :, :test_out_steps], p=2) / torch.norm(yy[:, :, :, :test_out_steps], p=2)
                test_l2 += rel_error.item()
                test_rel_errors.append(rel_error.item())

                if (ep + 1) % 50 == 0:
                    test_preds_to_plot.append(pred_full.cpu())
                    test_targets_to_plot.append(yy[:, :, :, :test_out_steps].cpu())
        
        test_l2 /= len(test_loader)
        test_loss_history.append(test_l2)

        if (ep + 1) % 50 == 0:
            test_preds_to_plot = torch.cat(test_preds_to_plot, dim=0).numpy()
            test_targets_to_plot = torch.cat(test_targets_to_plot, dim=0).numpy()
            plotPred_2D(args, t_grid[:test_out_steps], test_preds_to_plot, 
                       test_targets_to_plot, test_l2, epoch=ep+1, spatial_shape=spatial_shape)
        
        # Save model if test loss improves
        if test_l2 < lowest_test_loss:
            print(f"Test loss improved from {lowest_test_loss:.6f} to {test_l2:.6f}. Saving model...")
            lowest_test_loss = test_l2
            torch.save({
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_l2,
                'test_loss': test_l2,
            }, f'CheckPts/model_best.pt')
        else:
            print(f"Test loss did not improve (lowest: {lowest_test_loss:.6f})")
        
        # Save checkpoint periodically
        if (ep + 1) % args.save_step == 0:
            torch.save({
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_l2,
                'test_loss': test_l2,
            }, f'CheckPts/model_epoch_{ep+1}.pt')
        
        t2 = default_timer()
        print(f'Epoch {ep:5d} | Time: {t2-t1:6.2f}s | '
              f'Train Loss: {train_l2:.6f} | Test Loss: {test_l2:.6f}')
        
        # Save loss history
        np.savetxt('train_loss.txt', train_loss_history)
        np.savetxt('test_loss.txt', test_loss_history)
    
    # Save final model
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_l2,
        'test_loss': test_l2,
    }, 'CheckPts/model_final.pt')
    
    # Plot loss history
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_history, label='Train Loss', linewidth=2)
    plt.plot(test_loss_history, label='Test Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.title('Allen-Cahn GeoFNO Training History', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_history.png', dpi=150)
    plt.close()
    
    # Save relative L2 errors for test set
    np.savetxt('rel_l2_test.txt', test_rel_errors)
    print(f"\nMean Test Relative L2 Error: {np.mean(test_rel_errors):.6f}")
    print(f"Std Test Relative L2 Error: {np.std(test_rel_errors):.6f}")
    print("Training complete!")


if __name__ == '__main__':
    args = ParseArgument()
    train_geofno(args)
