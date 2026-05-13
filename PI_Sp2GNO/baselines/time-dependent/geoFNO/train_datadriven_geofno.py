"""
Data-driven GeoFNO for 1D Burgers Equation

This script implements a data-driven Fourier Neural Operator (GeoFNO) for solving
the 1D Burgers equation in an autoregressive fashion.

The model learns to predict next time step given previous time steps,
and iteratively rolls out predictions for full time horizon.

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

from utils import FNO1d, ParseArgument, to_numpy, generate_burgers_data, LpLoss, count_parameters

def plotPred_1(args, t, xT, uPred, uTarget, test_mse, epoch=0, case_ids=None):
    '''
    Plots 4 prediction contours in a 2x2 grid with minimal gaps, no axis ticks, large colorbar ticks.
    '''
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    
    B = uPred.shape[0]
    if case_ids is None:
        case_ids = np.arange(min(4, B))  # First 4 cases by default
    
    fig = plt.figure(figsize=(22, 12), dpi=150)
    for idx, case in enumerate(case_ids):
        row = idx // 2
        col = idx % 2
        
        # Axes positions (tight layout)
        left = 0.05 + col * 0.50
        bottom = 0.58 - row * 0.52
        width = 0.43
        height = 0.13
        vertical_gap = 0.15
        
        ax = []
        for i in range(3):
            ax.append(fig.add_axes([left, bottom - i * vertical_gap, width, height]))
        
        cmap = "viridis"  # unified colormap
        
        # Ground Truth
        im0 = ax[0].imshow(uTarget[case].T, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], xT[0], xT[-1]])
        
        # Prediction
        im1 = ax[1].imshow(uPred[case].T, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], xT[0], xT[-1]])
        
        # Error
        error = np.abs(uPred[case].T - uTarget[case].T)
        im2 = ax[2].imshow(error, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], xT[0], xT[-1]])
        
        # Colorbars
        for i, im in enumerate([im0, im1, im2]):
            ax_cbar = fig.add_axes([left + width + 0.01, ax[i].get_position().y0, 0.02, ax[i].get_position().height])
            plt.colorbar(im, cax=ax_cbar)
            ax_cbar.tick_params(labelsize=15)
        
        # Remove axis ticks and labels for a clean look
        for a in ax:
            a.set_ylabel('x', fontsize=30)
            a.set_xticks([])
            a.set_yticks([])
            
        ax[2].set_xlabel('t', fontsize=30)
        
    os.makedirs(args.pred_dir, exist_ok=True)
    plt.savefig(os.path.join(args.pred_dir, f"Burger1dPred_geofno_epoch{epoch:03d}_test_mse_{test_mse:.4f}_4cases.png"), bbox_inches='tight')
    plt.close()


def train_geofno(args):
    """
    Main training function for GeoFNO on 1D Burgers equation
    """
    # Set random seeds for reproducibility
    torch.manual_seed(0)
    np.random.seed(0)
    
    # Device setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data path
    data_path = '../../../../raw_data/ArDensED/Burgers1D/validation_data'
    
    # Load data
    print("Loading data...")
    train_x, train_y, test_x, test_y, x_grid, t_grid = generate_burgers_data(
        args.ntrain, args.ntest, data_path, T_in=args.T_in, T_out=400, T=2.0, t_stride=args.t_stride
    )
    
    num_pts = train_x.shape[1]
    T_in = train_x.shape[2]
    T_out_full = train_y.shape[2]
    args.T_in = T_in
    args.T_out = T_out_full
    max_train_out_steps = min(200, T_out_full)
    test_out_steps = min(400, T_out_full)
    max_stride_factor = 5
    
    print(f"Train data shape: {train_x.shape}")
    print(f"Train target shape: {train_y.shape}")
    print(f"Test data shape: {test_x.shape}")
    print(f"Test target shape: {test_y.shape}")
    print(f"Spatial points: {num_pts}, T_in: {T_in}, T_out(full): {T_out_full}")
    ramp_steps_epochs = 150
    ramp_stride_epochs = 200
    print(f"Training rollout steps: curriculum 10->{max_train_out_steps} over {ramp_steps_epochs} epochs")
    print(f"Validation/Test rollout steps: {test_out_steps}")
    print(f"Training time-step stride curriculum: 1->{max_stride_factor} over {ramp_stride_epochs} epochs")
    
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
    print("\nInitializing GeoFNO model...")
    model = FNO1d(modes=args.modes, width=args.width, T_in=T_in, num_pts=num_pts).to(device)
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
        ramp_stride = min(ep / max(ramp_stride_epochs, 1), 1.0)
        train_out_steps = min(max_train_out_steps, 10 + int((max_train_out_steps - 10) * ramp_steps))
        stride_factor = 1 + int((max_stride_factor - 1) * ramp_stride)
        
        for xx, yy in train_loader:
            xx = xx.to(device)  # [batch, num_pts, T_in]
            yy = yy.to(device)  # [batch, num_pts, T_out]
            yy_train = yy[:, :, ::stride_factor]
            train_steps = min(train_out_steps, yy_train.shape[2])
            
            optimizer.zero_grad()
            
            # Autoregressive prediction
            loss = torch.tensor(0.0, device=device)
            pred = xx.clone()
            pred_steps = []
            
            for t in range(train_steps):
                # Predict next time step
                im = model(pred)  # [batch, num_pts, 1]
                
                # Accumulate loss
                loss += myloss(im, yy_train[:, :, t:t+1])
                
                # Update input for next step (autoregressive)
                pred_steps.append(im)
                
                # Shift input window: remove oldest, add newest prediction
                pred = torch.cat((pred[:, :, 1:], im), dim=-1)
            
            pred_full = torch.cat(pred_steps, dim=-1)
            loss = loss / train_steps
            loss.backward()
            optimizer.step()
            
            train_l2 += loss.item()
        
        scheduler.step()
        train_l2 /= len(train_loader)
        train_loss_history.append(train_l2)
        
        # Evaluation on test set
        model.eval()
        test_l2 = 0.0
        test_rel_errors = []
        
        test_preds_to_plot = []
        test_targets_to_plot = []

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
                    pred = torch.cat((pred[:, :, 1:], im), dim=-1)
                
                pred_full = torch.cat(pred_steps, dim=-1)
                
                # Compute relative L2 error
                rel_error = torch.norm(pred_full - yy[:, :, :test_out_steps], p=2) / torch.norm(yy[:, :, :test_out_steps], p=2)
                test_l2 += rel_error.item()
                test_rel_errors.append(rel_error.item())

                if (ep + 1) % 50 == 0:
                    test_preds_to_plot.append(pred_full.cpu())
                    test_targets_to_plot.append(yy[:, :, :test_out_steps].cpu())
        
        test_l2 /= len(test_loader)
        test_loss_history.append(test_l2)

        if (ep + 1) % 50 == 0:
            test_preds_to_plot = torch.cat(test_preds_to_plot, dim=0).permute(0, 2, 1).numpy()
            test_targets_to_plot = torch.cat(test_targets_to_plot, dim=0).permute(0, 2, 1).numpy()
            plotPred_1(args, t_grid[T_in:T_in + test_out_steps], x_grid, test_preds_to_plot, test_targets_to_plot, test_l2, epoch=ep+1)
        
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
    plt.title('GeoFNO Training History', fontsize=16)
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
