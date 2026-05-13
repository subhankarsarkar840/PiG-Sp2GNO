"""
Data-driven OPNN (Operator Neural Network) for 1D Kuramoto-Sivashinsky Equation
Main training script

This script benchmarks the OPNN model on the 1D Kuramoto-Sivashinsky equation
in a purely data-driven manner (supervised learning from simulation data).

KS equation: ∂u/∂t + u∂u/∂x + ∂²u/∂x² + ν∂⁴u/∂x⁴ = 0
Domain: [0, 22π], periodic BC
Grid: 97 spatial points, 53 time steps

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
    ParseArgument, to_numpy, generate_ks_data,
    create_space_time_grid, LpLoss, count_parameters
)

def plotPred_1D(args, t, xT, uPred, uTarget, test_mse, epoch=0, case_ids=None):
    '''
    Plots 4 prediction contours in a 2x2 grid with minimal gaps
    Similar to Burgers1D plotting style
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
    plt.savefig(os.path.join(args.pred_dir, f"KS_dimon_epoch{epoch:03d}_test_mse_{test_mse:.4f}_4cases.png"), bbox_inches='tight')
    plt.close()

def main():
    args = ParseArgument()
    
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")
    
    args.pred_dir = './Predictions/'
    os.makedirs(args.pred_dir, exist_ok=True)
    model_path = 'CheckPts/model_chkpts.pt'
    os.makedirs('CheckPts', exist_ok=True)
    
    # Data path for KS
    data_path = '../../../../../raw_data/ArDensED/KS/KS_data_3000.mat'
    
    print("Loading 1D Kuramoto-Sivashinsky equation data...")
    train_ic, train_u, test_ic, test_u, x, t, norm_params = generate_ks_data(
        args.ntrain, args.ntest,
        data_path=data_path,
        num_t=None,
        t_stride=args.t_stride
    )
    
    num_t = train_u.shape[1]
    num_x = train_u.shape[2]
    num_pts = num_x
    num_snap = num_t
    
    train_steps = min(num_t, 40)  # Train on first 40 time steps
    test_steps = min(num_t, 53)   # Test on all available time steps

    print(f"Data shape: {train_u.shape}")
    print(f"Spatial points: {num_x}, Time snapshots: {num_t}")
    print(f"Training horizon steps: {train_steps}, Test horizon steps: {test_steps}")
    
    tx_ext = create_space_time_grid(x, t)
    print(f"Space-time grid shape: {tx_ext.shape}")
    
    train_u_tensor = torch.tensor(train_u, dtype=torch.float32).to(device)
    test_u_tensor = torch.tensor(test_u, dtype=torch.float32).to(device)
    ic_train_tensor = torch.tensor(train_ic, dtype=torch.float32).to(device)
    ic_test_tensor = torch.tensor(test_ic, dtype=torch.float32).to(device)
    tx_tensor = torch.tensor(tx_ext, dtype=torch.float32).to(device)
    
    num_train = train_u.shape[0]
    num_test = test_u.shape[0]
    
    # Model architecture for KS equation
    dim_br_u = [num_x, 128, 64]
    dim_br_g = [1, 64]
    dim_tr = [2, 128, 64]
    dropout_p = 0.1
    
    print(f"Branch U dimensions: {dim_br_u}")
    print(f"Branch G dimensions: {dim_br_g}")
    print(f"Trunk dimensions: {dim_tr}")
    
    model = opnn(dim_br_u, dim_br_g, dim_tr, num_snap, num_pts, dropout_p=dropout_p).to(device)
    model = model.float()
    
    print(f"Number of parameters: {count_parameters(model)}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=100, verbose=True)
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
            ic_noisy = ic_train_tensor
            optimizer.zero_grad()
            y_pred = model.forward(ic_noisy, ic_noisy[:, :1], tx_tensor)
            loss = lploss(y_pred[:, :train_steps, :], train_u_tensor[:, :train_steps, :])
            loss.backward()
            optimizer.step()
            
            train_loss[epoch, 0] = loss.detach().item()
            
            model.eval()
            with torch.no_grad():
                y_pred_test = model.forward(ic_test_tensor, ic_test_tensor[:, :1], tx_tensor)
                test_l2 = lploss(y_pred_test[:, :test_steps, :], test_u_tensor[:, :test_steps, :])
                test_loss[epoch, 0] = to_numpy(test_l2)
                
                if (epoch + 1) % 50 == 0:
                    y_pred_plot = to_numpy(y_pred_test[:, :test_steps, :]) * u_std + u_mean
                    test_u_plot = test_u[:, :test_steps, :] * u_std + u_mean
                    plotPred_1D(args, t[:test_steps], x, y_pred_plot, test_u_plot, test_loss[epoch, 0], epoch=epoch+1)
            
            if epoch % 10 == 0:
                scheduler.step(test_l2)
                
                toc = time.time()
                print(f"Epoch: {epoch}, Train Loss: {train_loss[epoch, 0]:.6f}, "
                      f"Test Loss: {test_loss[epoch, 0]:.6f}, Time: {toc-tic:.2f}s")
            
            if test_loss[epoch, 0] < best_test_loss:
                best_test_loss = test_loss[epoch, 0]
                torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'norm_params': norm_params}, model_path)
        
        toc = time.time()
        print(f"Total training time: {(toc-tic)/60:.2f} minutes")
        print(f"Best test loss: {best_test_loss:.6f}")
        
        np.savetxt('./train_loss.txt', train_loss)
        np.savetxt('./test_loss.txt', test_loss)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        epochs_range = np.arange(0, args.epochs)
        ax.semilogy(epochs_range, train_loss, label='Train Loss', color='blue')
        ax.semilogy(epochs_range, test_loss, label='Test Loss', color='red', linestyle='--')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Relative L2 Loss')
        ax.set_title('KS DIMON: Training and Test Loss')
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
            test_pred = model.forward(ic_test_tensor, ic_test_tensor[:, :1], tx_tensor)
        
        test_pred_denorm = to_numpy(test_pred[:, :test_steps, :]) * u_std + u_mean
        test_u_denorm = test_u[:, :test_steps, :] * u_std + u_mean
        rel_l2 = np.linalg.norm(test_u_denorm - test_pred_denorm, axis=(1,2)) / np.linalg.norm(test_u_denorm, axis=(1,2))
        np.savetxt('./rel_l2_test.txt', rel_l2)
        print(f"Mean Relative L2 Error: {rel_l2.mean():.6f} +/- {rel_l2.std():.6f}")

if __name__ == "__main__":
    main()
