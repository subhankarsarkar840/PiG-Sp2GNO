'''
Kuramoto-Sivashinsky system model - IMPROVED VERSION 2
===
Based on analysis of original vs improved script performance:

Key Changes from improved.py:
1. Reduced gradient clipping threshold (5.0 instead of 1.0) - less aggressive
2. Increased mean conservation weight (0.1 instead of 0.01)  
3. Shorter tback intervals (2-4 instead of 4-8) for chaotic systems
4. Remove weight decay - not beneficial for physics learning
5. Keep successful elements: curriculum learning, validation-based LR

Analysis showed improved.py failed because:
- Gradient clipping at 1.0 prevented learning chaotic dynamics
- Mean conservation loss at 0.01 was too weak (mean drift = 0.257)
- Longer tback accumulated errors in chaotic rollouts
===
'''
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
from utils.KS1D_time_varring.args import Parser
from utils.KS1D_time_varring.utils import mkdirs
from utils.KS1D_time_varring.ksLoader import KSLoader
from utils.KS1D_time_varring.post import plotPred, plotSamples, plotPred_1

from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau
import torch
import torch.nn.functional as F
import numpy as np
import os
import time
from utils.KS1D_time_varring.prepare_data_batch import InputPrepSp2GNO
from models.KS1D_time_varrying.Sp2GNO_frigate_batched import GraphFNO
from utils.KS1D_time_varring.gradfree_fun_1d_gemini_2 import gradientfree
from utils.logging_utils import *
from utils.KS.ks_stats_plot_utils import (
    compute_global_ensemble_moments,
    print_moments_table,
    plot_8panel_statistics,
    plot_individual_predictions,
    save_statistics_results
)
import json


prep_input = InputPrepSp2GNO()


def parse_v2_args():
    """
    Parse arguments for v2 training script with improved defaults.
    """
    # First get base args from Parser
    base_parser = Parser()
    args, remaining = base_parser.parse_known_args()
    
    # Add v2-specific arguments with better defaults
    v2_parser = argparse.ArgumentParser(description='KS Training V2 Options')
    v2_parser.add_argument('--mean-weight', type=float, default=0.35,
                           help='Weight for mean conservation loss (default: 0.1)')
    v2_parser.add_argument('--physics-weight', type=float, default=1.0,
                           help='Weight for physics (PDE residual) loss')
    v2_parser.add_argument('--grad-clip', type=float, default=5.0,
                           help='Gradient clipping max norm (default: 5.0, set 0 to disable)')
    v2_parser.add_argument('--tback-base', type=int, default=2,
                           help='Base backprop interval (default: 2)')
    v2_parser.add_argument('--use-curriculum', action='store_true', default=True,
                           help='Enable curriculum learning for rollout length')
    v2_parser.add_argument('--stats-freq', type=int, default=50,
                           help='Frequency of 8-panel statistics plots (default: 50)')
    
    v2_args, _ = v2_parser.parse_known_args(remaining)
    
    # Merge arguments
    for key, value in vars(v2_args).items():
        setattr(args, key, value)
    
    return args


def mean_conservation_loss(u_pred, u_initial):
    """
    Loss to enforce mean conservation from initial condition.
    
    Physics background:
    - KS equation: u_t + u*u_x + u_xx + nu*u_xxxx = 0
    - With periodic BCs, the spatial mean is conserved: d/dt <u> = 0
    - Therefore: <u(t)> = <u(0)> for all t
    
    Args:
        u_pred: predicted field [B, 1, N]
        u_initial: initial condition field [B, 1, N]
    Returns:
        mean conservation loss
    """
    pred_mean = torch.mean(u_pred, dim=-1)
    initial_mean = torch.mean(u_initial, dim=-1)
    return F.mse_loss(pred_mean, initial_mean)


def curriculum_schedule_v2(epoch, total_epochs):
    """
    Curriculum learning schedule for rollout length.
    More conservative than v1 - keeps short rollouts longer.
    
    Args:
        epoch: current epoch
        total_epochs: total number of epochs
    Returns:
        min_steps, max_steps, tback
    """
    progress = epoch / total_epochs
    
    if progress < 0.2:
        # Phase 1: Short rollouts (epochs 1-20%)
        min_steps, max_steps = 4, 20
        tback = 2  # Short backprop interval
    elif progress < 0.5:
        # Phase 2: Medium rollouts (epochs 20-50%)
        min_steps, max_steps = 10, 100
        tback = 2  # Keep short for chaotic dynamics
    elif progress < 0.8:
        # Phase 3: Longer rollouts (epochs 50-80%)
        min_steps, max_steps = 50, 500
        tback = 3
    else:
        # Phase 4: Full rollouts (epochs 80-100%)
        min_steps, max_steps = 100, 1000
        tback = 4  # Slightly longer at end
    
    return min_steps, max_steps, tback


def train_v2(args, model, gradfreefun, train_loader, optimizer, dt=0.1, 
             tsteps=5, tback=2, tstart=0, physics_weight=1.0, 
             mean_weight=0.1, grad_clip=5.0, epoch=0):
    '''
    Training function v2 with improved hyperparameters for chaotic systems.
    
    Key improvements over v1:
    - Less aggressive gradient clipping (5.0 vs 1.0)
    - Higher mean conservation weight (0.1 vs 0.01)
    - Shorter default tback (2 vs 4-8)
    
    Args:
        args: arguments
        model: GraphFNO model
        gradfreefun: gradient-free physics loss calculator
        train_loader: training data loader
        optimizer: optimizer
        dt: time step
        tsteps: number of timesteps per sample (array)
        tback: backprop interval (array)
        tstart: timestep to start computing loss (array)
        physics_weight: weight for physics loss
        mean_weight: weight for mean conservation loss
        grad_clip: gradient clipping max norm (0 to disable)
        epoch: current epoch
    Returns:
        loss_total, physics_loss_total, mean_loss_total
    '''
    model.train()

    loss_total = 0
    physics_loss_total = 0
    mean_loss_total = 0
    num_batches = 0
    
    for batch_idx, input in enumerate(train_loader):

        input = input.to(args.device)   # torch.Size([256, 10, 512])
        
        # Store initial condition for mean conservation
        initial_condition = input[:, 0:1, :].clone()
        
        loss = 0
        physics_loss_batch = 0
        mean_loss_batch = 0
        
        batch = prep_input.make_input(input).to(args.device)
        optimizer.zero_grad()

        current_tsteps = tsteps[batch_idx]
        current_tback = int(tback[batch_idx])
        current_tstart = int(tstart[batch_idx])

        for i in range(current_tsteps):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)    # torch.Size([256, 512, 10])
            uPred = model(batch).permute(0, 2, 1)      # torch.Size([256, 1, 512])

            if i < current_tstart:
                # Warm-up phase: predict forward without loss
                input = input[:, -int(args.nic-1):, :].detach()  #torch.Size([256, 9, 512])
                input0 = uPred[:, 0, :].unsqueeze(1).detach()    # #torch.Size([256, 1, 512])
                input = torch.cat([input, input0], dim=1) # torch.Size([256, 10, 512])
                batch.x = input.permute(0, 2, 1)   # torch.Size([256, 512, 10])
            else:
                # Calculate physics loss (PDE residual)
                physics_loss = gradfreefun.loss(
                    input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1), 
                    batch.pos[0, :].unsqueeze(-1), 
                    uPred.permute(0, 2, 1), 
                    dt
                )
                
                # Mean conservation loss
                mean_loss = mean_conservation_loss(
                    uPred[:, 0:1, :], 
                    initial_condition
                )
                
                # Combined loss
                step_loss = physics_weight * physics_loss + mean_weight * mean_loss
                loss = loss + step_loss
                
                physics_loss_batch += physics_loss.item()
                mean_loss_batch += mean_loss.item()

                # Backprop through tback timesteps
                if (i + 1) % current_tback == 0:
                    loss.backward()
                    
                    # Gradient clipping (less aggressive than v1)
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    
                    optimizer.step()
                    optimizer.zero_grad()
                    
                    loss_total += loss.item()
                    loss = 0

                    input = input[:, -int(args.nic-1):, :].detach()
                    input0 = uPred[:, 0, :].unsqueeze(1).detach()
                    input = torch.cat([input, input0], dim=1)
                    batch.x = input.permute(0, 2, 1)
                else:
                    input0 = uPred[:, 0, :].unsqueeze(1)
                    input = torch.cat([input, input0], dim=1)
                    batch.x = input.permute(0, 2, 1)

        # Handle remaining loss if not divisible by tback
        if loss != 0 and isinstance(loss, torch.Tensor):
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            loss_total += loss.item()

        physics_loss_total += physics_loss_batch
        mean_loss_total += mean_loss_batch
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Mini-batch {batch_idx}/{len(train_loader)} "
                  f"({100*batch_idx/len(train_loader):.0f}%)")

    n = max(num_batches, 1)
    return loss_total / n, physics_loss_total / n, mean_loss_total / n


def test(args, model, test_loader, tstep=100):
    '''
    Tests the deterministic model
    Args:
        args (argparse): object with programs arguements
        model (PyTorch model): model to be tested
        test_loader (dataloader): dataloader with test cases
        tstep (int): number of timesteps to predict for
    Returns:
        u_out (torch.Tensor): [d x tstep x nel] predicted quantities
        u_target (torch.Tensor): [d x tstep x nel] respective target values
    '''
    model.eval()
    mb_size = int(len(test_loader.dataset)/len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)

    for bidx, (input0, uTarget0) in enumerate(test_loader):
        input = input0.to(args.device)
        u_out[bidx*mb_size:(bidx+1)*mb_size, 0, :] = input[:, 0]
        u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0.cpu()

        # Auto-regress
        batch = prep_input.make_input(input).to(args.device)

        for t_idx in range(tstep):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)
            u_out[bidx*mb_size:(bidx+1)*mb_size, t_idx+1, :] = uPred[:, 0].cpu()
            
            input = input[:, -int(args.nic-1):, :].detach()
            input0 = uPred[:, 0, :].unsqueeze(1).detach()
            input = torch.cat([input, input0], dim=1)
            batch.x = input.permute(0, 2, 1)

    return u_out, u_target


if __name__ == '__main__':

    # Parse arguments
    log_folder, path_model, path_image_test = create_log_folder('KS1D_time_varrying_v2')
    setup_logging(log_folder)
    
    args = parse_v2_args()
    
    with open(log_folder + "/args.txt", 'w') as args_file:
        json.dump(vars(args), args_file, indent=4)
    
    use_cuda = "cpu"
    if torch.cuda.is_available():
        use_cuda = "cuda"
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir = path_model
    args.pred_dir = path_image_test

    logging.info("=" * 60)
    logging.info("KS Training V2 - Improved for Chaotic Dynamics")
    logging.info("=" * 60)
    logging.info(f"Key improvements over v1:")
    logging.info(f"  - Gradient clipping: {args.grad_clip} (was 1.0)")
    logging.info(f"  - Mean conservation weight: {args.mean_weight} (was 0.01)")
    logging.info(f"  - Base tback: {args.tback_base} (was 4-8)")
    logging.info(f"  - No weight decay in optimizer")
    logging.info("=" * 60)
    logging.info(f"Torch device: {args.device}")
    logging.info('Arguments:')
    for key, value in vars(args).items():
        logging.info(f"  {key}: {value}")

    # Domain settings
    x0 = 0
    x1 = 22 * np.pi
    n = args.nel - 1
    x_f_train = 22 * torch.pi * torch.linspace(-n / 2, n / 2, n + 1) / n
    x_f_train = x_f_train.unsqueeze(-1).to(args.device)
    args.dx = (x1 - x0) / args.nel
  
    # Create training/testing loaders
    ksLoader = KSLoader()
    training_loader = ksLoader.createTrainingLoaderInitial(
        args.ntrain, x0, x1, args.nel, args.batch_size
    )
    
    test_cases = np.arange(1, 5 + 1e-8, 1).astype(int)
    testing_loader = ksLoader.createTestingLoader(
        args.data_dir, test_cases, batch_size=args.test_batch_size
    )

    # Create model
    model = GraphFNO(
        num_fourier_layers=4, 
        width=32, 
        N=args.nel,
        num_freq=24,
        device=args.device
    ).to(args.device)
    
    # Create optimizer WITHOUT weight decay (important for physics learning)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    
    # Learning rate schedulers
    scheduler_exp = ExponentialLR(optimizer, gamma=0.995)
    scheduler_plateau = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, verbose=True
    )

    # Load checkpoint if specified
    if args.epoch_start > 0:
        optimizer, scheduler_exp = model.loadModel(
            args.epoch_start, optimizer, scheduler_exp, file_dir=args.ckpt_dir
        )

    # Create gradient-free physics loss calculator
    gradfreefun = gradientfree(x_f_train)
    
    # Progressive dt schedule
    dtStep = 50
    dtArr = np.linspace(np.log10(args.dt)-3, np.log10(args.dt), dtStep)
    dtArr = 10**(dtArr)

    # Get hyperparameters
    physics_weight = args.physics_weight
    mean_weight = args.mean_weight
    grad_clip = args.grad_clip
    tback_base = args.tback_base

    logging.info(f"Loss weights: Physics={physics_weight}, Mean={mean_weight}")
    logging.info(f"Gradient clipping: {grad_clip}")

    # Best validation MSE for model saving
    best_val_mse = float('inf')

    logging.info("=" * 60)
    logging.info("Starting Training")
    logging.info("=" * 60)

    # ========== Epoch loop ============
    for epoch in range(args.epoch_start + 1, args.epochs + 1):
        
        # Get current dt
        dt = dtArr[min(epoch, dtArr.shape[0] - 1)]
        
        # Curriculum schedule
        if args.use_curriculum:
            min_steps, max_steps, tback_curr = curriculum_schedule_v2(epoch, args.epochs)
        else:
            min_steps, max_steps = 4, 1000
            tback_curr = tback_base
        
        # Number of timesteps to predict forward
        tsteps = np.random.randint(min_steps, max_steps + 1, len(training_loader))
        
        # Backprop interval (keep shorter for chaotic systems)
        tback = np.zeros(len(training_loader)) + tback_curr
        
        # Time-step to start training at (small random offset)
        tstart = (np.random.rand(tsteps.shape[0]) * tsteps - tsteps/4).astype(int)
        tstart = np.maximum(np.zeros(tsteps.shape[0]), tstart)
        
        # Train
        loss, physics_loss, mean_loss = train_v2(
            args, model, gradfreefun, training_loader, optimizer,
            dt, tsteps, tback, tstart, 
            physics_weight, mean_weight, grad_clip, epoch
        )
        logging.info(
            f"Epoch {epoch}: Total Loss: {loss:.5e}, "
            f"Physics: {physics_loss:.5e}, Mean: {mean_loss:.5e}, "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        # Update learning rate
        scheduler_exp.step()
        
        # Validation and plotting
        if epoch % args.plot_freq == 0:
            with torch.no_grad():
                uPred, uTarget = test(args, model, testing_loader, tstep=1000)
            
            test_mse = torch.mean((uPred - uTarget) ** 2) / torch.mean(uTarget ** 2)
            test_mse_val = test_mse.item()
            
            # Check mean drift (diagnostic for mean conservation)
            pred_mean_final = torch.mean(uPred[:, -1, :]).item()
            pred_mean_init = torch.mean(uPred[:, 0, :]).item()
            target_mean_final = torch.mean(uTarget[:, -1, :]).item()
            target_mean_init = torch.mean(uTarget[:, 0, :]).item()
            
            pred_mean_drift = pred_mean_final - pred_mean_init
            target_mean_drift = target_mean_final - target_mean_init
            
            logging.info("=" * 40)
            logging.info(f"Validation at Epoch {epoch}")
            logging.info(f"  Test MSE: {test_mse_val:.5e}")
            logging.info(f"  Pred Mean Drift: {pred_mean_drift:.4f} (should be ~0)")
            logging.info(f"  Target Mean Drift: {target_mean_drift:.4f}")
            logging.info("=" * 40)
            
            # Adjust LR based on validation
            scheduler_plateau.step(test_mse_val)
            
            # Plot standard predictions
            tTest = np.linspace(0, 1000 * dt, 1001)
            xTest = np.linspace(x0, x1, args.nel)
            plotPred_1(
                args, tTest, xTest, 
                uPred.detach().numpy(), uTarget.detach().numpy(), 
                test_mse, epoch
            )
            
            # Generate 8-panel chaos-aware statistics figure
            if epoch % args.stats_freq == 0 or epoch == args.epochs:
                logging.info("Generating 8-panel chaos-aware statistics figure...")
                uPred_np = uPred.detach().numpy()
                uTarget_np = uTarget.detach().numpy()
                L = x1 - x0  # Domain length
                
                # Compute and print global ensemble moments
                moments = compute_global_ensemble_moments(uTarget_np, uPred_np)
                print_moments_table(moments, logging)
                
                # Generate the 8-panel figure
                plot_8panel_statistics(
                    u_gt=uTarget_np,
                    u_pr=uPred_np,
                    t=tTest,
                    x=xTest,
                    L=L,
                    output_dir=args.pred_dir,
                    epoch=epoch,
                    ntest=uTarget_np.shape[0],
                    t0=None,
                    quantile_band=(0.1, 0.9)
                )
                logging.info(f"Saved 8-panel statistics figure to {args.pred_dir}")
            
            # Save best model
            if test_mse_val < best_val_mse:
                best_val_mse = test_mse_val
                best_model_path = os.path.join(args.ckpt_dir, 'torchSwagModel_best.pth')
                state = {
                    'epoch': epoch, 
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 
                    'scheduler': scheduler_exp.state_dict(),
                    'best_val_mse': best_val_mse
                }
                torch.save(state, best_model_path)
                logging.info(f"  New best model saved! MSE: {best_val_mse:.5e}")
            
        # Save checkpoint periodically
        if epoch % args.ckpt_freq == 0:
            model.saveModel(int(epoch), optimizer, scheduler_exp, file_dir=args.ckpt_dir)

    logging.info("=" * 60)
    logging.info("Training Complete!")
    logging.info(f"Best Validation MSE: {best_val_mse:.5e}")
    logging.info("=" * 60)
