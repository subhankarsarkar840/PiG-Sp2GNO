'''
Kuramoto-Sivashinsky system model - IMPROVED VERSION
===
Improvements over original:
1. Optional data-driven loss (supervised) combined with physics loss (disabled by default)
2. Curriculum learning with gradual increase in rollout steps
3. Mean conservation loss to prevent drift
4. Pushforward training for longer rollouts
5. Gradient clipping for stability
6. Validation-based learning rate scheduling
7. Multi-step backpropagation through longer sequences
8. Optional noise injection for robustness (disabled by default)
9. Chaos-aware 8-panel statistics figure during validation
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


def parse_improved_args():
    """
    Parse additional arguments for improved training script.
    """
    # First get base args from Parser
    base_parser = Parser()
    args, remaining = base_parser.parse_known_args()
    
    # Add improved training specific arguments
    improved_parser = argparse.ArgumentParser(description='Improved KS Training Options')
    improved_parser.add_argument('--use-data-loss', action='store_true', default=False,
                                  help='Enable data-driven (supervised) loss in addition to physics loss')
    improved_parser.add_argument('--data-weight', type=float, default=0.5,
                                  help='Weight for data-driven loss (only used if --use-data-loss is set)')
    improved_parser.add_argument('--use-noise', action='store_true', default=False,
                                  help='Enable noise injection during training for robustness')
    improved_parser.add_argument('--noise-schedule-max', type=float, default=0.02,
                                  help='Maximum noise level (only used if --use-noise is set)')
    improved_parser.add_argument('--mean-weight', type=float, default=0.01,
                                  help='Weight for mean conservation loss (default: 1.0)')
    improved_parser.add_argument('--physics-weight', type=float, default=1.0,
                                  help='Weight for physics (PDE residual) loss')
    
    improved_args, _ = improved_parser.parse_known_args(remaining)
    
    # Merge arguments
    for key, value in vars(improved_args).items():
        setattr(args, key, value)
    
    return args


def mean_conservation_loss(u_pred, u_initial):
    """
    Loss to enforce mean conservation from initial condition.
    
    Physics background:
    - KS equation: u_t + u*u_x + u_xx + nu*u_xxxx = 0
    - With periodic BCs, the spatial mean is conserved: d/dt <u> = 0
    - Therefore: <u(t)> = <u(0)> for all t
    
    In physics-informed training, we only have the initial condition.
    The prediction at any time should have the same spatial mean as the IC.
    
    Args:
        u_pred: predicted field [B, 1, N]
        u_initial: initial condition field [B, 1, N] (first timestep)
    Returns:
        mean conservation loss
    """
    pred_mean = torch.mean(u_pred, dim=-1)
    initial_mean = torch.mean(u_initial, dim=-1)
    
    return F.mse_loss(pred_mean, initial_mean)


def add_noise(input_tensor, noise_level=0.01):
    """
    Add small noise to input for robustness during training.
    """
    noise = torch.randn_like(input_tensor) * noise_level
    return input_tensor + noise


def train_hybrid(args, model, gradfreefun, train_loader, optimizer, dt=0.1, 
                 tsteps=5, tback=4, tstart=0, physics_weight=1.0, 
                 mean_weight=0.1, noise_level=0.0, epoch=0):
    '''
    Improved training with hybrid physics + data-driven loss.
    Key improvements:
    - Mean conservation loss
    - Longer backprop intervals (tback)
    - Optional noise injection
    - Gradient clipping
    
    Args:
        args: arguments
        model: GraphFNO model
        gradfreefun: gradient-free physics loss calculator
        train_loader: training data loader
        optimizer: optimizer
        dt: time step
        tsteps: number of timesteps per sample
        tback: backprop interval (larger = longer gradient flow)
        tstart: timestep to start computing loss
        physics_weight: weight for physics loss
        mean_weight: weight for mean conservation loss
        noise_level: noise level for input perturbation
        epoch: current epoch for curriculum
    Returns:
        loss_total: total loss
        physics_loss_total: physics component of loss
        mean_loss_total: mean conservation component
    '''
    model.train()

    loss_total = 0
    physics_loss_total = 0
    mean_loss_total = 0
    num_batches = 0
    
    for batch_idx, input in enumerate(train_loader):
        input = input.to(args.device)
        
        # Store the initial condition (first timestep) for mean conservation
        # This is the only "data" we have in physics-informed training
        initial_condition = input[:, 0:1, :].clone()
        
        # Optionally add noise for robustness
        if noise_level > 0:
            input = add_noise(input, noise_level)
        
        loss = 0
        physics_loss_batch = 0
        mean_loss_batch = 0
        
        batch = prep_input.make_input(input).to(args.device)
        optimizer.zero_grad()

        # Determine rollout length for this batch (curriculum)
        current_tsteps = tsteps[batch_idx]
        current_tback = int(tback[batch_idx])
        current_tstart = int(tstart[batch_idx])

        for i in range(current_tsteps):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)

            if i < current_tstart:
                # Warm-up: just predict forward without loss
                input = input[:, -int(args.nic-1):, :].detach()
                input0 = uPred[:, 0, :].unsqueeze(1).detach()
                input = torch.cat([input, input0], dim=1)
                batch.x = input.permute(0, 2, 1)
            else:
                # Calculate physics loss (PDE residual)
                physics_loss = gradfreefun.loss(
                    input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1), 
                    batch.pos[0, :].unsqueeze(-1), 
                    uPred.permute(0, 2, 1), 
                    dt
                )
                
                # Mean conservation loss: prediction should have same mean as IC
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
                    
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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


def train_with_data(args, model, gradfreefun, train_loader, supervised_loader, 
                    optimizer, dt=0.1, tsteps=5, tback=4, 
                    physics_weight=1.0, data_weight=0.1, mean_weight=0.1, epoch=0):
    '''
    Hybrid training with both physics loss and supervised data loss.
    Uses simulator data to guide training in addition to physics constraints.
    '''
    model.train()

    loss_total = 0
    physics_loss_total = 0
    data_loss_total = 0
    mean_loss_total = 0
    num_batches = 0
    
    # Get supervised data iterator
    supervised_iter = iter(supervised_loader)
    
    for batch_idx, input in enumerate(train_loader):
        input = input.to(args.device)
        
        # Try to get supervised batch
        try:
            sup_input, sup_target = next(supervised_iter)
        except StopIteration:
            supervised_iter = iter(supervised_loader)
            sup_input, sup_target = next(supervised_iter)
        
        sup_input = sup_input.to(args.device)
        sup_target = sup_target.to(args.device)
        
        optimizer.zero_grad()
        
        # ===== Physics-informed training on unsupervised data =====
        # Store initial condition for mean conservation
        initial_condition = input[:, 0:1, :].clone()
        
        batch = prep_input.make_input(input).to(args.device)
        physics_loss = torch.tensor(0.0, device=args.device)
        mean_loss = torch.tensor(0.0, device=args.device)
        
        current_tsteps = min(tsteps[batch_idx], 20)  # Cap for stability
        
        for i in range(current_tsteps):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)
            
            # Physics loss
            pl = gradfreefun.loss(
                input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1), 
                batch.pos[0, :].unsqueeze(-1), 
                uPred.permute(0, 2, 1), 
                dt
            )
            physics_loss = physics_loss + pl
            
            # Mean conservation: prediction should have same mean as IC
            ml = mean_conservation_loss(uPred[:, 0:1, :], initial_condition)
            mean_loss = mean_loss + ml
            
            # Roll forward
            input = input[:, -int(args.nic-1):, :].detach()
            input0 = uPred[:, 0, :].unsqueeze(1)
            input = torch.cat([input, input0], dim=1)
            batch.x = input.permute(0, 2, 1)
        
        physics_loss = physics_loss / current_tsteps
        mean_loss = mean_loss / current_tsteps
        
        # ===== Data-driven training on supervised data =====
        sup_batch = prep_input.make_input(sup_input).to(args.device)
        data_loss = torch.tensor(0.0, device=args.device)
        
        # Multi-step data loss
        sup_tsteps = min(10, sup_target.shape[1] - 1)  # Limit supervised steps
        
        for t in range(sup_tsteps):
            sup_batch.x = sup_input[:, -args.nic:, :].permute(0, 2, 1)
            sup_pred = model(sup_batch).permute(0, 2, 1)
            
            # MSE with ground truth
            target_t = sup_target[:, t+1, :].unsqueeze(1)
            dl = F.mse_loss(sup_pred[:, 0:1, :], target_t)
            data_loss = data_loss + dl
            
            # Roll forward with ground truth (teacher forcing for early epochs)
            # or with predictions (student forcing for later epochs)
            if epoch < 50:
                # Teacher forcing: use ground truth
                sup_input = sup_input[:, -int(args.nic-1):, :].detach()
                sup_input = torch.cat([sup_input, target_t.detach()], dim=1)
            else:
                # Student forcing: use predictions
                sup_input = sup_input[:, -int(args.nic-1):, :].detach()
                sup_input = torch.cat([sup_input, sup_pred[:, 0:1, :].detach()], dim=1)
            sup_batch.x = sup_input.permute(0, 2, 1)
        
        data_loss = data_loss / sup_tsteps
        
        # Combined loss
        total_loss = (physics_weight * physics_loss + 
                      data_weight * data_loss + 
                      mean_weight * mean_loss)
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        loss_total += total_loss.item()
        physics_loss_total += physics_loss.item()
        data_loss_total += data_loss.item()
        mean_loss_total += mean_loss.item()
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}/{len(train_loader)} "
                  f"Physics: {physics_loss.item():.4e}, Data: {data_loss.item():.4e}, "
                  f"Mean: {mean_loss.item():.4e}")

    n = max(num_batches, 1)
    return loss_total / n, physics_loss_total / n, data_loss_total / n, mean_loss_total / n


def test(args, model, test_loader, tstep=100):
    '''
    Tests the deterministic model
    '''
    model.eval()
    mb_size = int(len(test_loader.dataset) / len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), tstep + 1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep + 1, args.nel)

    with torch.no_grad():
        for bidx, (input0, uTarget0) in enumerate(test_loader):
            input = input0.to(args.device)
            u_out[bidx*mb_size:(bidx+1)*mb_size, 0, :] = input[:, 0]
            u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0.cpu()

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


def curriculum_schedule(epoch, max_epochs=500):
    """
    Curriculum learning schedule for rollout length and backprop interval.
    Gradually increases rollout length and backprop interval.
    """
    # Phase 1 (epoch 0-50): Short rollouts, learn basic dynamics
    # Phase 2 (epoch 50-150): Medium rollouts
    # Phase 3 (epoch 150-300): Long rollouts
    # Phase 4 (epoch 300+): Very long rollouts
    
    if epoch < 50:
        min_steps, max_steps = 4, 20
        tback = 4
    elif epoch < 150:
        min_steps, max_steps = 10, 100
        tback = 8
    elif epoch < 300:
        min_steps, max_steps = 50, 500
        tback = 16
    else:
        min_steps, max_steps = 100, 1000
        tback = 32
    
    return min_steps, max_steps, tback


def noise_schedule(epoch, max_epochs=500, max_noise=0.02):
    """
    Noise injection schedule - more noise early, less later.
    Args:
        epoch: current epoch
        max_epochs: total epochs
        max_noise: maximum noise level
    Returns:
        noise level for this epoch
    """
    if epoch < 100:
        return max_noise
    elif epoch < 200:
        return max_noise * 0.5
    else:
        return max_noise * 0.25


if __name__ == '__main__':

    # Setup logging
    log_folder, path_model, path_image_test = create_log_folder('KS1D_time_varrying_improved')
    setup_logging(log_folder)
    
    # Parse arguments (with improved training options)
    args = parse_improved_args()
    with open(log_folder + "/args.txt", 'w') as args_file:
        json.dump(vars(args), args_file, indent=4)
    
    use_cuda = "cpu"
    if torch.cuda.is_available():
        use_cuda = "cuda"
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir = path_model
    args.pred_dir = path_image_test

    logging.info("=" * 60)
    logging.info("IMPROVED KS Training with Curriculum Learning")
    logging.info("=" * 60)
    logging.info(f"Torch device: {args.device}")
    logging.info(f"Training mode: {'Physics + Data' if args.use_data_loss else 'Physics Only'}")
    logging.info(f"Noise injection: {'Enabled' if args.use_noise else 'Disabled'}")
    logging.info(f"Mean constraint: Conserve mean from initial condition (physics-based)")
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
    
    # Unsupervised physics training data (random initial conditions)
    training_loader = ksLoader.createTrainingLoaderInitial(
        args.ntrain, x0, x1, args.nel, args.batch_size
    )
    
    # Supervised data for hybrid training (only if explicitly requested)
    use_supervised = False
    supervised_loader = None
    
    if args.use_data_loss:
        try:
            supervised_cases = np.arange(1, min(20, args.ntrain) + 1).astype(int)
            supervised_loader = ksLoader.createTestingLoader(
                args.data_dir, supervised_cases, batch_size=args.batch_size, tmax=100
            )
            use_supervised = True
            logging.info(f"Loaded {len(supervised_cases)} supervised training cases")
        except Exception as e:
            logging.warning(f"Could not load supervised data: {e}")
            logging.info("Falling back to physics-only training")
            supervised_loader = None
            use_supervised = False
    else:
        logging.info("Training with physics-only loss (data-driven loss disabled)")
    
    # Validation data
    test_cases = np.arange(1, 6).astype(int)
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
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model parameters: {num_params:,}")
    
    # Optimizer with weight decay for regularization
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=1e-5
    )
    
    # Learning rate schedulers
    scheduler_exp = ExponentialLR(optimizer, gamma=0.99)
    scheduler_plateau = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, verbose=True
    )

    # Load checkpoint if resuming
    if args.epoch_start > 0:
        optimizer, _ = model.loadModel(
            args.epoch_start, optimizer, scheduler_exp, file_dir=args.ckpt_dir
        )

    # Physics loss calculator
    gradfreefun = gradientfree(x_f_train)
    
    # Time step progression (start small, increase gradually)
    dtStep = 100
    dtArr = np.linspace(np.log10(args.dt) - 2, np.log10(args.dt), dtStep)
    dtArr = 10 ** dtArr

    # Loss weights from arguments
    physics_weight = args.physics_weight
    data_weight = args.data_weight if use_supervised else 0.0
    mean_weight = args.mean_weight

    logging.info(f"Loss weights: Physics={physics_weight}, Data={data_weight}, Mean={mean_weight}")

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
        min_steps, max_steps, tback_base = curriculum_schedule(epoch, args.epochs)
        
        # Number of timesteps to predict forward (randomized within curriculum range)
        tsteps = np.random.randint(min_steps, max_steps + 1, len(training_loader))
        
        # Backprop interval (longer for better gradient flow)
        tback = np.zeros(len(training_loader)) + tback_base
        
        # Time-step to start training at (small warm-up)
        tstart = np.zeros(len(training_loader))
        
        # Noise level for this epoch (only if enabled)
        if args.use_noise:
            noise = noise_schedule(epoch, args.epochs, args.noise_schedule_max)
        else:
            noise = 0.0
        
        # Train
        if use_supervised and supervised_loader is not None:
            # Hybrid physics + data training
            loss, physics_loss, data_loss, mean_loss = train_with_data(
                args, model, gradfreefun, training_loader, supervised_loader,
                optimizer, dt, tsteps, tback, 
                physics_weight, data_weight, mean_weight, epoch
            )
            logging.info(
                f"Epoch {epoch}: Total Loss: {loss:.5e}, "
                f"Physics: {physics_loss:.5e}, Data: {data_loss:.5e}, "
                f"Mean: {mean_loss:.5e}, LR: {optimizer.param_groups[0]['lr']:.2e}"
            )
        else:
            # Physics-only training
            loss, physics_loss, mean_loss = train_hybrid(
                args, model, gradfreefun, training_loader, optimizer,
                dt, tsteps, tback, tstart, 
                physics_weight, mean_weight, noise, epoch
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
            
            # Check mean drift (diagnostic)
            pred_mean_drift = torch.mean(uPred[:, -1, :]) - torch.mean(uPred[:, 0, :])
            target_mean_drift = torch.mean(uTarget[:, -1, :]) - torch.mean(uTarget[:, 0, :])
            
            logging.info("=" * 40)
            logging.info(f"Validation at Epoch {epoch}")
            logging.info(f"  Test MSE: {test_mse_val:.5e}")
            logging.info(f"  Pred Mean Drift: {pred_mean_drift:.4f}")
            logging.info(f"  Target Mean Drift: {target_mean_drift:.4f}")
            logging.info("=" * 40)
            
            # Adjust LR based on validation
            scheduler_plateau.step(test_mse_val)
            
            # Plot
            tTest = np.linspace(0, 1000 * dt, 1001)
            xTest = np.linspace(x0, x1, args.nel)
            plotPred_1(
                args, tTest, xTest, 
                uPred.detach().numpy(), uTarget.detach().numpy(), 
                test_mse, epoch
            )
            
            # Generate 8-panel chaos-aware statistics figure (every 50 epochs)
            if epoch % 50 == 0 or epoch == args.epochs:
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
                # Save best model manually (saveModel doesn't support suffix)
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
