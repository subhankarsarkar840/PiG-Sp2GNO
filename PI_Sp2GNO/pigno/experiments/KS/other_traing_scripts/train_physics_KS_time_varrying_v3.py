'''
Kuramoto-Sivashinsky system model - IMPROVED VERSION 3
===
Fixes based on analysis of v2 results (epoch 500):

Observed Issues:
1. Mean drift: Mean → 0.6 (should stay ~0)
2. Spatial spectrum: k>4 has energy 10^-4 (should be ~10^-7)
3. Black spots in trajectories: Outliers/numerical instabilities
4. Trajectories become straight: Model collapses to low-variance state
5. Energy slightly increases at end: Insufficient high-k dissipation

Root Causes:
1. Mean conservation loss applied at each step independently may conflict with physics
2. MLS-based gradients may not capture 4th-order dissipation accurately
3. Curriculum pushes long rollouts too fast
4. No regularization for spectral content

Key Fixes in V3:
1. Use finite-difference based physics loss (loss_PDE_fd) instead of MLS
2. Add spectral regularization to penalize excess high-wavenumber energy
3. Add variance conservation loss to prevent trajectory collapse
4. More conservative curriculum schedule
5. Reduce mean conservation weight or make it adaptive
6. Add output clipping during inference to prevent outliers
7. Add energy conservation loss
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

from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau, CosineAnnealingWarmRestarts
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


def parse_v3_args():
    """
    Parse arguments for v3 training script with improved defaults.
    """
    base_parser = Parser()
    args, remaining = base_parser.parse_known_args()
    
    v3_parser = argparse.ArgumentParser(description='KS Training V3 Options')
    v3_parser.add_argument('--mean-weight', type=float, default=0.05,
                           help='Weight for mean conservation loss (default: 0.05, reduced from v2)')
    v3_parser.add_argument('--variance-weight', type=float, default=0.01,
                           help='Weight for variance conservation loss (default: 0.01)')
    v3_parser.add_argument('--spectral-weight', type=float, default=0.001,
                           help='Weight for spectral regularization loss (default: 0.001)')
    v3_parser.add_argument('--energy-weight', type=float, default=0.01,
                           help='Weight for energy conservation loss (default: 0.01)')
    v3_parser.add_argument('--physics-weight', type=float, default=1.0,
                           help='Weight for physics (PDE residual) loss')
    v3_parser.add_argument('--grad-clip', type=float, default=10.0,
                           help='Gradient clipping max norm (default: 10.0, less aggressive)')
    v3_parser.add_argument('--tback-base', type=int, default=2,
                           help='Base backprop interval (default: 2)')
    v3_parser.add_argument('--use-fd-loss', action='store_true', default=False,
                           help='Use finite-difference based physics loss (more accurate)')
    v3_parser.add_argument('--output-clip', type=float, default=5.0,
                           help='Clip output values during inference to prevent outliers')
    v3_parser.add_argument('--stats-freq', type=int, default=50,
                           help='Frequency of 8-panel statistics plots (default: 50)')
    
    v3_args, _ = v3_parser.parse_known_args(remaining)
    
    for key, value in vars(v3_args).items():
        setattr(args, key, value)
    
    return args


def mean_conservation_loss(u_pred, u_initial):
    """
    Loss to enforce mean conservation from initial condition.
    For KS with periodic BCs: d/dt <u> = 0, so <u(t)> = <u(0)>
    
    Args:
        u_pred: predicted field [B, 1, N]
        u_initial: initial condition field [B, 1, N]
    Returns:
        mean conservation loss
    """
    pred_mean = torch.mean(u_pred, dim=-1)
    initial_mean = torch.mean(u_initial, dim=-1)
    return F.mse_loss(pred_mean, initial_mean)


def variance_conservation_loss(u_pred, u_prev, tolerance=0.1):
    """
    Soft variance conservation loss to prevent trajectory collapse.
    
    KS dynamics maintain approximately constant variance in the chaotic regime.
    This loss prevents the model from collapsing to low-variance steady states.
    
    Args:
        u_pred: predicted field [B, 1, N]
        u_prev: previous timestep field [B, 1, N] (use IC or previous prediction)
        tolerance: allowed fractional change in variance
    Returns:
        variance conservation loss (only penalizes if variance drops significantly)
    """
    pred_var = torch.var(u_pred, dim=-1)
    prev_var = torch.var(u_prev, dim=-1)
    
    # Only penalize if variance drops by more than tolerance
    var_ratio = pred_var / (prev_var + 1e-8)
    
    # Soft penalty: penalize when var_ratio < (1 - tolerance)
    # i.e., when variance drops by more than tolerance fraction
    penalty = F.relu(1.0 - tolerance - var_ratio)
    
    return torch.mean(penalty ** 2)


def spectral_regularization_loss(u_pred, cutoff_ratio=0.3):
    """
    Penalize excess energy in high wavenumbers.
    
    KS equation has strong dissipation at high k due to the ν∂⁴u/∂x⁴ term.
    The spectrum should decay rapidly for k > k_cutoff.
    
    Args:
        u_pred: predicted field [B, 1, N]
        cutoff_ratio: fraction of wavenumbers considered "high" (default: 0.3)
    Returns:
        spectral regularization loss
    """
    # FFT of the prediction
    u_fft = torch.fft.rfft(u_pred, dim=-1)
    power_spectrum = torch.abs(u_fft) ** 2
    
    n_freq = power_spectrum.shape[-1]
    cutoff_idx = int(n_freq * (1 - cutoff_ratio))
    
    # Energy in high wavenumbers (should be small)
    high_k_energy = torch.mean(power_spectrum[..., cutoff_idx:])
    # Energy in low wavenumbers (reference scale)
    low_k_energy = torch.mean(power_spectrum[..., :cutoff_idx]) + 1e-8
    
    # Penalize when high-k energy is too large relative to low-k
    # Target: high_k / low_k should be small (< 0.01 typically)
    ratio = high_k_energy / low_k_energy
    
    return F.relu(ratio - 0.01)  # Only penalize if ratio > 1%


def energy_conservation_loss(u_pred, u_prev):
    """
    Soft energy conservation loss.
    
    KS energy is not strictly conserved but should not grow unboundedly.
    This prevents energy accumulation.
    
    Args:
        u_pred: predicted field [B, 1, N]
        u_prev: previous timestep field [B, 1, N]
    Returns:
        energy loss (penalizes energy increase)
    """
    pred_energy = torch.mean(u_pred ** 2, dim=-1)
    prev_energy = torch.mean(u_prev ** 2, dim=-1)
    
    # Only penalize if energy increases significantly
    energy_increase = F.relu(pred_energy - 1.1 * prev_energy)
    
    return torch.mean(energy_increase)


def curriculum_schedule_v3(epoch, total_epochs):
    """
    More conservative curriculum learning schedule.
    
    Key insight: Chaotic systems need careful handling.
    Push long rollouts more slowly than v2.
    
    Args:
        epoch: current epoch
        total_epochs: total number of epochs
    Returns:
        min_steps, max_steps, tback
    """
    progress = epoch / total_epochs
    
    if progress < 0.3:
        # Phase 1: Short rollouts (epochs 1-30%)
        # Stay here longer than v2
        min_steps, max_steps = 4, 30
        tback = 2
    elif progress < 0.6:
        # Phase 2: Medium rollouts (epochs 30-60%)
        min_steps, max_steps = 15, 150
        tback = 2
    elif progress < 0.85:
        # Phase 3: Longer rollouts (epochs 60-85%)
        min_steps, max_steps = 50, 400
        tback = 2  # Keep tback=2 throughout (key insight from original script)
    else:
        # Phase 4: Full rollouts (epochs 85-100%)
        min_steps, max_steps = 100, 800
        tback = 2  # Never increase tback for chaotic systems
    
    return min_steps, max_steps, tback


def train_v3(args, model, gradfreefun, train_loader, optimizer, dt=0.1, 
             tsteps=5, tback=2, tstart=0, physics_weight=1.0, 
             mean_weight=0.05, variance_weight=0.01, spectral_weight=0.001,
             energy_weight=0.01, grad_clip=10.0, use_fd_loss=True, epoch=0):
    '''
    Training function v3 with comprehensive fixes for chaotic dynamics.
    
    Key improvements over v2:
    - Finite-difference based physics loss (more accurate derivatives)
    - Variance conservation to prevent collapse
    - Spectral regularization to enforce proper high-k dissipation
    - Energy conservation to prevent blowup
    - More conservative gradient clipping
    - Always tback=2 (key insight from original working script)
    '''
    model.train()

    loss_total = 0
    physics_loss_total = 0
    mean_loss_total = 0
    var_loss_total = 0
    spectral_loss_total = 0
    energy_loss_total = 0
    num_batches = 0
    
    for batch_idx, input in enumerate(train_loader):
        input = input.to(args.device)
        
        # Store initial condition for conservation losses
        initial_condition = input[:, 0:1, :].clone()
        
        loss = 0
        physics_loss_batch = 0
        mean_loss_batch = 0
        var_loss_batch = 0
        spectral_loss_batch = 0
        energy_loss_batch = 0
        
        batch = prep_input.make_input(input).to(args.device)
        optimizer.zero_grad()

        current_tsteps = tsteps[batch_idx]
        current_tback = int(tback[batch_idx])
        current_tstart = int(tstart[batch_idx])
        
        # Track previous prediction for variance/energy losses
        u_prev = initial_condition.clone()

        for i in range(current_tsteps):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)

            if i < current_tstart:
                # Warm-up phase: predict forward without loss
                input = input[:, -int(args.nic-1):, :].detach()
                input0 = uPred[:, 0, :].unsqueeze(1).detach()
                input = torch.cat([input, input0], dim=1)
                batch.x = input.permute(0, 2, 1)
                u_prev = uPred[:, 0:1, :].detach()
            else:
                # ===== Physics Loss =====
                if use_fd_loss:
                    # Use finite-difference based loss (more accurate)
                    physics_loss = gradfreefun.loss_PDE_fd(
                        input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1), 
                        batch.pos[0, :].unsqueeze(-1), 
                        uPred.permute(0, 2, 1), 
                        dt
                    )
                else:
                    # Use MLS-based loss
                    physics_loss = gradfreefun.loss(
                        input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1), 
                        batch.pos[0, :].unsqueeze(-1), 
                        uPred.permute(0, 2, 1), 
                        dt
                    )
                
                # ===== Mean Conservation Loss =====
                mean_loss = mean_conservation_loss(
                    uPred[:, 0:1, :], 
                    initial_condition
                )
                
                # ===== Variance Conservation Loss =====
                var_loss = variance_conservation_loss(
                    uPred[:, 0:1, :],
                    u_prev
                )
                
                # ===== Spectral Regularization Loss =====
                spectral_loss = spectral_regularization_loss(
                    uPred[:, 0:1, :]
                )
                
                # ===== Energy Conservation Loss =====
                energy_loss_step = energy_conservation_loss(
                    uPred[:, 0:1, :],
                    u_prev
                )
                
                # Combined loss
                step_loss = (physics_weight * physics_loss + 
                            mean_weight * mean_loss +
                            variance_weight * var_loss +
                            spectral_weight * spectral_loss +
                            energy_weight * energy_loss_step)
                loss = loss + step_loss
                
                physics_loss_batch += physics_loss.item()
                mean_loss_batch += mean_loss.item()
                var_loss_batch += var_loss.item()
                spectral_loss_batch += spectral_loss.item()
                energy_loss_batch += energy_loss_step.item()
                
                # Update previous prediction
                u_prev = uPred[:, 0:1, :].detach()

                # Backprop through tback timesteps
                if (i + 1) % current_tback == 0:
                    loss.backward()
                    
                    # Less aggressive gradient clipping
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
        var_loss_total += var_loss_batch
        spectral_loss_total += spectral_loss_batch
        energy_loss_total += energy_loss_batch
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Mini-batch {batch_idx}/{len(train_loader)} "
                  f"({100*batch_idx/len(train_loader):.0f}%)")

    n = max(num_batches, 1)
    return (loss_total / n, physics_loss_total / n, mean_loss_total / n,
            var_loss_total / n, spectral_loss_total / n, energy_loss_total / n)


def test_v3(args, model, test_loader, tstep=100, output_clip=5.0):
    '''
    Tests the deterministic model with optional output clipping.
    
    Output clipping prevents outliers (black spots) from accumulating
    during long autoregressive rollouts.
    
    Args:
        args: arguments
        model: model to be tested
        test_loader: dataloader with test cases
        tstep: number of timesteps to predict for
        output_clip: clip output values to [-clip, clip]
    Returns:
        u_out, u_target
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
            
            # Optional output clipping to prevent outliers
            if output_clip > 0:
                uPred = torch.clamp(uPred, -output_clip, output_clip)
            
            u_out[bidx*mb_size:(bidx+1)*mb_size, t_idx+1, :] = uPred[:, 0].cpu()
            
            input = input[:, -int(args.nic-1):, :].detach()
            input0 = uPred[:, 0, :].unsqueeze(1).detach()
            input = torch.cat([input, input0], dim=1)
            batch.x = input.permute(0, 2, 1)

    return u_out, u_target


if __name__ == '__main__':

    # Parse arguments
    log_folder, path_model, path_image_test = create_log_folder('KS1D_time_varrying_v3')
    setup_logging(log_folder)
    
    args = parse_v3_args()
    
    with open(log_folder + "/args.txt", 'w') as args_file:
        json.dump(vars(args), args_file, indent=4)
    
    use_cuda = "cpu"
    if torch.cuda.is_available():
        use_cuda = "cuda"
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir = path_model
    args.pred_dir = path_image_test

    logging.info("=" * 60)
    logging.info("KS Training V3 - Comprehensive Fixes for Chaotic Dynamics")
    logging.info("=" * 60)
    logging.info("Fixes based on v2 analysis:")
    logging.info("  1. FD-based physics loss (more accurate derivatives)")
    logging.info("  2. Variance conservation (prevent trajectory collapse)")
    logging.info("  3. Spectral regularization (enforce high-k dissipation)")
    logging.info("  4. Energy conservation (prevent blowup)")
    logging.info("  5. Output clipping during inference (prevent outliers)")
    logging.info("  6. More conservative curriculum")
    logging.info("  7. Always tback=2 (from original working script)")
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
    
    # Create optimizer WITHOUT weight decay
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    
    # Learning rate schedulers
    scheduler_exp = ExponentialLR(optimizer, gamma=0.995)
    scheduler_plateau = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30, verbose=True,
        min_lr=1e-6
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
    variance_weight = args.variance_weight
    spectral_weight = args.spectral_weight
    energy_weight = args.energy_weight
    grad_clip = args.grad_clip
    use_fd_loss = args.use_fd_loss
    output_clip = args.output_clip

    logging.info("=" * 60)
    logging.info("Loss Weights:")
    logging.info(f"  Physics: {physics_weight}")
    logging.info(f"  Mean conservation: {mean_weight}")
    logging.info(f"  Variance conservation: {variance_weight}")
    logging.info(f"  Spectral regularization: {spectral_weight}")
    logging.info(f"  Energy conservation: {energy_weight}")
    logging.info(f"Gradient clipping: {grad_clip}")
    logging.info(f"Use FD-based loss: {use_fd_loss}")
    logging.info(f"Output clipping: {output_clip}")
    logging.info("=" * 60)

    # Best validation MSE for model saving
    best_val_mse = float('inf')

    logging.info("Starting Training")
    logging.info("=" * 60)

    # ========== Epoch loop ============
    for epoch in range(args.epoch_start + 1, args.epochs + 1):
        
        # Get current dt
        dt = dtArr[min(epoch, dtArr.shape[0] - 1)]
        
        # Conservative curriculum schedule
        min_steps, max_steps, tback_curr = curriculum_schedule_v3(epoch, args.epochs)
        
        # Number of timesteps to predict forward
        tsteps = np.random.randint(min_steps, max_steps + 1, len(training_loader))
        
        # Backprop interval (ALWAYS short for chaotic systems)
        tback = np.zeros(len(training_loader)) + tback_curr
        
        # Time-step to start training at
        tstart = (np.random.rand(tsteps.shape[0]) * tsteps - tsteps/4).astype(int)
        tstart = np.maximum(np.zeros(tsteps.shape[0]), tstart)
        
        # Train
        (loss, physics_loss, mean_loss, 
         var_loss, spectral_loss, energy_loss) = train_v3(
            args, model, gradfreefun, training_loader, optimizer,
            dt, tsteps, tback, tstart, 
            physics_weight, mean_weight, variance_weight, 
            spectral_weight, energy_weight, grad_clip, use_fd_loss, epoch
        )
        
        logging.info(
            f"Epoch {epoch}: Loss={loss:.4e}, Phys={physics_loss:.4e}, "
            f"Mean={mean_loss:.4e}, Var={var_loss:.4e}, "
            f"Spec={spectral_loss:.4e}, E={energy_loss:.4e}, "
            f"LR={optimizer.param_groups[0]['lr']:.2e}"
        )

        # Update learning rate
        scheduler_exp.step()
        
        # Validation and plotting
        if epoch % args.plot_freq == 0:
            with torch.no_grad():
                uPred, uTarget = test_v3(
                    args, model, testing_loader, tstep=1000, 
                    output_clip=output_clip
                )
            
            test_mse = torch.mean((uPred - uTarget) ** 2) / torch.mean(uTarget ** 2)
            test_mse_val = test_mse.item()
            
            # Diagnostic: Check mean, variance, energy drift
            pred_mean_init = torch.mean(uPred[:, 0, :]).item()
            pred_mean_final = torch.mean(uPred[:, -1, :]).item()
            target_mean_init = torch.mean(uTarget[:, 0, :]).item()
            target_mean_final = torch.mean(uTarget[:, -1, :]).item()
            
            pred_var_init = torch.var(uPred[:, 0, :]).item()
            pred_var_final = torch.var(uPred[:, -1, :]).item()
            target_var_init = torch.var(uTarget[:, 0, :]).item()
            target_var_final = torch.var(uTarget[:, -1, :]).item()
            
            pred_energy_init = torch.mean(uPred[:, 0, :] ** 2).item()
            pred_energy_final = torch.mean(uPred[:, -1, :] ** 2).item()
            
            logging.info("=" * 50)
            logging.info(f"Validation at Epoch {epoch}")
            logging.info(f"  Test MSE: {test_mse_val:.5e}")
            logging.info(f"  Mean: init={pred_mean_init:.4f}, final={pred_mean_final:.4f}, "
                        f"drift={pred_mean_final - pred_mean_init:.4f} "
                        f"(target drift={target_mean_final - target_mean_init:.4f})")
            logging.info(f"  Variance: init={pred_var_init:.4f}, final={pred_var_final:.4f} "
                        f"(target: {target_var_init:.4f} -> {target_var_final:.4f})")
            logging.info(f"  Energy: init={pred_energy_init:.4f}, final={pred_energy_final:.4f}")
            logging.info("=" * 50)
            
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
                L = x1 - x0
                
                moments = compute_global_ensemble_moments(uTarget_np, uPred_np)
                print_moments_table(moments, logging)
                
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
