'''
Kuramoto-Sivashinsky system model - VERSION 4
===
Back to basics approach based on analyzing what ACTUALLY worked.

Key insight: The ORIGINAL train_physics_KS_time_varrying.py worked best!
- Simple physics loss only (no mean, variance, spectral, energy losses)
- No gradient clipping
- tback = 2 always
- Random rollout lengths with simple formula

V2 and V3 FAILED because:
- Too many conflicting loss terms
- Gradient clipping hurt chaotic dynamics learning
- Curriculum learning was too conservative/complicated
- Extra regularizations destabilized training

V4 Strategy: Copy original working script + add:
1. 8-panel statistics plotting during validation
2. Clean code organization
3. That's it. Keep it simple.

The black spots in v3 came from the model not learning properly due to
conflicting gradients from multiple loss terms.
===
'''
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from utils.KS1D_time_varring.args import Parser
from utils.KS1D_time_varring.utils import mkdirs
from utils.KS1D_time_varring.ksLoader import KSLoader
from utils.KS1D_time_varring.post import plotPred, plotSamples, plotPred_1

from torch.optim.lr_scheduler import ExponentialLR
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


def train(args, model, gradfreefun, train_loader, optimizer, dt=0.1, tsteps=5, tback=2, tstart=0):
    '''
    Training function - EXACTLY as in the original working script.
    
    Simple physics loss only. No extra regularization.
    This is what worked before.
    
    Args:
        args: program arguments
        model: GraphFNO model
        gradfreefun: gradient-free physics loss calculator
        train_loader: training data loader
        optimizer: optimizer
        dt: time step
        tsteps: number of timesteps per sample (array)
        tback: backprop interval (array)
        tstart: timestep to start computing loss (array)
    Returns:
        loss_total, mse_total
    '''
    model.train()

    loss_total = 0
    mse_total = 0
    
    for batch_idx, input in enumerate(train_loader):
        input = input.to(args.device)
        loss = 0
        
        batch = prep_input.make_input(input).to(args.device)
        optimizer.zero_grad()

        for i in range(tsteps[batch_idx]):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)

            if i < tstart[batch_idx]:
                # Warm-up: predict forward without loss
                input = input[:, -int(args.nic-1):, :].detach()
                input0 = uPred[:, 0, :].unsqueeze(1).detach()
                input = torch.cat([input, input0], dim=1)
                batch.x = input.permute(0, 2, 1)
            else:
                # Calculate physics loss (PDE residual)
                # This is the ONLY loss - simple and effective
                log_joint = gradfreefun.loss(
                    input.permute(0, 2, 1)[:, :, -2].unsqueeze(-1),
                    batch.pos[0, :].unsqueeze(-1),
                    uPred.permute(0, 2, 1),
                    dt
                )
                loss = loss + log_joint
                loss_total = loss_total + loss.data.item()

                # Back-prop through tback timesteps
                if (i + 1) % tback[batch_idx] == 0:
                    loss.backward()
                    # NO gradient clipping - let the optimizer handle it naturally
                    loss = 0

                    optimizer.step()
                    optimizer.zero_grad()
                    input = input[:, -int(args.nic-1):, :].detach()
                    input0 = uPred[:, 0, :].unsqueeze(1).detach()
                    input = torch.cat([input, input0], dim=1)
                    batch.x = input.permute(0, 2, 1)
                else:
                    input0 = uPred[:, 0, :].unsqueeze(1)
                    input = torch.cat([input, input0], dim=1)
                    batch.x = input.permute(0, 2, 1)

        if batch_idx % 10 == 1:
            print(f"Epoch {epoch}, Mini-batch {batch_idx}/{len(train_loader)} "
                  f"({int(100*batch_idx/len(train_loader))}%)")

    return loss_total / len(train_loader), mse_total / len(train_loader)


def test(args, model, test_loader, tstep=100):
    '''
    Tests the deterministic model - EXACTLY as in original.
    No output clipping - the original worked fine without it.
    
    Args:
        args: program arguments
        model: model to test
        test_loader: test data loader
        tstep: number of timesteps to predict
    Returns:
        u_out, u_target
    '''
    model.eval()
    mb_size = int(len(test_loader.dataset) / len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), tstep + 1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep + 1, args.nel)

    for bidx, (input0, uTarget0) in enumerate(test_loader):
        input = input0.to(args.device)
        u_out[bidx*mb_size:(bidx+1)*mb_size, 0, :] = input[:, 0]
        u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0.cpu()

        # Auto-regress
        batch = prep_input.make_input(input).to(args.device)

        for t_idx in range(tstep):
            batch.x = input[:, -args.nic:, :].permute(0, 2, 1)
            uPred = model(batch).permute(0, 2, 1)
            u_out[bidx*mb_size:(bidx+1)*mb_size, t_idx + 1, :] = uPred[:, 0].cpu()
            
            input = input[:, -int(args.nic-1):, :].detach()
            input0 = uPred[:, 0, :].unsqueeze(1).detach()
            input = torch.cat([input, input0], dim=1)
            batch.x = input.permute(0, 2, 1)

    return u_out, u_target


if __name__ == '__main__':

    # Parse arguments - use original Parser, no extra args
    log_folder, path_model, path_image_test = create_log_folder('KS1D_time_varrying_v4')
    setup_logging(log_folder)
    
    args = Parser().parse()
    
    with open(log_folder + "/args.txt", 'w') as args_file:
        json.dump(vars(args), args_file, indent=4)
    
    use_cuda = "cpu"
    if torch.cuda.is_available():
        use_cuda = "cuda"
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.ckpt_dir = path_model
    args.pred_dir = path_image_test

    logging.info("=" * 60)
    logging.info("KS Training V4 - Back to Basics")
    logging.info("=" * 60)
    logging.info("Strategy: Use ORIGINAL working training approach")
    logging.info("  - Physics loss ONLY (no extra regularizations)")
    logging.info("  - NO gradient clipping")
    logging.info("  - tback = 2 always")
    logging.info("  - Original rollout length schedule")
    logging.info("  + Added: 8-panel statistics plotting")
    logging.info("=" * 60)
    logging.info(f"Torch device: {args.device}")
    logging.info('Arguments:')
    for key, value in vars(args).items():
        logging.info(f"  {key}: {value}")

    # Domain settings - EXACTLY as original
    x0 = 0
    x1 = 22 * np.pi
    n = args.nel - 1
    x_f_train = 22 * torch.pi * torch.linspace(-n / 2, n / 2, n + 1) / n
    x_f_train = x_f_train.unsqueeze(-1).to(args.device)
    args.dx = (x1 - x0) / args.nel
  
    # Create training/testing loaders - EXACTLY as original
    ksLoader = KSLoader()
    training_loader = ksLoader.createTrainingLoaderInitial(
        args.ntrain, x0, x1, args.nel, args.batch_size
    )
    
    test_cases = np.arange(1, 5 + 1e-8, 1).astype(int)
    testing_loader = ksLoader.createTestingLoader(
        args.data_dir, test_cases, batch_size=args.test_batch_size
    )

    # Create model - EXACTLY as original
    model = GraphFNO(
        num_fourier_layers=4, 
        width=32, 
        N=args.nel,
        num_freq=24,
        device=args.device
    ).to(args.device)
    
    # Create optimizer - EXACTLY as original (no weight decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    
    # Learning rate scheduler - EXACTLY as original
    scheduler = ExponentialLR(optimizer, gamma=0.995)

    # Load checkpoint if specified
    if args.epoch_start > 0:
        optimizer, scheduler = model.loadModel(
            args.epoch_start, optimizer, scheduler, file_dir=args.ckpt_dir
        )

    # Create gradient-free physics loss calculator
    gradfreefun = gradientfree(x_f_train)
    
    # Progressive dt schedule - EXACTLY as original
    dtStep = 50
    dtArr = np.linspace(np.log10(args.dt) - 3, np.log10(args.dt), dtStep)
    dtArr = 10 ** dtArr

    # Statistics frequency (new in v4)
    stats_freq = 50

    logging.info("=" * 60)
    logging.info("Starting Training")
    logging.info("=" * 60)

    # ========== Epoch loop - EXACTLY as original ==========
    for epoch in range(args.epoch_start + 1, args.epochs + 1):

        dt = dtArr[min(epoch, dtArr.shape[0] - 1)]
        
        # Number of timesteps - EXACTLY as original
        # This simple formula worked well!
        tsteps = np.random.randint(4, int(990 * min(epoch/100, 1) + 10), len(training_loader))
        
        # Back-prop interval - ALWAYS 2 (key insight)
        tback = np.zeros(len(training_loader)) + 2
        
        # Time-step to start training at - EXACTLY as original
        tstart = (np.random.rand(tsteps.shape[0]) * tsteps - tsteps/4).astype(int)
        tstart = np.maximum(np.zeros(tsteps.shape[0]), tstart)
        
        # Train network - simple, effective
        loss, mse = train(args, model, gradfreefun, training_loader, optimizer,
                         dt, tsteps, tback, tstart)
        logging.info(f"Epoch: {epoch}, Train Physics Loss: {loss:.5E}")

        # Update learning rate - EXACTLY as original
        if epoch < args.swag_start:
            scheduler.step()
        
        # Validation and plotting
        if epoch % args.plot_freq == 0:
            with torch.no_grad():
                uPred, uTarget = test(args, model, testing_loader, tstep=1000)
            
            test_mse = torch.mean((uPred - uTarget) ** 2) / torch.mean(uTarget ** 2)
            logging.info("Validation completed!")
            logging.info(f"Epoch: {epoch}, Loss: {loss:.5E}, Test MSE: {test_mse:.5E}")
            
            # Plot standard predictions
            tTest = np.linspace(0, 1000 * dt, 1001)
            xTest = np.linspace(x0, x1, args.nel)
            plotPred_1(
                args, tTest, xTest,
                uPred.detach().numpy(), uTarget.detach().numpy(),
                test_mse, epoch
            )
            
            # ===== NEW IN V4: 8-panel chaos-aware statistics =====
            if epoch % stats_freq == 0 or epoch == args.epochs:
                logging.info("Generating 8-panel chaos-aware statistics figure...")
                uPred_np = uPred.detach().numpy()
                uTarget_np = uTarget.detach().numpy()
                L = x1 - x0
                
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
            
        # Save checkpoint periodically
        if epoch % args.ckpt_freq == 0:
            model.saveModel(int(epoch), optimizer, scheduler, file_dir=args.ckpt_dir)

    logging.info("=" * 60)
    logging.info("Training Complete!")
    logging.info("=" * 60)
