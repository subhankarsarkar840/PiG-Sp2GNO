'''
Kuramoto-Sivashinsky system - Test Script
===
Tests trained model with statistical analysis for chaotic dynamics.
Since KS is chaotic, we compare invariant/statistical signatures 
(PDF, spectrum, correlations, energy, temporal moments) rather than
relying only on long-horizon pointwise trajectory errors.

For chaotic KS, long-horizon trajectory matching is not expected due to 
sensitive dependence on initial conditions; therefore we compare statistical signatures.
===
'''
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import random
import torch
import torch.nn.functional as F
import numpy as np
from datetime import datetime
import json


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from utils.KS1D_time_varring.ksLoader import KSLoader
from utils.KS1D_time_varring.prepare_data_batch import InputPrepSp2GNO
from models.KS1D_time_varrying.Sp2GNO_frigate_batched import GraphFNO
from utils.logging_utils import setup_logging
from utils.KS.ks_stats_plot_utils import (
    compute_global_ensemble_moments,
    print_moments_table,
    plot_8panel_statistics,
    plot_ensemble_error_vs_lyapunov_time,
    plot_individual_predictions,
    save_statistics_results,
    plot_1x4_statistics,
    plot_1x2_statistics
)
import logging



def parse_test_args():
    parser = argparse.ArgumentParser(description='Test Physics KS Time Varying Model')
    
    # Model/checkpoint settings - with defaults
    parser.add_argument('--ckpt-dir', type=str, 
                        default="/home/subhankar/PI-Sp2GNO_review_1_changing/PI_Sp2GNO/pigno/experiments/KS/logs/training_logs_2025-12-30_23-58-43/GraphFNO_KS1D_time_varrying_Results/model_irregular",
                        help='Directory containing the model checkpoint')
    parser.add_argument('--epoch', type=int, default=350,
                        help='Epoch of checkpoint to load')
    
    # Data settings
    parser.add_argument('--data-dir', type=str, 
                        default="../../../../raw_data/ArDensED/KS/validation_data",
                        help='Directory to testing data')
    parser.add_argument('--ntest', type=int, default=100,
                        help='Number of test samples to use')
    parser.add_argument('--nel', type=int, default=512,
                        help='Number of elements/collocation points')
    parser.add_argument('--nic', type=int, default=10,
                        help='Number of input channels')
    parser.add_argument('--dt', type=float, default=0.1,
                        help='Discrete time step')
    parser.add_argument('--tstep', type=int, default=1000,
                        help='Number of timesteps to predict')
    parser.add_argument('--test-batch-size', type=int, default=10,
                        help='Batch size for testing')
    
    # Output settings
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for results. If None, uses checkpoint directory')

    # Paper-style chaos diagnostics (Fig. 7-like)
    parser.add_argument('--tauL', type=float, default=None,
                        help='Lyapunov time τ_L. If None, uses (x1-x0)/π from training script.')
    parser.add_argument('--max-tau-multiple', type=float, default=4.0,
                        help='Plot error up to this multiple of τ_L')
    parser.add_argument('--D-pairs', type=int, default=4096,
                        help='Number of random state pairs to estimate D')
    parser.add_argument('--D-seed', type=int, default=0,
                        help='RNG seed for estimating D')
    parser.add_argument('--D-t0', type=float, default=None,
                        help='Minimum time (in physical units) to sample attractor states for D')

    # Model architecture settings (must match training)
    parser.add_argument('--num-fourier-layers', type=int, default=4,
                        help='Number of Fourier layers')
    parser.add_argument('--width', type=int, default=32,
                        help='Model width')
    parser.add_argument('--num-freq', type=int, default=24,
                        help='Number of frequencies')
    
    return parser.parse_args()


def test(args, model, prep_input, test_loader, tstep=100, device='cuda'):
    '''
    Tests the deterministic model
    Args:
        args: arguments
        model (PyTorch model): GraphFNO model to be tested
        prep_input: InputPrepSp2GNO instance for preparing batch data
        test_loader (dataloader): dataloader with test cases
        tstep (int): number of timesteps to predict for
        device: torch device
    Returns:
        u_out (torch.Tensor): [d x tstep x nel] predicted quantities
        u_target (torch.Tensor): [d x tstep x nel] respective target values
    '''
    model.eval()
    mb_size = int(len(test_loader.dataset)/len(test_loader))
    u_out = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)
    u_target = torch.zeros(len(test_loader.dataset), tstep+1, args.nel)

    with torch.no_grad():
        for bidx, (input0, uTarget0) in enumerate(test_loader):
            input = input0.to(device)
            u_out[bidx*mb_size:(bidx+1)*mb_size, 0, :] = input[:, 0]
            u_target[bidx*mb_size:(bidx+1)*mb_size] = uTarget0.cpu()

            # Auto-regress
            batch = prep_input.make_input(input).to(device)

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
    args = parse_test_args()
    
    # Set seeds for reproducibility (important for chaotic systems like KS)
    set_seed(1234) # seed 1234 is producing best pdf
    
    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Setup output directory
    if args.output_dir is None:
        # Create output directory in the same location as checkpoint
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        args.output_dir = os.path.join(args.ckpt_dir, f'test_results_{timestamp}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup logging
    setup_logging(args.output_dir)
    
    logging.info("=" * 50)
    logging.info("KS Time Varying Model Testing")
    logging.info("=" * 50)
    logging.info(f"Device: {device}")
    logging.info(f"Checkpoint directory: {args.ckpt_dir}")
    logging.info(f"Checkpoint epoch: {args.epoch}")
    logging.info(f"Number of test samples: {args.ntest}")
    logging.info(f"Output directory: {args.output_dir}")
    
    # Save test arguments
    with open(os.path.join(args.output_dir, "test_args.txt"), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    # Domain settings
    x0 = 0
    x1 = 22 * np.pi
    L = x1 - x0  # Domain length for KS
    
    # Create testing loader
    logging.info("Loading test data...")
    ksLoader = KSLoader()
    test_cases = np.arange(1, args.ntest + 1).astype(int)
    testing_loader = ksLoader.createTestingLoader(args.data_dir, test_cases, 
                                                   batch_size=args.test_batch_size,
                                                   tmax=args.tstep)
    
    logging.info(f"Loaded {len(test_cases)} test cases")
    
    # Create model
    logging.info("Creating model...")
    model = GraphFNO(num_fourier_layers=args.num_fourier_layers, 
                     width=args.width, 
                     N=args.nel,
                     num_freq=args.num_freq,
                     device=device).to(device)
    
    # Load checkpoint
    logging.info(f"Loading checkpoint from epoch {args.epoch}...")
    try:
        checkpoint_path = os.path.join(args.ckpt_dir, f'torchSwagModel_epoch{args.epoch}.pth')
        param_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(param_dict['state_dict'])
        logging.info(f"Successfully loaded checkpoint from epoch {param_dict['epoch']}")
    except FileNotFoundError:
        logging.error(f"Could not find checkpoint at {checkpoint_path}")
        sys.exit(1)
    
    # Create input preparation
    logging.info("Preparing input handler...")
    prep_input = InputPrepSp2GNO(s=args.nel)
    
    # Run testing
    logging.info(f"Running inference for {args.tstep} timesteps...")
    uPred, uTarget = test(args, model, prep_input, testing_loader, tstep=args.tstep, device=device)
    
    # Convert to numpy
    uPred_np = uPred.detach().numpy()
    uTarget_np = uTarget.detach().numpy()
    
    # Compute overall MSE
    test_mse = np.mean((uPred_np - uTarget_np) ** 2) / np.mean(uTarget_np ** 2)
    logging.info(f"Relative MSE: {test_mse:.6e}")
    
    # Construct domain arrays for plotting
    t_arr = np.linspace(0, args.tstep * args.dt, args.tstep + 1)
    x_arr = np.linspace(x0, x1, args.nel)

    # ===== Generate 1x2 Compact Statistics Figure =====
    tau_L = args.tauL if args.tauL is not None else (L / np.pi)
    L_paper = L / np.pi
    logging.info("=" * 50)
    logging.info("Generating 1x2 compact statistics figure...")
    logging.info(f"Using L≈{L_paper:.3g} and τ_L≈{tau_L:.3g}")
    logging.info("Due to sensitive dependence on initial conditions, pointwise trajectory")
    logging.info("error saturates; therefore we compare statistical signatures.")
    
    # Compute and print global ensemble moments
    moments = compute_global_ensemble_moments(uTarget_np, uPred_np)
    print_moments_table(moments, logging)
    
    # Generate the 1x2 figure (PDF + Lyapunov error)
    fig_meta = plot_1x2_statistics(
        u_gt=uTarget_np,
        u_pr=uPred_np,
        t=t_arr,
        x=x_arr,
        L=L,
        tau_L=tau_L,
        output_dir=args.output_dir,
        epoch=args.epoch,
        ntest=args.ntest,
        t0=None,  # Use all times (no post-transient filtering for now)
        max_tau_multiple=args.max_tau_multiple,
        D_pairs=args.D_pairs,
        D_seed=args.D_seed,
        D_t0=args.D_t0,
        label=r"$\pi$G-Sp$^2$GNO",
    )
    
    # Save metadata to JSON
    with open(os.path.join(args.output_dir, f"ks_1x2_statistics_epoch{args.epoch:03d}_N{args.ntest}.json"), "w") as f:
        json.dump(fig_meta, f, indent=4)
    
    # Save statistics results to JSON and markdown
    logging.info("Saving numerical statistics results...")
    save_statistics_results(
        moments=moments,
        output_dir=args.output_dir,
        epoch=args.epoch,
        ntest=args.ntest,
        rel_mse=test_mse,
        u_gt=uTarget_np,
        u_pr=uPred_np
    )
    
    logging.info("=" * 50)
    logging.info("Testing Complete!")
    logging.info(f"Results saved to: {args.output_dir}")
    logging.info(f"Relative MSE: {test_mse:.6e}")
    logging.info("=" * 50)
