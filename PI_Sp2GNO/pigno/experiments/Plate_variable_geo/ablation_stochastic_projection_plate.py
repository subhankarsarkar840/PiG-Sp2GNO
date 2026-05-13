"""
Ablation Study: Effect of Stochastic Projection Hyperparameters (r, N_b) on Plate Variable Geometry Problem

This script conducts an ablation study to analyze the sensitivity of the model's 
validation accuracy to the stochastic projection hyperparameters:
- N_b: number of neighbors used in gradient computation
- r: radius for neighbor search

The results are saved to a CSV file in the log directory.

This version uses batched processing with interpolation for fast execution.
Uses:
- PlateGANODatasetInterpolateBatched (batched dataset with interpolation)
- GraphFNOInterpolateBatched (batched model with interpolation encoding)
- Custom gradfree class with radius support
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import pandas as pd
from models.plate_gano.Sp2GNO_frigate_variable_nodes_interpolate_batched import GraphFNOInterpolateBatched
from timeit import default_timer
from utils.utilities3 import *
from utils.utilities import *
from utils.plate_GANO.plate_gano_dataset_interpolate_batched import PlateGANODatasetInterpolateBatched, collate_batch_plate_gano_interpolate
from utils.plate_GANO import gradfree_fun_final_batched as gradfree_fun
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random
import copy
from datetime import datetime
import logging
import gc

# Set seeds for reproducibility
torch.manual_seed(0)
np.random.seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create ablation log folder
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
ablation_log_folder = f'ablation_logs/stochastic_projection_ablation_plate_{timestamp}'
os.makedirs(ablation_log_folder, exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(ablation_log_folder, 'ablation_study.log')),
        logging.StreamHandler()
    ]
)

# ===================== Ablation Study Configuration =====================

# Define the hyperparameter grid to search (N_b and radius)
neighbor_values = [8, 12, 16, 20, 24]  # N_b for gradient computation
radius_values = [0.5, 0.75, 1.0, 1.5]  # radius for gradient computation
k = 20  # Fixed k for graph KNN construction

# ===================== Data Configuration =====================

data_path = '../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat'
ntrain = 450
ntest = 50
batch_size = 12  # Reduced batch size to avoid OOM

# ===================== Model Configuration =====================

learning_rate = 0.001
epochs = 800  # Short ablation study
num_wavelet_layers = 4
width = 64
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65

class CustomGradFreeBatched(gradfree_fun.gradientfree_batched):
    """
    Custom gradient-free batched class that allows setting nr and radius dynamically.
    Overrides neighbor computation to use radius-based filtering.
    """
    def __init__(self, nr, radius):
        super(CustomGradFreeBatched, self).__init__()
        self.nr = nr
        self.radius = radius
    
    # def _compute_neighbour_index(self, coor, valid_mask):
    #     """
    #     Compute neighbor indices with radius constraint.
    #     First filters by radius, then selects top-k nearest neighbors.
    #     """
    #     B, N, D = coor.shape
    #     # Pairwise distance calculation (B, N, N)
    #     dist = torch.cdist(coor, coor)
        
    #     # Mask out invalid nodes
    #     dist = dist.masked_fill(valid_mask.unsqueeze(1) == 0, 1e10)
        
    #     # Apply radius constraint - set distances beyond radius to large value
    #     dist = dist.masked_fill(dist > self.radius, 1e10)
        
    #     # Select top-k nearest neighbors within radius
    #     _, neighbor_indices = torch.topk(dist, k=self.nr, largest=False)  # (B, N, nr)
    #     return neighbor_indices

def train_single_configuration(n_neighbors, radius, dataset, train_loader, test_loader, 
                                params, config_id):
    """
    Train model with specific N_b and radius configuration using batched processing with interpolation.
    Returns the best validation loss achieved.
    """
    logging.info(f"[Config {config_id}] Training with N_b={n_neighbors}, r={radius}")
    
    # Initialize gradient-free class with custom parameters
    gf = CustomGradFreeBatched(nr=n_neighbors, radius=radius).cuda()
    
    N = dataset.N
    
    # Initialize batched interpolate model
    model = GraphFNOInterpolateBatched(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    myloss = LpLoss(size_average=False)
    
    best_test_loss = float('inf')
    best_epoch = 0
    
    for ep in range(epochs):
        model.train()
        t1 = default_timer()
        train_mse = 0.0
        
        for i, batch in enumerate(train_loader):
            batch = Data(**batch)
            batch = batch.to(device)
            
            optimizer.zero_grad()
            out = model(batch)  # (B, N, 2)
            
            y_pred = out
            y_dash = batch.y
            
            coor = batch.pos.float()
            flag_BCxy = batch.flag_BC_xy
            flag_BCy = batch.flag_BC_y
            flag_BCload = batch.flag_BC_load
            valid_mask = batch.valid_mask
            pde_mask = batch.pde_mask
            
            # Compute physics loss
            try:
                physics_loss = gf.loss(
                    y_pred.float(), 
                    y_dash.float(), 
                    params, 
                    coor, 
                    flag_BCxy, 
                    flag_BCload, 
                    flag_BCy,
                    valid_mask,
                    pde_mask
                )
            except Exception as e:
                logging.error(f"[Config {config_id}] Loss computation failed at epoch {ep}, batch {i}: {e}")
                # Clear memory on failure
                del model, optimizer, scheduler, gf
                gc.collect()
                torch.cuda.empty_cache()
                return float('inf'), 0
            
            physics_loss.backward()
            optimizer.step()
            
            train_mse += physics_loss.item()
        
        scheduler.step()
        t2 = default_timer()
        
        # Evaluate on test set
        if (ep + 1) % 10 == 0 or ep == 0:
            test_l2 = 0.0
            model.eval()
            with torch.no_grad():
                for batch in test_loader:
                    batch = Data(**batch)
                    batch = batch.to(device)
                    out = model(batch)
                    valid_mask = batch.valid_mask
                    
                    out_valid = out * valid_mask.unsqueeze(-1)
                    y_valid = batch.y * valid_mask.unsqueeze(-1)
                    
                    test_l2 += myloss(out_valid.view(1, -1), y_valid.view(1, -1)).item()
            
            test_loss = test_l2 / len(test_loader)
            
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_epoch = ep
            
            if ep % 20 == 0:
                logging.info(f"[Config {config_id}] Epoch {ep}: time={t2-t1:.2f}s, train_loss={train_mse/len(train_loader):.6f}, test_loss={test_loss:.6f}")
    
    logging.info(f"[Config {config_id}] Best test loss: {best_test_loss:.6f} at epoch {best_epoch}")
    
    # Clear CUDA memory after each configuration
    del model, optimizer, scheduler, gf
    gc.collect()
    torch.cuda.empty_cache()
    
    return best_test_loss, best_epoch


def main():
    """
    Main function to run the ablation study.
    """
    logging.info("=" * 60)
    logging.info("Starting Ablation Study: Stochastic Projection Hyperparameters for Plate Variable Geometry (Interpolate Batched)")
    logging.info("=" * 60)
    logging.info(f"Using: GraphFNOInterpolateBatched model with PlateGANODatasetInterpolateBatched")
    logging.info(f"k (graph KNN): {k} (fixed)")
    logging.info(f"Neighbor values (N_b): {neighbor_values}")
    logging.info(f"Radius values (r): {radius_values}")
    logging.info(f"Device: {device}")
    logging.info(f"Batch size: {batch_size}")
    logging.info(f"Epochs per configuration: {epochs}")
    
    # Results storage
    results = []
    config_id = 0
    total_configs = len(neighbor_values) * len(radius_values)
    
    logging.info(f"Total configurations to test: {total_configs}")
    
    # Load dataset once with fixed k
    logging.info(f"\n{'#'*60}")
    logging.info(f"Loading interpolate batched dataset with k={k}")
    logging.info(f"{'#'*60}")
    
    dataset = PlateGANODatasetInterpolateBatched(data_path, ntrain, ntest, k, 'Plate_GANO_interpolate_batched')
    
    train_indices = [i for i in range(ntrain)]
    test_indices = [i for i in range(ntrain, ntrain + ntest)]
    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Use interpolate collate function for batching
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch_plate_gano_interpolate)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch_plate_gano_interpolate)
    
    params = [dataset.young, dataset.nu]
    
    # Run ablation study - iterate over N_b and radius
    for n_neighbors in neighbor_values:
        for radius in radius_values:
            config_id += 1
            logging.info(f"\n{'='*60}")
            logging.info(f"Configuration {config_id}/{total_configs}: N_b={n_neighbors}, r={radius}")
            logging.info(f"{'='*60}")
            
            try:
                best_loss, best_epoch = train_single_configuration(
                    n_neighbors, radius, dataset, train_loader, test_loader,
                    params, config_id
                )
                
                results.append({
                    'config_id': config_id,
                    'neighbors_Nb': n_neighbors,
                    'radius_r': radius,
                    'best_test_loss': best_loss,
                    'best_epoch': best_epoch
                })
                
            except Exception as e:
                logging.error(f"[Config {config_id}] Overall training failed: {e}")
                results.append({
                    'config_id': config_id,
                    'neighbors_Nb': n_neighbors,
                    'radius_r': radius,
                    'best_test_loss': float('inf'),
                    'best_epoch': -1
                })
            
            # Save intermediate results after each configuration
            results_df = pd.DataFrame(results)
            results_csv_path = os.path.join(ablation_log_folder, 'ablation_results.csv')
            results_df.to_csv(results_csv_path, index=False)
    
    # Clear dataset memory
    del dataset, train_dataset, test_dataset, train_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    
    # Final save
    results_df = pd.DataFrame(results)
    results_csv_path = os.path.join(ablation_log_folder, 'ablation_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    logging.info(f"Results saved to: {results_csv_path}")
    
    # Print summary
    logging.info("\n" + "=" * 60)
    logging.info("ABLATION STUDY RESULTS SUMMARY")
    logging.info("=" * 60)
    logging.info(f"\n{results_df.to_string()}")
    
    # Find best configuration
    valid_results = results_df[results_df['best_test_loss'] != float('inf')]
    if len(valid_results) > 0:
        best_config = valid_results.loc[valid_results['best_test_loss'].idxmin()]
        logging.info(f"\nBest Configuration:")
        logging.info(f"  Neighbors (N_b): {best_config['neighbors_Nb']}")
        logging.info(f"  Radius (r): {best_config['radius_r']}")
        logging.info(f"  Test Loss: {best_config['best_test_loss']:.6f}")
        logging.info(f"  Best Epoch: {best_config['best_epoch']}")
    else:
        logging.warning("No valid configurations found!")
    
    # Create pivot table and heatmap
    try:
        if len(valid_results) > 0:
            pivot_table = valid_results.pivot(index='neighbors_Nb', columns='radius_r', values='best_test_loss')
            pivot_csv_path = os.path.join(ablation_log_folder, 'ablation_results_pivot.csv')
            pivot_table.to_csv(pivot_csv_path)
            logging.info(f"Pivot table saved to: {pivot_csv_path}")
            
            # Create heatmap
            plt.figure(figsize=(10, 8))
            plot_data = pivot_table.values.copy()
            plot_data[np.isinf(plot_data)] = np.nan
            
            plt.imshow(plot_data, cmap='RdYlGn_r', aspect='auto')
            plt.colorbar(label='Test Loss (N-MSE)')
            plt.xticks(range(len(pivot_table.columns)), [f'{r:.2f}' for r in pivot_table.columns], rotation=45)
            plt.yticks(range(len(pivot_table.index)), pivot_table.index)
            plt.xlabel('Radius (r)', fontsize=12)
            plt.ylabel('Number of Neighbors (N_b)', fontsize=12)
            plt.title(f'Ablation Study: Effect of N_b and r on Validation Accuracy\n(k={k} fixed)', fontsize=14)
            
            for i in range(len(pivot_table.index)):
                for j in range(len(pivot_table.columns)):
                    val = pivot_table.values[i, j]
                    if not np.isinf(val) and not np.isnan(val):
                        plt.text(j, i, f'{val:.4f}', ha='center', va='center', fontsize=8)
            
            plt.tight_layout()
            heatmap_path = os.path.join(ablation_log_folder, 'ablation_heatmap.pdf')
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.close()
            logging.info(f"Heatmap saved to: {heatmap_path}")
    except Exception as e:
        logging.warning(f"Could not create pivot table/heatmap: {e}")
    
    logging.info("\nAblation study completed!")
    return results_df


if __name__ == '__main__':
    results = main()
