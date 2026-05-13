"""
Ablation Study: Effect of Stochastic Projection Hyperparameters (r, N_b) on Darcy-Star Problem

This script conducts an ablation study to analyze the sensitivity of the model's 
validation accuracy to the stochastic projection hyperparameters:
- r: search radius for neighbor identification
- N_b: number of neighbors used in gradient computation

The results are saved to a CSV file in the log directory.

This version uses optimized batch processing (batch_size > 1) for very fast execution.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import scipy.io
import matplotlib.pyplot as plt
import pandas as pd
from models.darcy_star.Sp2GNO_frigate_batched import GraphFNO
from timeit import default_timer
from utils.utilities3 import *
from utils.utilities import *
from utils.Darcy_star.darcy_star_dataset import DarcyStarDataset
from utils.Darcy_star import gradfree_fun_batched as gradfree_fun
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data
import random
import copy
from datetime import datetime
import logging

# Set seeds for reproducibility
torch.manual_seed(0)
np.random.seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create ablation log folder
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
ablation_log_folder = f'ablation_logs/stochastic_projection_ablation_batched_{timestamp}'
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

# Define the hyperparameter grid to search
radius_values = [0.0625, 0.08, 0.10, 0.15, 0.2]
neighbor_values = [12, 16, 20, 25, 30]

# ===================== Data Configuration =====================

data_path = '../../../../raw_data/PI-DCON/Darcy_star/Darcy_star.mat'
ntrain = 800
ntest = 200
batch_size = 8  # Batched training for speed
k = 20  # KNN neighbors for graph construction

# ===================== Model Configuration =====================

learning_rate = 0.001
epochs = 1000  # Short ablation study
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64
step_size = 100
gamma = 0.65

def collate_batch(batch_list):
    """
    Custom collate function to stack batch data properly.
    """
    B = len(batch_list)
    
    # Stack all tensors along batch dimension
    x = torch.stack([b['x'] for b in batch_list], dim=0)  # (B, N, 2)
    y = torch.stack([b['y'] for b in batch_list], dim=0)  # (B, N)
    f_bc = torch.stack([b['f_bc'] for b in batch_list], dim=0)  # (B, num_bc, 3)
    U = torch.stack([b['U'] for b in batch_list], dim=0)  # (B, N, K)
    lambdas = torch.stack([b['lambdas'] for b in batch_list], dim=0)  # (B, K)
    edge_index = torch.stack([b['edge_index'] for b in batch_list], dim=0)  # (B, 2, E)
    edge_weight = torch.stack([b['edge_weight'] for b in batch_list], dim=0)  # (B, E)
    edge_dist = torch.stack([b['edge_dist'] for b in batch_list], dim=0)  # (B, E)
    pos = torch.stack([b['pos'] for b in batch_list], dim=0)  # (B, N, 2)
    
    # lifshitz_embedding is shared across samples
    lifshitz_embedding = batch_list[0]['lifshitz_embedding']  # (N, lif_dim)
    
    # BC_flags is shared
    BC_flags = batch_list[0]['BC_flags']
    
    return {
        'x': x,
        'y': y,
        'f_bc': f_bc,
        'U': U,
        'lambdas': lambdas,
        'edge_index': edge_index,
        'edge_weight': edge_weight,
        'edge_dist': edge_dist,
        'pos': pos,
        'lifshitz_embedding': lifshitz_embedding,
        'BC_flags': BC_flags
    }

def train_single_configuration(radius, n_neighbors, dataset, train_loader, test_loader, 
                                coors, BC_flags, config_id):
    """
    Train model with specific r and N_b configuration.
    Uses batched training for speed.
    Returns the best validation loss achieved.
    """
    logging.info(f"[Config {config_id}] Training with r={radius}, N_b={n_neighbors}")
    
    # Initialize gradient-free class with custom parameters
    gf = gradfree_fun.gradientfree(coors, BC_flags, nr=n_neighbors, radius=radius)
    
    N = dataset.N
    
    # Initialize model
    model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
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
            out = model(batch)  # (B, N, 1)
            
            y_pred = out
            y_dash = batch.y.unsqueeze(-1) if batch.y.dim() == 2 else batch.y
            
            # Compute physics loss
            try:
                physics_loss = gf.loss(y_pred.float(), y_dash.float(), coors.to(device), BC_flags)
            except Exception as e:
                logging.error(f"[Config {config_id}] Loss computation failed at epoch {ep}: {e}")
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
                    test_l2 += myloss(out.view(1, -1), batch.y.view(1, -1)).item()
            
            test_loss = test_l2 / len(test_loader)
            
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_epoch = ep
            
            if ep % 20 == 0:
                logging.info(f"[Config {config_id}] Epoch {ep}: time={t2-t1:.2f}s, train_loss={train_mse/len(train_loader):.6f}, test_loss={test_loss:.6f}")
    
    logging.info(f"[Config {config_id}] Best test loss: {best_test_loss:.6f} at epoch {best_epoch}")
    return best_test_loss, best_epoch


def main():
    """
    Main function to run the ablation study.
    """
    logging.info("=" * 60)
    logging.info("Starting Batched Ablation Study: Stochastic Projection Hyperparameters")
    logging.info("=" * 60)
    logging.info(f"Radius values: {radius_values}")
    logging.info(f"Neighbor values: {neighbor_values}")
    logging.info(f"Device: {device}")
    logging.info(f"Batch size: {batch_size}")
    logging.info(f"Epochs per configuration: {epochs}")
    
    # Load dataset
    dataset = DarcyStarDataset(data_path, ntrain, ntest, k, 'Darcy_star')
    
    train_indices = [i for i in range(ntrain)]
    test_indices = [i for i in range(ntrain, ntrain + ntest)]
    train_dataset = Subset(dataset, train_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Use custom collate function for batching
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)
    
    coors = dataset.coor
    BC_flags = dataset.BC_flags
    
    # Results storage
    results = []
    config_id = 0
    total_configs = len(radius_values) * len(neighbor_values)
    
    logging.info(f"Total configurations to test: {total_configs}")
    
    # Run ablation study
    for radius in radius_values:
        for n_neighbors in neighbor_values:
            config_id += 1
            logging.info(f"\n{'='*60}")
            logging.info(f"Configuration {config_id}/{total_configs}")
            logging.info(f"{'='*60}")
            
            try:
                best_loss, best_epoch = train_single_configuration(
                    radius, n_neighbors, dataset, train_loader, test_loader,
                    coors, BC_flags, config_id
                )
                
                results.append({
                    'config_id': config_id,
                    'radius_r': radius,
                    'neighbors_Nb': n_neighbors,
                    'best_test_loss': best_loss,
                    'best_epoch': best_epoch
                })
                
            except Exception as e:
                logging.error(f"[Config {config_id}] Overall training failed: {e}")
                results.append({
                    'config_id': config_id,
                    'radius_r': radius,
                    'neighbors_Nb': n_neighbors,
                    'best_test_loss': float('inf'),
                    'best_epoch': -1
                })
            
            # Save intermediate results after each configuration
            results_df = pd.DataFrame(results)
            results_csv_path = os.path.join(ablation_log_folder, 'ablation_results.csv')
            results_df.to_csv(results_csv_path, index=False)
    
    # Final save
    results_df = pd.DataFrame(results)
    results_csv_path = os.path.join(ablation_log_folder, 'ablation_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    logging.info(f"Results saved to: {results_csv_path}")
    
    # Create summary table
    try:
        pivot_table = results_df.pivot(index='neighbors_Nb', columns='radius_r', values='best_test_loss')
        pivot_csv_path = os.path.join(ablation_log_folder, 'ablation_results_pivot.csv')
        pivot_table.to_csv(pivot_csv_path)
        logging.info(f"Pivot table saved to: {pivot_csv_path}")
    except Exception as e:
        logging.warning(f"Could not create pivot table: {e}")
        pivot_table = None
    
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
        logging.info(f"  Radius (r): {best_config['radius_r']}")
        logging.info(f"  Neighbors (N_b): {best_config['neighbors_Nb']}")
        logging.info(f"  Test Loss: {best_config['best_test_loss']:.6f}")
        logging.info(f"  Best Epoch: {best_config['best_epoch']}")
    else:
        logging.warning("No valid configurations found!")
    
    # Create heatmap visualization
    if pivot_table is not None:
        try:
            plt.figure(figsize=(12, 10))
            plot_data = pivot_table.values.copy()
            plot_data[np.isinf(plot_data)] = np.nan
            
            plt.imshow(plot_data, cmap='RdYlGn_r', aspect='auto')
            plt.colorbar(label='Test Loss (N-MSE)')
            plt.xticks(range(len(pivot_table.columns)), [f'{r:.4f}' for r in pivot_table.columns], rotation=45)
            plt.yticks(range(len(pivot_table.index)), pivot_table.index)
            plt.xlabel('Radius (r)', fontsize=12)
            plt.ylabel('Number of Neighbors (N_b)', fontsize=12)
            plt.title('Ablation Study: Effect of Stochastic Projection Hyperparameters\non Darcy-Star Validation Accuracy', fontsize=14)
            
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
            logging.warning(f"Could not create heatmap: {e}")
    
    logging.info("\nAblation study completed!")
    return results_df


if __name__ == '__main__':
    results = main()
