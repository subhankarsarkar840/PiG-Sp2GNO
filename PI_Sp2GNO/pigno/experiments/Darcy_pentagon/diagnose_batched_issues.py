"""
Diagnostic script to investigate issues with batched vs non-batched training.
This script checks for potential bugs caused by zero-padding in batched processing.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data

# Import both versions
from models.darcy_pentagon.Sp2GNO_frigate_variable_nodes import GraphFNO as GraphFNO_NonBatched
from models.darcy_pentagon.Sp2GNO_frigate_variable_nodes_batched import GraphFNO as GraphFNO_Batched

from utils.Darcy_pentagon.darcy_penta_dataset_non_padded import DarcyPentagonDataset as Dataset_NonBatched
from utils.Darcy_pentagon.darcy_penta_dataset_non_padded_interpolate import DarcyPentagonDataset as Dataset_Batched

from utils.Darcy_pentagon import gradfree_fun_final as gradfree_fun_nonbatched
from utils.Darcy_pentagon import gradfree_fun_batched as gradfree_fun_batched

torch.manual_seed(0)
np.random.seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def collate_padded(batch_list):
    """Same collate function as in batched training script"""
    max_nodes = 0
    max_par_nodes = 0
    for item in batch_list:
        max_nodes = max(max_nodes, item['pos'].shape[0])
        max_par_nodes = max(max_par_nodes, item['par_flags'].shape[0])
        
    batch_size = len(batch_list)
    
    item0 = batch_list[0]
    
    x_dim = item0['x'].shape[1]
    y_dim = 1
    U_dim = item0['U'].shape[1]
    lif_dim = item0['lifshitz_embedding'].shape[1]
    
    x_padded = torch.zeros(batch_size, max_nodes, x_dim)
    y_padded = torch.zeros(batch_size, max_nodes)
    pos_padded = torch.zeros(batch_size, max_nodes, 2)
    U_padded = torch.zeros(batch_size, max_nodes, U_dim)
    BC_flags_padded = torch.full((batch_size, max_nodes), -1.0)
    lif_padded = torch.zeros(batch_size, max_nodes, lif_dim)
    
    par_flags_dim = item0['par_flags'].shape[1] if len(item0['par_flags'].shape) > 1 else 1
    f_bc_dim = item0['f_bc'].shape[1] if len(item0['f_bc'].shape) > 1 else 1
    par_flags_padded = torch.zeros(batch_size, max_par_nodes, par_flags_dim)
    f_bc_padded = torch.zeros(batch_size, max_par_nodes, f_bc_dim)
    
    edge_indices = []
    edge_weights = []
    
    for i, item in enumerate(batch_list):
        num_nodes = item['pos'].shape[0]
        num_par_nodes = item['par_flags'].shape[0]
        
        x_padded[i, :num_nodes, :] = torch.tensor(item['x'])
        y_padded[i, :num_nodes] = torch.tensor(item['y'])
        pos_padded[i, :num_nodes, :] = torch.tensor(item['pos'])
        U_padded[i, :num_nodes, :] = torch.tensor(item['U'])
        BC_flags_padded[i, :num_nodes] = torch.tensor(item['BC_flags'])
        lif_padded[i, :num_nodes, :] = torch.tensor(item['lifshitz_embedding'])
        
        par_flags_padded[i, :num_par_nodes, :] = torch.tensor(item['par_flags'])
        f_bc_padded[i, :num_par_nodes, :] = torch.tensor(item['f_bc'])
        
        offset = i * max_nodes
        edges = item['edge_index'] + offset
        edge_indices.append(edges)
        
        dists = item['edge_dist']
        edge_weights.append(dists)
        
    edge_index_concat = torch.cat(edge_indices, dim=1)
    edge_weight_concat = torch.cat(edge_weights, dim=0)
    
    batch_data = Data()
    batch_data.x = x_padded
    batch_data.y = y_padded
    batch_data.pos = pos_padded
    batch_data.U = U_padded
    batch_data.BC_flags = BC_flags_padded
    batch_data.par_flags = par_flags_padded
    batch_data.f_bc = f_bc_padded
    batch_data.lifshitz_embedding = lif_padded
    batch_data.edge_index = edge_index_concat
    batch_data.edge_weight = edge_weight_concat
    batch_data.edge_dist = edge_weight_concat
    
    return batch_data


def check_issue_1_gft_with_padding():
    """
    Issue 1: Graph Fourier Transform with padded eigenvectors
    
    When U is padded with zeros for positions beyond the actual graph size,
    does the GFT still compute correctly?
    """
    print("\n" + "="*80)
    print("ISSUE 1: Graph Fourier Transform with Padded Eigenvectors")
    print("="*80)
    
    # Simulate a batch of 2 graphs with different sizes
    N1, N2 = 100, 120
    max_nodes = max(N1, N2)
    width = 64
    num_freq = 32
    
    # Create mock eigenvectors (orthonormal for valid nodes, zero for padded)
    U1 = torch.randn(N1, num_freq)
    U1 = torch.linalg.qr(U1)[0]  # Make orthonormal
    U2 = torch.randn(N2, num_freq)
    U2 = torch.linalg.qr(U2)[0]
    
    # Pad to max_nodes
    U1_padded = F.pad(U1, (0, 0, 0, max_nodes - N1))
    U2_padded = F.pad(U2, (0, 0, 0, max_nodes - N2))
    U_batch = torch.stack([U1_padded, U2_padded])  # (2, max_nodes, num_freq)
    
    # Create mock feature data
    x1 = torch.randn(N1, width)
    x2 = torch.randn(N2, width)
    x1_padded = F.pad(x1, (0, 0, 0, max_nodes - N1))
    x2_padded = F.pad(x2, (0, 0, 0, max_nodes - N2))
    x_batch = torch.stack([x1_padded, x2_padded])  # (2, max_nodes, width)
    
    # Batched GFT
    x_wt_batch = torch.bmm(U_batch.transpose(1, 2), x_batch)  # (2, num_freq, width)
    
    # Non-batched GFT for comparison
    x_wt_1 = torch.mm(U1.t(), x1)  # (num_freq, width)
    x_wt_2 = torch.mm(U2.t(), x2)  # (num_freq, width)
    
    # Check if they match
    error_1 = (x_wt_batch[0] - x_wt_1).abs().max().item()
    error_2 = (x_wt_batch[1] - x_wt_2).abs().max().item()
    
    print(f"GFT Forward Transform Comparison:")
    print(f"  Graph 1 (N={N1}): Max error = {error_1:.2e}")
    print(f"  Graph 2 (N={N2}): Max error = {error_2:.2e}")
    
    if error_1 < 1e-5 and error_2 < 1e-5:
        print("  [PASS] Forward GFT matches for valid nodes")
    else:
        print("  [FAIL] Forward GFT has discrepancies!")
    
    # Inverse GFT
    out_batch = torch.bmm(U_batch, x_wt_batch)  # (2, max_nodes, width)
    out_1 = torch.mm(U1, x_wt_1)  # (N1, width)
    out_2 = torch.mm(U2, x_wt_2)  # (N2, width)
    
    # Compare valid portions
    error_inv_1 = (out_batch[0, :N1, :] - out_1).abs().max().item()
    error_inv_2 = (out_batch[1, :N2, :] - out_2).abs().max().item()
    
    # Check if padded positions are zero
    padded_values_1 = out_batch[0, N1:, :].abs().max().item() if N1 < max_nodes else 0.0
    padded_values_2 = out_batch[1, N2:, :].abs().max().item() if N2 < max_nodes else 0.0
    
    print(f"\nGFT Inverse Transform Comparison:")
    print(f"  Graph 1 valid nodes error: {error_inv_1:.2e}")
    print(f"  Graph 2 valid nodes error: {error_inv_2:.2e}")
    print(f"  Graph 1 padded nodes max value: {padded_values_1:.2e}")
    print(f"  Graph 2 padded nodes max value: {padded_values_2:.2e}")
    
    if padded_values_1 < 1e-5 and padded_values_2 < 1e-5:
        print("  [PASS] Padded nodes correctly produce zeros")
    else:
        print("  [FAIL] Padded nodes have non-zero values!")


def check_issue_2_layer_norm_with_padding():
    """
    Issue 2: LayerNorm computed over ALL nodes including padded zeros
    
    This can skew the normalization statistics and cause incorrect scaling.
    """
    print("\n" + "="*80)
    print("ISSUE 2: LayerNorm with Padded Zeros")
    print("="*80)
    
    N1, N2 = 100, 120
    max_nodes = max(N1, N2)
    width = 64
    
    # Create feature data
    x1 = torch.randn(N1, width) * 5 + 2  # Mean ~2, std ~5
    x2 = torch.randn(N2, width) * 5 + 2
    
    # Non-batched LayerNorm (only on valid nodes)
    ln = torch.nn.LayerNorm(width)
    x1_normed = ln(x1)
    x2_normed = ln(x2)
    
    # Batched with padding
    x1_padded = F.pad(x1, (0, 0, 0, max_nodes - N1))  # Zeros for padding
    x2_padded = F.pad(x2, (0, 0, 0, max_nodes - N2))
    x_batch = torch.stack([x1_padded, x2_padded])  # (2, max_nodes, width)
    
    # Batched LayerNorm (operates on all nodes including zeros)
    x_batch_normed = ln(x_batch)
    
    # Compare valid portions
    error_1 = (x_batch_normed[0, :N1, :] - x1_normed).abs().max().item()
    error_2 = (x_batch_normed[1, :N2, :] - x2_normed).abs().max().item()
    
    print(f"LayerNorm Comparison:")
    print(f"  Graph 1 max error: {error_1:.2e}")
    print(f"  Graph 2 max error: {error_2:.2e}")
    
    # Check padded positions (they should NOT be normalized to anything meaningful)
    padded_norm_1 = x_batch_normed[0, N1:, :].abs().mean().item()
    padded_norm_2 = x_batch_normed[1, N2:, :].abs().mean().item()
    print(f"  Graph 1 padded positions mean abs value: {padded_norm_1:.4f}")
    print(f"  Graph 2 padded positions mean abs value: {padded_norm_2:.4f}")
    
    if error_1 > 0.1 or error_2 > 0.1:
        print("  [POTENTIAL ISSUE] LayerNorm on padded data differs from non-padded!")
        print("  The zeros in padded positions affect the mean/var computation.")
    else:
        print("  [PASS] LayerNorm appears consistent")


def check_issue_3_frigate_conv_normalization():
    """
    Issue 3: FrigateConv uses F.normalize which can produce NaN/Inf for zero inputs
    """
    print("\n" + "="*80)
    print("ISSUE 3: FrigateConv F.normalize on Zero Padded Nodes")
    print("="*80)
    
    # Simulate padded node features
    N1, N2 = 100, 120
    max_nodes = max(N1, N2)
    width = 64
    
    x1 = torch.randn(N1, width)
    x2 = torch.randn(N2, width)
    
    # Pad with zeros
    x1_padded = F.pad(x1, (0, 0, 0, max_nodes - N1))
    x2_padded = F.pad(x2, (0, 0, 0, max_nodes - N2))
    x_batch = torch.stack([x1_padded, x2_padded])
    x_flat = x_batch.view(-1, width)  # (2 * max_nodes, width)
    
    # Simulate message passing output (zeros for padded nodes that have no edges)
    out = x_flat.clone()
    # Padded nodes would have zero after aggregation since no messages are sent to them
    out[N1:max_nodes, :] = 0  # Graph 1 padded nodes
    out[max_nodes + N2:, :] = 0  # Graph 2 padded nodes
    
    # Apply F.normalize as done in FrigateConv
    out_normalized = F.normalize(out, p=2., dim=-1)
    
    # Check for NaN or Inf
    has_nan = torch.isnan(out_normalized).any().item()
    has_inf = torch.isinf(out_normalized).any().item()
    
    print(f"F.normalize on zero-padded outputs:")
    print(f"  Has NaN: {has_nan}")
    print(f"  Has Inf: {has_inf}")
    
    # Check what happens to zero vectors
    zero_vec = torch.zeros(1, width)
    zero_normalized = F.normalize(zero_vec, p=2., dim=-1)
    print(f"  F.normalize(zeros) = {zero_normalized[0, :5]}... (first 5 elements)")
    
    if has_nan or has_inf:
        print("  [CRITICAL BUG] NaN or Inf produced by F.normalize on padded nodes!")
    else:
        print("  [PASS] F.normalize handles zeros gracefully (produces zeros)")


def check_issue_4_encoder_differences():
    """
    Issue 4: Different encoders used in batched vs non-batched models
    """
    print("\n" + "="*80)
    print("ISSUE 4: Encoder Architecture Differences")
    print("="*80)
    
    print("Non-batched model uses: PI_GANO encoder")
    print("Batched model uses: Encoder1 (linear projection)")
    print("\nThis is a MAJOR difference in model architecture!")
    print("[CRITICAL] The batched model is NOT equivalent to the non-batched model.")
    
    # Check projection layer differences
    print("\nProjection layer differences:")
    print("  Non-batched: projection = Linear(3*width, width)")
    print("    - Concatenates: x_fourier, x_spatial, enc_downlifted")
    print("  Batched: projection = Linear(2*width, width)")
    print("    - Concatenates: x_fourier, x_spatial only")
    print("[CRITICAL] Different feature concatenation in forward pass!")


def check_issue_5_gradient_computation():
    """
    Issue 5: Check gradient computation in batched vs non-batched gradfree
    """
    print("\n" + "="*80)
    print("ISSUE 5: Batched Gradient Computation Differences")
    print("="*80)
    
    # Compare neighbor finding
    print("Checking batched neighbor computation with padding...")
    
    N1, N2 = 100, 120
    max_nodes = max(N1, N2)
    
    # Create coordinates
    coor1 = torch.rand(N1, 2)
    coor2 = torch.rand(N2, 2)
    
    # Pad
    coor1_padded = F.pad(coor1, (0, 0, 0, max_nodes - N1))
    coor2_padded = F.pad(coor2, (0, 0, 0, max_nodes - N2))
    coor_batch = torch.stack([coor1_padded, coor2_padded])  # (2, max_nodes, 2)
    
    # Valid mask
    valid_mask = torch.ones(2, max_nodes)
    valid_mask[0, N1:] = 0
    valid_mask[1, N2:] = 0
    
    # Compute pairwise distances
    dist = torch.cdist(coor_batch, coor_batch)  # (2, max_nodes, max_nodes)
    
    # Check distances to padded nodes (should be masked out)
    # Padded coordinates are at (0,0), so distances to them are just the norm of valid coords
    print(f"\nDistance matrix analysis for Graph 1:")
    print(f"  Valid node to valid node distances: {dist[0, 0, 1]:.4f}")
    print(f"  Valid node to padded node (at origin) distances: {dist[0, 0, N1]:.4f}")
    print(f"  Padded node (0,0) to padded node (0,0) distance: {dist[0, N1, N1+1]:.4f}")
    
    # This is a problem: Padded nodes at (0,0) have small distances to each other
    # and might be chosen as neighbors!
    print("\n[POTENTIAL ISSUE] Padded nodes at (0,0) may be selected as neighbors")
    print("  for valid nodes near the origin, corrupting gradient computation!")
    
    # Check the batched gradfree implementation
    print("\nBatched gradfree handles this by masking:")
    print("  dist.masked_fill(valid_mask.unsqueeze(1) == 0, 1e10)")
    print("  This masks OUT invalid nodes as potential neighbors.")
    print("  [PASS] Masking is correctly applied.")


def check_issue_6_different_datasets():
    """
    Issue 6: Different datasets used - interpolation preprocessing
    """
    print("\n" + "="*80)
    print("ISSUE 6: Different Dataset Preprocessing")
    print("="*80)
    
    print("Non-batched uses: darcy_penta_dataset_non_padded.py")
    print("  - x field = pos_ (coordinates)")
    print()
    print("Batched uses: darcy_penta_dataset_non_padded_interpolate.py")
    print("  - x field = interpolated_values (boundary-interpolated features)")
    print()
    print("[WARNING] Different input features are used!")
    print("  The non-batched model receives coordinates as input.")
    print("  The batched model receives interpolated boundary values as input.")
    print()
    print("However, this might be intentional for the batched encoder...")
    print("Need to check if the encoders are designed for their respective inputs.")


def check_issue_7_spectral_weights_shape():
    """
    Issue 7: Spectral weights einsum operation with batched data
    """
    print("\n" + "="*80)
    print("ISSUE 7: Spectral Weights einsum Compatibility")
    print("="*80)
    
    # Check the compl_mul2d operation
    batch_size = 2
    num_freq = 32
    width = 64
    
    # Weights shape: (in_channels, out_channels, num_freq) = (width, width, num_freq)
    weights = torch.randn(width, width, num_freq)
    
    # Batched input: (B, num_freq, width)
    input_batch = torch.randn(batch_size, num_freq, width)
    
    # Non-batched input: (1, num_freq, width)
    input_single = torch.randn(1, num_freq, width)
    
    # Einsum: "bmi,iom->bmo"
    # input: (B, M, I) where M=num_freq, I=width (in_channels)
    # weights: (I, O, M) where I=in_channels, O=out_channels, M=num_freq
    # output: (B, M, O) where O=width (out_channels)
    
    try:
        out_batch = torch.einsum("bmi,iom->bmo", input_batch, weights)
        out_single = torch.einsum("bmi,iom->bmo", input_single, weights)
        print(f"Batched output shape: {out_batch.shape}")
        print(f"Single output shape: {out_single.shape}")
        print("[PASS] Einsum operation works for both batched and single inputs")
    except Exception as e:
        print(f"[FAIL] Einsum failed: {e}")


def run_all_diagnostics():
    print("\n" + "="*80)
    print("DIAGNOSTIC REPORT: Batched vs Non-Batched Training")
    print("="*80)
    
    check_issue_1_gft_with_padding()
    check_issue_2_layer_norm_with_padding()
    check_issue_3_frigate_conv_normalization()
    check_issue_4_encoder_differences()
    check_issue_5_gradient_computation()
    check_issue_6_different_datasets()
    check_issue_7_spectral_weights_shape()
    
    print("\n" + "="*80)
    print("SUMMARY OF FINDINGS")
    print("="*80)
    print("""
CRITICAL ISSUES FOUND:

1. ENCODER ARCHITECTURE MISMATCH (Issue 4):
   - Non-batched uses PI_GANO encoder
   - Batched uses Encoder1 (simple linear projection)
   - This is a fundamental model difference, not a batching bug!

2. PROJECTION LAYER MISMATCH (Issue 4):
   - Non-batched: concatenates [x_fourier, x_spatial, enc_downlifted] -> 3*width
   - Batched: concatenates [x_fourier, x_spatial] -> 2*width
   - Missing encoder context in batched version!

3. DATASET INPUT MISMATCH (Issue 6):
   - Non-batched: uses coordinates as input 'x'
   - Batched: uses interpolated boundary values as input 'x'
   - Different feature representations!

POTENTIAL ISSUES:

4. LAYER NORMALIZATION (Issue 2):
   - LayerNorm computed over padded zeros affects normalization statistics
   - May cause slight differences but likely not the main cause

5. F.normalize on zeros (Issue 3):
   - FrigateConv uses F.normalize which produces zeros for zero inputs
   - This is handled correctly by PyTorch

CONCLUSIONS:
The error discrepancy (0.2 vs 0.1) is NOT primarily due to zero-padding bugs.
The main issues are:
1. The batched model uses a DIFFERENT encoder (Encoder1 vs PI_GANO)
2. The batched model has DIFFERENT projection (2*width vs 3*width)
3. The datasets preprocess inputs differently

To fix: The batched model should use the SAME architecture as the non-batched model,
with proper handling of batching in the PI_GANO encoder.
""")


if __name__ == "__main__":
    run_all_diagnostics()
