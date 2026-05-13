"""
Debug script to analyze why gradients are not flowing in GFNO with autograd-based physics loss
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
import torch
import torch.nn as nn
from pigno.models.darcy.Sp2GNO_frigate import GraphFNO
from utils.poissons_dataset import Dataset
from torch.utils.data import Subset, DataLoader
from torch_geometric.data import Data

torch.manual_seed(0)
np.random.seed(0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), '../../../raw_data/PI-WNO/non_homogeneus_poissons/u_sol_poissons.mat')
ntrain = 500
ntest = 100
k = 20
normalized = True
h = 65
N = h * h

dataset = Dataset(data_path, ntrain, ntest, k, 'Non_homogenious_poissons', normalized=normalized)
train_indices = [i for i in range(ntrain)]
train_dataset = Subset(dataset, train_indices)
train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)

# Create model
num_wavelet_layers = 6
width = 48
num_of_frequency_to_learn = 64

model = GraphFNO(num_wavelet_layers, width, N, num_of_frequency_to_learn, device, dataset).to(device)
model.train()

# Get one batch
for batch in train_loader:
    batch = Data(**batch)
    batch = batch.to(device)
    
    print("\n" + "="*80)
    print("GRADIENT ANALYSIS FOR GFNO")
    print("="*80)
    
    # Original positions
    original_pos = batch.pos.clone()
    print(f"\n1. Original batch.pos shape: {batch.pos.shape}")
    print(f"   batch.pos.requires_grad: {batch.pos.requires_grad}")
    
    # Method used in current code
    print("\n" + "-"*80)
    print("CURRENT METHOD (from train_physics_poissons_deepONet.py)")
    print("-"*80)
    
    x_coor = batch.pos[:,:,0].clone().detach().float().requires_grad_(True)
    y_coor = batch.pos[:,:,1].clone().detach().float().requires_grad_(True)
    pos = torch.stack([x_coor, y_coor], dim=-1)
    batch.pos = pos
    
    print(f"\n2. After creating x_coor, y_coor:")
    print(f"   x_coor.shape: {x_coor.shape}")
    print(f"   x_coor.requires_grad: {x_coor.requires_grad}")
    print(f"   x_coor.is_leaf: {x_coor.is_leaf}")
    print(f"   y_coor.requires_grad: {y_coor.requires_grad}")
    print(f"   y_coor.is_leaf: {y_coor.is_leaf}")
    print(f"   new pos.requires_grad: {pos.requires_grad}")
    print(f"   batch.pos.requires_grad: {batch.pos.requires_grad}")
    
    # Forward pass
    out = model(batch)
    print(f"\n3. After forward pass:")
    print(f"   out.shape: {out.shape}")
    print(f"   out.requires_grad: {out.requires_grad}")
    print(f"   out.grad_fn: {out.grad_fn}")
    
    # Reshape output
    u = out.view(-1, dataset.sx, dataset.sy)
    y_pf = u.reshape(-1, h*h)
    
    print(f"\n4. After reshaping:")
    print(f"   u.shape: {u.shape}")
    print(f"   y_pf.shape: {y_pf.shape}")
    print(f"   y_pf.requires_grad: {y_pf.requires_grad}")
    
    # Try computing gradients
    print("\n" + "-"*80)
    print("ATTEMPTING TO COMPUTE GRADIENTS")
    print("-"*80)
    
    print(f"\n5. Computing d(y_pf)/d(x_coor) using torch.autograd.grad:")
    print(f"   y_pf.shape: {y_pf.shape}")
    print(f"   x_coor.shape: {x_coor.shape}")
    
    try:
        u_x = torch.autograd.grad(
            outputs=y_pf, 
            inputs=x_coor, 
            grad_outputs=torch.ones_like(y_pf),
            create_graph=True,
            allow_unused=True
        )[0]
        
        if u_x is None:
            print("   u_x is None! - x_coor is NOT in the computational graph of y_pf")
        else:
            print(f"   u_x.shape: {u_x.shape}")
            print(f"   u_x.abs().mean(): {u_x.abs().mean().item()}")
            print(f"   u_x.abs().max(): {u_x.abs().max().item()}")
            if u_x.abs().max() < 1e-10:
                print("   WARNING: Gradients are essentially zero!")
                
    except Exception as e:
        print(f"   ERROR computing gradient: {e}")
    
    # Now let's trace through the model to see where the gradient path breaks
    print("\n" + "-"*80)
    print("TRACING COMPUTATIONAL GRAPH")
    print("-"*80)
    
    # Reset
    batch.pos = original_pos.clone()
    x_coor2 = batch.pos[:,:,0].clone().detach().float().requires_grad_(True)
    y_coor2 = batch.pos[:,:,1].clone().detach().float().requires_grad_(True)
    pos2 = torch.stack([x_coor2, y_coor2], dim=-1)
    batch.pos = pos2
    
    # Step-by-step through model
    print("\n6. Step-by-step trace through GraphFNO.forward():")
    
    x = batch.x
    U = batch.U
    pos_model = batch.pos
    
    print(f"   a. x (input field) shape: {x.shape}, requires_grad: {x.requires_grad}")
    print(f"   b. pos_model shape: {pos_model.shape}, requires_grad: {pos_model.requires_grad}")
    
    # grid = pos
    grid = pos_model
    print(f"   c. grid shape: {grid.shape}, requires_grad: {grid.requires_grad}")
    
    # x = cat([x, grid])
    x_cat = torch.cat([x, grid], dim=-1)
    print(f"   d. After cat([x, grid]) shape: {x_cat.shape}, requires_grad: {x_cat.requires_grad}")
    
    # Check if grid is connected to x_coor2
    test_grad = torch.autograd.grad(grid.sum(), x_coor2, allow_unused=True, retain_graph=True)[0]
    if test_grad is None:
        print(f"   e. grid is NOT connected to x_coor2!")
    else:
        print(f"   e. grid IS connected to x_coor2, grad mean: {test_grad.abs().mean()}")
    
    # Test x_cat connection
    test_grad2 = torch.autograd.grad(x_cat.sum(), x_coor2, allow_unused=True, retain_graph=True)[0]
    if test_grad2 is None:
        print(f"   f. x_cat is NOT connected to x_coor2!")
    else:
        print(f"   f. x_cat IS connected to x_coor2, grad mean: {test_grad2.abs().mean()}")
    
    # x = x.view(-1, x.size(-1))
    x_flat = x_cat.view(-1, x_cat.size(-1))
    print(f"   g. After view(-1, ...) shape: {x_flat.shape}, requires_grad: {x_flat.requires_grad}")
    
    test_grad3 = torch.autograd.grad(x_flat.sum(), x_coor2, allow_unused=True, retain_graph=True)[0]
    if test_grad3 is None:
        print(f"   h. x_flat is NOT connected to x_coor2!")
    else:
        print(f"   h. x_flat IS connected to x_coor2, grad mean: {test_grad3.abs().mean()}")
    
    # Through the lifting layer p
    x_lifted = model.p(x_flat)
    print(f"   i. After p(x) shape: {x_lifted.shape}, requires_grad: {x_lifted.requires_grad}")
    
    test_grad4 = torch.autograd.grad(x_lifted.sum(), x_coor2, allow_unused=True, retain_graph=True)[0]
    if test_grad4 is None:
        print(f"   j. x_lifted is NOT connected to x_coor2!")
    else:
        print(f"   j. x_lifted IS connected to x_coor2, grad mean: {test_grad4.abs().mean()}")
    
    # Full forward pass again
    print("\n" + "-"*80)
    print("FULL FORWARD PASS ANALYSIS")
    print("-"*80)
    
    batch.pos = original_pos.clone()
    x_coor3 = batch.pos[:,:,0].clone().detach().float().requires_grad_(True)
    y_coor3 = batch.pos[:,:,1].clone().detach().float().requires_grad_(True)
    pos3 = torch.stack([x_coor3, y_coor3], dim=-1)
    batch.pos = pos3
    
    out3 = model(batch)
    
    test_grad5 = torch.autograd.grad(out3.sum(), x_coor3, allow_unused=True, retain_graph=True)[0]
    if test_grad5 is None:
        print(f"\n7. FINAL: out is NOT connected to x_coor!")
        print("   This is why the physics loss doesn't work!")
    else:
        print(f"\n7. FINAL: out IS connected to x_coor, grad mean: {test_grad5.abs().mean()}")
        print(f"   grad max: {test_grad5.abs().max()}")
    
    # Let's check what inputs the model output DOES depend on
    print("\n" + "-"*80)
    print("CHECKING WHAT INPUTS THE OUTPUT DEPENDS ON")
    print("-"*80)
    
    # Does output depend on batch.x?
    batch.pos = original_pos.clone()
    batch.x.requires_grad_(True)
    out4 = model(batch)
    test_grad6 = torch.autograd.grad(out4.sum(), batch.x, allow_unused=True, retain_graph=True)[0]
    if test_grad6 is None:
        print("   Output does NOT depend on batch.x")
    else:
        print(f"   Output DOES depend on batch.x, grad mean: {test_grad6.abs().mean()}")
    
    break

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)




