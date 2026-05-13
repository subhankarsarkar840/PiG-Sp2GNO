# 3D Darcy Flow Boundary Conditions Implementation

## Overview
This document describes the boundary conditions implemented for the 3D Darcy flow problem in a reservoir domain of dimensions **100×100×20** (X×Y×Z) with grid resolution **50×50×5**.

## Domain Specification
- **X-axis**: [0, 100] with 50 points (spacing ≈ 2.04)
- **Y-axis**: [0, 100] with 50 points (spacing ≈ 2.04)
- **Z-axis**: [0, 20] with 5 points (spacing = 5.0)

## Boundary Conditions (Based on Figure 2, Darcy_3d.pdf)

### Dirichlet Boundary Conditions (Γ_D)
Applied on **X-faces** (inlet and outlet):

1. **X = 0 (Inlet)**: Prescribed high pressure `p = p_high`
2. **X = 100 (Outlet)**: Prescribed low pressure `p = p_low`

**Mathematical Formulation**:
```
p(0, y, z) = p_0(y, z)     on inlet
p(100, y, z) = p_1(y, z)   on outlet
```

**Implementation**:
- Extract pressure values from predicted and target solutions at X=0 and X=100
- Compute MSE loss: `L_Dirichlet = MSE(p_pred, p_target)`
- Loss weight: **1000**

### Neumann Boundary Conditions (Γ_N)
Applied on **Y-faces and Z-faces** (no-flow boundaries):

1. **Y = 0**: No-flow (impermeable wall)
2. **Y = 100**: No-flow (impermeable wall)
3. **Z = 0 (Bottom)**: No-flow (impermeable wall)
4. **Z = 20 (Top)**: No-flow (impermeable wall)

**Mathematical Formulation**:
For no-flow condition, the velocity normal to the boundary is zero:
```
v·n = 0
```

Since Darcy's law states `v = -(k/μ)∇p`, the condition becomes:
```
∇p·n = 0
```

**Implementation**:
- Compute pressure gradients at all boundary faces
- For each face, compute the normal flux: `flux = ∇p·n`
- Enforce zero flux: `L_Neumann = MSE(flux, 0)`
- Loss weight: **500**

### Normal Vectors
- **Y=0**: n = (0, -1, 0) → flux = -∂p/∂y
- **Y=100**: n = (0, 1, 0) → flux = +∂p/∂y
- **Z=0**: n = (0, 0, -1) → flux = -∂p/∂z
- **Z=20**: n = (0, 0, 1) → flux = +∂p/∂z

## PDE Loss (Interior Domain)

The 3D Darcy flow equation in the interior (Ω):
```
div(k·∇p) = 0
```

Expanded form:
```
k·∇²p + ∇k·∇p = 0
```

where:
- `k` = permeability field
- `p` = pressure field
- `∇²p` = Laplacian (∂²p/∂x² + ∂²p/∂y² + ∂²p/∂z²)

**Implementation**:
- Compute first and second derivatives using gradient-free operators
- Residual: `res = k·∇²p + ∇k·∇p`
- Loss: `L_PDE = MSE(res, 0)`
- Loss weight: **1**

## Total Physics-Informed Loss

```python
L_total = L_PDE + 500·L_Neumann + 1000·L_Dirichlet
```

### Loss Weights Rationale:
1. **Dirichlet BC (1000)**: Highest priority - ensures correct pressure values at inlet/outlet
2. **Neumann BC (500)**: Medium-high priority - enforces no-flow on walls
3. **PDE (1)**: Base priority - ensures physical consistency in interior

## Code Structure

### `gradfree_fun.py` - Complete Loss Method
The `loss()` method in `gradientfree` class handles **all** physics-informed losses:
1. **PDE loss** computation in the interior (∇·(k∇p) = 0)
2. **Dirichlet BC loss** for X-faces (pressure boundary conditions)
3. **Neumann BC loss** for Y and Z faces (no-flow conditions)
4. Returns combined weighted loss and diagnostics dictionary

**Method Signature:**
```python
physics_loss, loss_dict = gf.loss(
    s_xy=permeability,       # (B, N, 1) - Permeability field
    u=pressure_pred,         # (B, N, 1) - Predicted pressure
    u_target=pressure_true,  # (B, N, 1) - Target pressure (for Dirichlet BC)
    x_to_train_f=coords,     # (N, 3) - Spatial coordinates
    n_index=neighbor_idx,    # (N, nr) - Neighbor indices
    inv_mat=inverse_mat,     # (N, 3, 3) - Inverse moment matrices
    sx=50, sy=50, sz=5       # Grid dimensions
)
```

**Returns:**
- `physics_loss`: Total weighted loss = PDE + 500×Neumann + 1000×Dirichlet
- `loss_dict`: Dictionary with individual loss components for logging
  - `'pde_loss'`: Interior PDE residual loss
  - `'neumann_loss'`: No-flow boundary condition loss
  - `'dirichlet_loss'`: Prescribed pressure boundary loss

### `train_physics_poissons_super_resolutions.py` - Training Script
The training script is **clean and simple**:
1. Prepares input tensors (permeability, predicted pressure, target pressure)
2. Calls `gf.loss()` once to compute complete physics loss
3. Backpropagates the total loss
4. Logs individual loss components for monitoring

**Training Loop (Simplified):**
```python
# Prepare inputs
x_pf = batch.x.view(B, N, 1)           # Permeability
y_pf = out.view(B, N, 1)                # Predicted pressure
y_target = batch.y.view(B, N, 1)        # Target pressure

# Calculate complete physics loss (all BCs handled internally)
physics_loss, loss_dict = gf.loss(x_pf, y_pf, y_target, 
                                   x_f_train, p_index, invp_index, 
                                   sx, sy, sz)

# Backpropagate
physics_loss.backward()
optimizer.step()
```

**Benefits of this design:**
- All physics logic is encapsulated in `gradfree_fun.py`
- Training script remains clean and readable
- Easy to modify boundary conditions without touching training code
- Consistent loss weighting across all experiments

## Physical Interpretation

This configuration represents a **confined reservoir flow scenario**:
- **Flow direction**: Primarily along X-axis (from inlet to outlet)
- **Inlet (X=0)**: High pressure drives flow into reservoir
- **Outlet (X=100)**: Low pressure allows flow to exit
- **Sides/Top/Bottom**: Impermeable boundaries confine the flow

The pressure field `p(x, y, z)` represents the hydraulic head in the porous medium, and the permeability field `k(x, y, z)` describes the spatial variation in rock properties.

## Validation

To verify correct implementation:
1. Check that normal fluxes at Y/Z faces approach zero during training
2. Verify pressure values at X=0 and X=100 match prescribed data
3. Ensure PDE residuals decrease in the interior
4. Visualize pressure contours showing flow from X=0 to X=100
5. Confirm no cross-flow at Y/Z boundaries

## References
- Darcy_3d.pdf: Pages 3-4 (Figure 2) describe the boundary conditions
- Standard reservoir flow modeling practices for confined aquifers

