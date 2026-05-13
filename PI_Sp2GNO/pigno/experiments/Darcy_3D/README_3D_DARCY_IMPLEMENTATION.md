# 3D Darcy Flow Physics-Informed Neural Operator Implementation

## Overview
This implementation adapts the 2D non-homogeneous Poisson equation solver to solve the 3D Darcy flow problem with physics-informed constraints.

## Problem Specification

### Domain
- **X-dimension**: [0, 100] with 50 grid points
- **Y-dimension**: [0, 100] with 50 grid points  
- **Z-dimension**: [0, 20] with 5 grid points
- **Total grid points**: 12,500

### Governing Equation
3D Darcy Flow:
```
∇·(a∇p) = 0
```
Expanded form:
```
a·∇²p + ∇a·∇p = 0
```
where:
- `p` is the pressure field (solution)
- `a` is the permeability field (input parameter)
- Source term `q = 0`

### Boundary Conditions (from Darcy_3d.pdf)
1. **Dirichlet boundaries** (Γ_D): Prescribed pressure `p = p₀`
   - Applied on: X=0 and X=100 faces
   
2. **Neumann boundaries** (Γ_N): No-flow condition `∇p·n = 0`
   - Applied on: Y=0, Y=100, Z=0, Z=20 faces
   - Since `v = -(k/μ)∇p`, no-flow means `∇p·n = 0`

## Key Files Modified

### 1. `utils/darcy_3d/gradfree_fun.py`
**Purpose**: Gradient-free physics loss calculation for 3D

**Key Features**:
- **Neighbor radius**: 8.0 (adjusted for physical domain [0,100]×[0,100]×[0,20])
- **Number of neighbors**: 50 (increased for 3D connectivity)
- **Batched gradient computation**: Handles (B, N, D) tensors
- **3D Hessian calculation**: For computing `∇²p = p_xx + p_yy + p_zz`

**Boundary Condition Methods**:
```python
loss_BC_Dirichlet(up, usol)  # Enforces p = p₀
loss_BC_Neumann(u_grad, boundary_points, normals)  # Enforces ∇p·n = 0
```

**Visualization**:
```python
visualize_neighborhood(x_f_train, num_samples=3)  # 3D neighborhood plot
```

### 2. `utils/darcy_3d/dataset_physics_poissons_super_resolution.py`
**Purpose**: Dataset loader for 3D data

**Key Changes**:
- Loads `permeability.npy` (1000, 12500) and `pressure.npy` (1000, 12500)
- Reshapes data to (batch, 50, 50, 5, 1)
- Generates 3D coordinate grid with physical scaling:
  ```python
  gridx = np.linspace(0, 100, 50)
  gridy = np.linspace(0, 100, 50)  
  gridz = np.linspace(0, 20, 5)
  ```
- Builds k-NN graph on 3D positions
- Computes Lipschitz embeddings for graph edges

### 3. `models/darcy_3d/Sp2GNO_frigate.py`
**Purpose**: Graph Fourier Neural Operator architecture

**Key Changes**:
- **Input dimension**: 4 (1 feature + 3D position)
- **get_grid()**: Returns physical coordinates [0,100]×[0,100]×[0,20]
- Uses `batch.pos` directly for 3D positional encoding

### 4. `experiments/Darcy_3D/train_physics_poissons_super_resolutions.py`
**Purpose**: Training script

**Training Configuration**:
```python
ntrain = 800
ntest = 100
batch_size = 1
learning_rate = 0.001
epochs = 400
num_wavelet_layers = 4
width = 48
num_of_frequency_to_learn = 32
k = 30  # neighbors
```

**Physics Loss Components**:
1. **PDE Loss**: `∇·(a∇p) = 0` across interior points
2. **Dirichlet BC Loss**: MSE on X=0 and X=100 faces
3. **Neumann BC Loss**: Currently implicit (no explicit ∇p·n=0 enforcement in code)

**Loss Weighting**:
```python
total_loss = 1000 * BC_loss + PDE_loss
```

**Gradient Accumulation**: Every B=10 batches

**Test Loss**: Computed in unnormalized space for fair comparison

## Data Pipeline

1. **Load**: Raw `.npy` files (1000 samples × 12500 points)
2. **Reshape**: (1000, 12500) → (1000, 50, 50, 5, 1)
3. **Normalize**: Gaussian normalization on permeability
4. **Graph Construction**: k-NN graph (k=30) on 3D positions
5. **Spectral Decomposition**: Compute graph Laplacian eigenvectors
6. **Batching**: DataLoader with batch_size=1

## Visualization

### Training Plots
- **Frequency**: Every 20 epochs
- **Samples**: 4 random test samples
- **Display**: Middle Z-slice (index 2 of 5)
- **Rows**: 
  1. Input permeability
  2. Ground truth pressure
  3. Predicted pressure
  4. Squared error

### Neighborhood Visualization
```python
gf.visualize_neighborhood(x_f_train, num_samples=3, save_path='neighborhood_check.png')
```
Shows 3D scatter of neighbors for sample points.

## Key Differences from 2D Poisson

| Aspect | 2D Poisson | 3D Darcy |
|--------|------------|----------|
| Domain | [0,1]×[0,1] | [0,100]×[0,100]×[0,20] |
| Grid | 65×65 or 86×86 | 50×50×5 |
| Equation | ∇²u = f | ∇·(a∇p) = 0 |
| BC | All Dirichlet | Mixed Dirichlet/Neumann |
| Neighbors | 12-20 | 50 |
| Radius | 0.0625 | 8.0 |
| Input dim | 3 (u + 2D pos) | 4 (a + 3D pos) |

## Running the Code

```bash
cd PI_Sp2GNO/pigno/experiments/Darcy_3D
python3 train_physics_poissons_super_resolutions.py
```

**Output**:
- `logs/training_logs_<timestamp>/`
  - `model.pt`: Best model checkpoint
  - `GraphFNO_Darcy_3D_Physics_Informed_Results/image_irregular/`: Training visualizations
  - `log.txt`: Training metrics

## Future Improvements

1. **Explicit Neumann BC**: Add gradient computation and `∇p·n=0` loss on Y/Z boundaries
2. **Adaptive radius**: Auto-tune based on local point density
3. **Multi-resolution**: Different resolutions for train/test
4. **Pressure normalization**: Normalize output for better training stability
5. **Loss scheduling**: Gradually increase PDE loss weight during training

## References

- FV-PIFNO Paper: "Advances in Water Resources 205 (2025) 105087"
- Original 2D implementation: `experiments/Poissons/`
- Data source: `/home/subhankar/PI-Sp2GNO/raw_data/FV-PIFNO/Darcy_3D/`



