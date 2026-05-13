# Boundary Condition Implementations for 3D Darcy Flow

This directory contains **two different boundary condition implementations** for the 3D Darcy flow problem. You can easily switch between them by changing a single import statement in the training script.

---

## Available Implementations

### 1. **Mixed Boundary Conditions** (`gradfree_fun.py`)
**Based on Figure 2 from Darcy_3d.pdf**

- **Dirichlet BC** on X-faces (X=0 and X=100)
  - Prescribed pressure at inlet and outlet
  - Weight: 1.0 (adjustable in code)
  
- **Neumann BC** on Y-faces and Z-faces (Y=0, Y=100, Z=0, Z=20)
  - No-flow condition: ∇p·n = 0
  - Represents impermeable walls
  - Weight: 1.0 (adjustable in code)
  
- **PDE Loss** in interior
  - ∇·(k∇p) = 0
  - Weight: 1000.0 (adjustable in code)

**Use case:** Reservoir flow with prescribed pressure difference and confined by impermeable boundaries.

---

### 2. **Dirichlet BC on All Faces** (`gradfree_fun_dirichlet.py`)
**Follows the original 2D Poisson implementation pattern**

- **Dirichlet BC** on ALL 6 faces
  - X=0, X=100, Y=0, Y=100, Z=0, Z=20
  - All boundaries have prescribed pressure values from data
  - Weight: 1000.0
  
- **PDE Loss** in interior
  - ∇·(k∇p) = 0
  - Weight: 1.0

**Use case:** When you have known pressure values on all boundaries (fully prescribed problem).

---

## How to Switch Between Implementations

### In `train_physics_poissons_super_resolutions.py`, lines 11-15:

**For Mixed BC (Dirichlet + Neumann):**
```python
### CHOOSE BOUNDARY CONDITION IMPLEMENTATION ###
# Option 1: Mixed BC (Dirichlet on X-faces, Neumann on Y/Z-faces) - Figure 2 from paper
from utils.darcy_3d import gradfree_fun

# Option 2: Dirichlet BC on ALL faces (original 2D Poisson style)
# from utils.darcy_3d import gradfree_fun_dirichlet as gradfree_fun
```

**For Dirichlet BC on All Faces:**
```python
### CHOOSE BOUNDARY CONDITION IMPLEMENTATION ###
# Option 1: Mixed BC (Dirichlet on X-faces, Neumann on Y/Z-faces) - Figure 2 from paper
# from utils.darcy_3d import gradfree_fun

# Option 2: Dirichlet BC on ALL faces (original 2D Poisson style)
from utils.darcy_3d import gradfree_fun_dirichlet as gradfree_fun
```

Simply **comment/uncomment** the appropriate import line!

---

## Comparison Table

| Feature | Mixed BC | Dirichlet All Faces |
|---------|----------|---------------------|
| **File** | `gradfree_fun.py` | `gradfree_fun_dirichlet.py` |
| **X-faces (0, 100)** | Dirichlet (weight 1.0) | Dirichlet (part of 1000) |
| **Y-faces (0, 100)** | Neumann no-flow (weight 1.0) | Dirichlet (part of 1000) |
| **Z-faces (0, 20)** | Neumann no-flow (weight 1.0) | Dirichlet (part of 1000) |
| **PDE interior** | Weight 1000.0 | Weight 1.0 |
| **Based on** | Paper Figure 2 | Original 2D code |
| **Loss components** | 3 (PDE, Dirichlet, Neumann) | 2 (PDE, BC) |
| **Physical scenario** | Confined reservoir flow | Fully prescribed problem |

---

## Loss Weights

### Mixed BC (Current in `gradfree_fun.py`):
```python
total_loss = 1000.0*pde_loss + 1.0*neumann_loss + 1.0*dirichlet_loss
```
**Note:** These can be adjusted in line 441 of `gradfree_fun.py`

### Dirichlet All Faces (in `gradfree_fun_dirichlet.py`):
```python
total_loss = 1000.0*bc_loss + pde_loss
```
**Matches original 2D Poisson implementation**

---

## Training Script Compatibility

The training script (`train_physics_poissons_super_resolutions.py`) is **fully compatible** with both implementations:

- Both use the same interface: `gf.loss(x_pf, y_pf, y_target, x_f_train, p_index, invp_index, sx, sy, sz)`
- Logging automatically adapts to show available loss components
- No other code changes needed

---

## Testing Your Changes

After switching implementations:

1. **Save the file** (`Ctrl+S`)
2. **Run the training script**:
   ```bash
   cd PI_Sp2GNO/pigno/experiments/Darcy_3D
   python train_physics_poissons_super_resolutions.py
   ```
3. **Check the logs** - the loss breakdown will show:
   - Mixed BC: PDE, Neumann, Dirichlet
   - Dirichlet All: PDE, BC (all faces)

---

## Recommendations

- **Use Mixed BC** if your problem matches the paper's setup (Figure 2):
  - Flow driven by pressure difference along X
  - Impermeable walls on Y and Z boundaries
  
- **Use Dirichlet All Faces** if:
  - You have measured/known pressure on all boundaries
  - Testing compatibility with original 2D code
  - Comparing with fully prescribed problems

---

## Files Modified

1. ✅ `utils/darcy_3d/gradfree_fun.py` - Mixed BC implementation
2. ✅ `utils/darcy_3d/gradfree_fun_dirichlet.py` - **NEW** Dirichlet all faces
3. ✅ `experiments/Darcy_3D/train_physics_poissons_super_resolutions.py` - Flexible import
4. ✅ `experiments/Darcy_3D/BOUNDARY_CONDITIONS.md` - Detailed BC documentation
5. ✅ `experiments/Darcy_3D/README_BC_IMPLEMENTATIONS.md` - **This file**

---

## Questions?

If you want to modify loss weights or boundary condition logic:
- **Mixed BC**: Edit `utils/darcy_3d/gradfree_fun.py` (line 441 for weights)
- **Dirichlet All**: Edit `utils/darcy_3d/gradfree_fun_dirichlet.py` (line 293 for weights)

The training script will automatically use whichever implementation you import!



