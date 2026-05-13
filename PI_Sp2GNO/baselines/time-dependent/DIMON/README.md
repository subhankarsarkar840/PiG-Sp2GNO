# Data-driven OPNN for 1D Burgers Equation

This repository contains a data-driven implementation of the Operator Neural Network (OPNN) for the 1D Burgers equation, designed to benchmark against physics-informed approaches.

## Directory Structure

```
PI_Sp2GNO/baselines/time-dependent/DIMON/
├── train_datadriven_dimon.py   # Main training script
├── utils/
│   ├── __init__.py
│   ├── model.py                # OPNN model definition
│   └── utilities.py            # Helper functions and data generation
├── CheckPts/                   # Model checkpoints (created during training)
└── Predictions/
    ├── Train/                  # Training predictions
    └── Test/                   # Test predictions
```

## Overview

The OPNN (Operator Neural Network) is based on the DeepONet architecture and learns to solve the 1D Burgers equation in a purely data-driven manner:

### Architecture

The model consists of three branches:

1. **Branch U**: Encodes the initial condition field `u₀(x)`
2. **Branch G**: Encodes PDE parameters (viscosity, etc.)
3. **Trunk**: Encodes query points `(t, x)` - space-time coordinates

The output is computed via tensor product between branch and trunk outputs:
```
u(t, x) = Branch_U(u₀) ⊗ Trunk(t, x) * Branch_G(params)
```

### Time Handling

Time is treated as an input coordinate, concatenated with spatial coordinates:
- Input: `[t, x]` tuple for each query point
- The trunk network learns to encode space-time coordinates
- This enables mesh-free prediction at arbitrary (t, x) locations

## Usage

### Basic Training

```bash
cd PI_Sp2GNO/baselines/time-dependent/DIMON
python train_datadriven_dimon.py --epochs 50000 --ntrain 1000 --ntest 100
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 50000 | Number of training epochs |
| `--device` | 'cuda' | Computing device ('cuda' or 'cpu') |
| `--save-step` | 5000 | Checkpoint saving frequency |
| `--lr` | 0.0002 | Learning rate |
| `--ntrain` | 1000 | Number of training samples |
| `--ntest` | 100 | Number of test samples |
| `--vis-predictions` | 1 | Visualize predictions |

### Testing Mode

```bash
python train_datadriven_dimon.py --test-model 1
```

## Output Files

- `train_loss.txt` / `test_loss.txt`: Training history
- `loss_history.png`: Loss curve visualization
- `test_comparison_heatmap.png`: True vs Predicted heatmaps
- `rel_l2_test.txt`: Relative L2 errors for test cases
- `Predictions/Train/`: Per-sample training predictions
- `Predictions/Test/`: Per-sample test predictions

## Comparison with Physics-Informed Approach

This data-driven approach can be compared with the physics-informed implementation at:
`PI_Sp2GNO/pigno/experiments/Burgers1D/train_physics_1dburgers.py`

### Key Differences

| Aspect | Data-Driven (OPNN) | Physics-Informed |
|--------|-------------------|------------------|
| Training Data | Requires simulation data | No data needed |
| Physics Loss | MSE on training data | PDE residual |
| Generalization | Limited to data distribution | Can extrapolate |
| Computational Cost | Lower (forward pass only) | Higher (autograd) |

## References

- Original OPNN: [DeepONet: Learning nonlinear operators for identifying differential equations](https://arxiv.org/abs/2110.14184)
- Burgers Equation: `u_t + u*u_x = ν*u_xx`
