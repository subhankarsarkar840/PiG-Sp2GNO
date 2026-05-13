# Data-driven GeoFNO for 1D Burgers Equation

This repository contains a data-driven implementation of the Fourier Neural Operator (GeoFNO) for the 1D Burgers equation, designed to benchmark against physics-informed approaches.

## Directory Structure

```
PI_Sp2GNO/baselines/time-dependent/geoFNO/
├── train_datadriven_geofno.py   # Main training script
├── utils/
│   ├── __init__.py
│   ├── model.py                # FNO1d model definition
│   └── utilities.py            # Helper functions and data generation
├── CheckPts/                   # Model checkpoints (created during training)
└── Predictions/
    ├── Train/                  # Training predictions
    └── Test/                   # Test predictions
```

## Overview

The GeoFNO (Fourier Neural Operator) learns to solve the 1D Burgers equation in a purely data-driven manner using an autoregressive approach:

### Architecture

The model consists of:
1. **Input Layer**: Lifts input to channel dimension using `fc0`
2. **Fourier Layers**: 4 layers of spectral convolution with residual connections
   - `SpectralConv1d`: Performs FFT, linear transform in frequency domain, and inverse FFT
   - `Conv1d`: Standard convolution for residual connections
3. **Output Layers**: Projects from channel space to output using `fc1` and `fc2`

### Autoregressive Training

The model is trained in an autoregressive fashion:
- **Input**: Previous `T_in` time steps `[batch, num_pts, T_in]`
- **Output**: Next time step `[batch, num_pts, 1]`
- **Rollout**: The predicted output is fed back as input for the next time step

This allows the model to predict the full time evolution by iteratively applying the learned operator.

### Time Handling

Time is handled through the autoregressive mechanism:
- The model learns to predict one time step ahead
- Multiple predictions are chained together to generate full trajectories
- This enables flexible prediction at arbitrary time horizons

## Usage

### Basic Training

```bash
cd PI_Sp2GNO/baselines/time-dependent/geoFNO
python train_datadriven_geofno.py --epochs 50000 --ntrain 150 --ntest 50
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 50000 | Number of training epochs |
| `--device` | 'cuda' | Computing device ('cuda' or 'cpu') |
| `--save-step` | 5000 | Checkpoint saving frequency |
| `--lr` | 0.0002 | Learning rate |
| `--batch-size` | 32 | Batch size |
| `--ntrain` | 150 | Number of training samples |
| `--ntest` | 50 | Number of test samples |
| `--vis-predictions` | 1 | Visualize predictions |
| `--T-in` | 10 | Number of input time steps |
| `--T-out` | 10 | Number of output time steps |
| `--modes` | 16 | Number of Fourier modes |
| `--width` | 32 | Network width |

### Testing Mode

```bash
python train_datadriven_geofno.py --test-model 1
```

## Output Files

- `train_loss.txt` / `test_loss.txt`: Training history
- `loss_history.png`: Loss curve visualization
- `rel_l2_test.txt`: Relative L2 errors for test cases
- `CheckPts/model_best.pt`: Best model checkpoint
- `CheckPts/model_final.pt`: Final model checkpoint
- `Predictions/Train/`: Per-sample training predictions
- `Predictions/Test/`: Per-sample test predictions with heatmaps

## Comparison with Physics-Informed Approach

This data-driven approach can be compared with the physics-informed implementation at:
`PI_Sp2GNO/pigno/experiments/Burgers1D/train_physics_1dburgers.py`

### Key Differences

| Aspect | Data-Driven (GeoFNO) | Physics-Informed |
|--------|----------------------|------------------|
| Training Data | Requires simulation data | No data needed |
| Loss Function | MSE on training data | PDE residual |
| Generalization | Limited to data distribution | Can extrapolate |
| Computational Cost | Lower (forward pass only) | Higher (autograd) |
| Training Mode | Autoregressive rollout | Physics constraints |

## Model Architecture Details

### SpectralConv1d

The 1D Fourier layer performs:
1. **FFT**: Transform input to frequency domain
2. **Linear Transform**: Apply learnable weights to Fourier modes
3. **Inverse FFT**: Transform back to physical space

This captures global spatial dependencies efficiently.

### FNO1d

The full network:
- Input: `[batch, num_pts, T_in + 1]` (time steps + spatial grid)
- 4 Fourier layers with residual connections
- GELU activation
- Output: `[batch, num_pts, 1]` (next time step)

## References

- Original FNO: [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895)
- Burgers Equation: `u_t + u*u_x = ν*u_xx`
- Autoregressive approach: Inspired by WNO implementation for time-dependent problems

## Data Format

The training data consists of:
- **Input**: First `T_in` time steps of each trajectory
- **Target**: Next `T_out` time steps
- **Spatial Grid**: 513 points from x ∈ [0, 1]
- **Time Grid**: 2002 time steps from t ∈ [0, 2.0]

Data files are stored as `u{i}.npy` with shape `(2002, 513)` for i = 0, 1, ..., 199.
