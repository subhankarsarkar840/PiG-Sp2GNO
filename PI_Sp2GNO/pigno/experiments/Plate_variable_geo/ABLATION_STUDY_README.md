# Ablation Study: Stochastic Projection Hyperparameters for Plate Variable Geometry

## Overview

This ablation study analyzes how the stochastic projection hyperparameters (`r` - radius and `N_b` - number of neighbors) affect the gradient computation accuracy and overall model performance for the plate variable geometry experiment.

## File

- **`ablation_stochastic_projection_plate.py`**: Main ablation study script

## Usage

### Activate Environment

```bash
conda activate BGCN_torch
```

### Run the Ablation Study

```bash
cd PI_Sp2GNO/pigno/experiments/Plate_variable_geo
python ablation_stochastic_projection_plate.py
```

## Configuration

### Default Hyperparameter Grid

The script tests the following combinations:
- **Radius values (r)**: `[0.5, 0.75, 1.0, 1.25, 1.5]`
- **Neighbor values (N_b)**: `[8, 12, 16, 20, 24]`

This results in **25 total configurations** to evaluate.

### Training Settings per Configuration

- **Epochs**: 1000
- **Learning rate**: 0.001
- **Batch size**: 1 (single sample processing)
- **Model width**: 64
- **Wavelet layers**: 6
- **KNN neighbors (graph)**: 20

### Customizing the Grid

To modify the hyperparameter ranges, edit these lines in the script:

```python
# Line 54-55
radius_values = [0.5, 0.75, 1.0, 1.25, 1.5]
neighbor_values = [8, 12, 16, 20, 24]
```

## Output

The script creates a timestamped folder with all results:

```
ablation_logs/stochastic_projection_ablation_plate_YYYYMMDD_HHMMSS/
├── ablation_study.log              # Detailed training log
├── ablation_results.csv            # Complete results table
├── ablation_results_pivot.csv      # Pivot table (N_b × r)
└── ablation_heatmap.pdf            # Visualization of results
```

### Results Table Format

**`ablation_results.csv`**:
| config_id | radius_r | neighbors_Nb | best_test_loss | best_epoch |
|-----------|----------|--------------|----------------|------------|
| 1         | 0.5      | 8            | 0.XXXX         | XXX        |
| 2         | 0.5      | 12           | 0.XXXX         | XXX        |
| ...       | ...      | ...          | ...            | ...        |

**`ablation_results_pivot.csv`**: Pivot table with `N_b` as rows and `r` as columns, showing `best_test_loss` for each combination.

## Expected Runtime

- **Per configuration**: ~15-30 minutes (1000 epochs with 450 training samples)
- **Total time**: ~6-12 hours for 25 configurations

The script saves intermediate results after each configuration, so it can be interrupted and resumed.

## Key Features

1. **Incremental Saving**: Results are saved after each configuration completes
2. **Error Handling**: Failed configurations are logged but don't stop the study
3. **Detailed Logging**: All training progress is logged to file and console
4. **Visualization**: Automatic heatmap generation showing performance across hyperparameter space
5. **Best Configuration Detection**: Automatically identifies optimal (r, N_b) pair

## Differences from Darcy Star Ablation

1. **Batch Size**: Uses batch_size=1 (vs batch_size=8 for Darcy)
2. **Gradient Computation**: Uses plate-specific gradient-free implementation
3. **Loss Function**: Includes structural mechanics PDE loss + boundary conditions
4. **Hyperparameter Ranges**: Adjusted for plate geometry characteristics

## Interpreting Results

- **Lower test loss** = Better gradient approximation
- Look for "sweet spot" in the pivot table where test loss is minimized
- Consider trade-off between accuracy (`N_b`) and computational cost
- Check heatmap for trends (e.g., does performance plateau at certain values?)

## Next Steps After Ablation

Once you identify the best (r, N_b) pair:

1. Update `train_physics_GANO_plate_interpolate.py`:
   ```python
   # Line 130
   gf = gradfree_fun.gradientfree().cuda()
   ```
   
   Replace with:
   ```python
   class CustomGradFree(gradfree_fun.gradientfree):
       def __init__(self):
           super(CustomGradFree, self).__init__()
           self.nr = <optimal_N_b>
           self.radius = <optimal_r>
   
   gf = CustomGradFree().cuda()
   ```

2. Run full training with optimal hyperparameters
3. Compare results with baseline

## Troubleshooting

### CUDA Out of Memory
- Reduce `epochs` to 500-800
- Ensure batch_size=1

### Gradient Computation Errors
- Check that radius is large enough for neighborhood
- Verify that N_b < number of points within radius

### All Configurations Fail
- Check data path is correct
- Verify conda environment is activated
- Review log file for specific error messages
