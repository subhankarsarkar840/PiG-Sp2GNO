# Custom DIMON Model for PI-DCON

This directory contains modified training scripts and model configuration for the custom DIMON model with proper parameter dimension handling.

## Files Created

### Training Scripts
- **exp_supervised_darcy_custom.py** - Modified Darcy supervised training script
- **exp_supervised_plate_custom.py** - Modified Plate supervised training script

### Model
- **model_dimon_custom.py** - Modified DIMON model with:
  - Dynamic branch input dimensions based on M_shape and M_par
  - Auto-detection of problem type (Darcy vs Plate)
  - Proper BC node extraction and flattening
  - Correct output shapes for all M points

### Configuration Files
- **configs/DIMON_Darcy_star_custom.yaml** - Darcy configuration with:
  - M_shape: 456 (geometry-independent BC nodes)
  - M_par: 456 (BC nodes with 3D parameters)
  - branch1_dim: [912, 128, 128, 128] (2*456)
  - branch2_dim: [1368, 128, 128, 128] (3*456)
  - epochs: 1000

- **configs/DIMON_plate_dis_high_custom.yaml** - Plate configuration with:
  - M_shape: 162 (geometry-independent load nodes)
  - M_par: 162 (load nodes with 4D parameters)
  - branch1_dim: [324, 128, 128, 128] (2*162)
  - branch2_dim: [648, 128, 128, 128] (4*162)
  - epochs: 1000

## Key Differences from Original

### Geometry Independence
- Data in PI-DCON is **geometry-independent**: BC/load nodes are fixed across all samples
- No need to extract BC nodes from larger sets - they're provided directly
- Both branch networks take flattened vectors of fixed size

### Model Architecture
- **Branch 1**: Takes flattened BC coordinates (2*M_shape)
- **Branch 2**: Takes flattened parameters (3*M_par for Darcy, 4*M_par for Plate)
- **Trunk**: Takes evaluation points (M_eval, 2)
- Auto-detects problem type from parameter dimension

## Running the Scripts

### Darcy Supervised Training
```bash
python exp_supervised_darcy_custom.py --model DIMON --data Darcy_star
```

### Plate Supervised Training
```bash
python exp_supervised_plate_custom.py --model DIMON --data plate_dis_high
```

## Important Notes

1. The configs use the naming convention: `DIMON_<dataset>_custom.yaml`
2. The model automatically reads M_shape and M_par from config
3. Both supervised scripts remain compatible with FNO2d model as well
4. Epochs set to 1000 for better convergence on PI-DCON data

