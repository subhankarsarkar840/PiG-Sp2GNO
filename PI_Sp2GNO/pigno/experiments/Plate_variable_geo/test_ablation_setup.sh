#!/bin/bash
# Quick test script to verify the ablation study setup

echo "Testing Ablation Study Setup for Plate Variable Geometry"
echo "=========================================================="
echo ""

# Check if conda environment is activated
if [[ "$CONDA_DEFAULT_ENV" != "BGCN_torch" ]]; then
    echo "ERROR: Conda environment 'BGCN_torch' is not activated!"
    echo "Please run: conda activate BGCN_torch"
    exit 1
fi

echo "✓ Conda environment BGCN_torch is active"
echo ""

# Check if data file exists
DATA_PATH="../../../../raw_data/PI-GANO/Plate/plate_stress_DG.mat"
if [ ! -f "$DATA_PATH" ]; then
    echo "ERROR: Data file not found at $DATA_PATH"
    exit 1
fi

echo "✓ Data file exists: $DATA_PATH"
echo ""

# Try importing required modules
python3 << EOF
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

try:
    import torch
    print("✓ PyTorch imported successfully")
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    
    import pandas as pd
    print("✓ Pandas imported successfully")
    
    from utils.plate_GANO.plate_gano_dataset_interpolate import PlateGANODataset
    print("✓ PlateGANODataset imported successfully")
    
    from models.plate_gano.Sp2GNO_frigate_variable_nodes_interpolate import GraphFNO
    print("✓ GraphFNO model imported successfully")
    
    from utils.plate_GANO import gradfree_fun_final as gradfree_fun
    print("✓ Gradient-free functions imported successfully")
    
    print("\n✓ All imports successful! Ready to run ablation study.")
    
except Exception as e:
    print(f"\n✗ Import failed: {e}")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================================="
    echo "Setup verification PASSED!"
    echo "You can now run the ablation study:"
    echo ""
    echo "  python ablation_stochastic_projection_plate.py"
    echo ""
    echo "Note: Full ablation study will take 6-12 hours."
    echo "=========================================================="
else
    echo ""
    echo "Setup verification FAILED!"
    exit 1
fi
