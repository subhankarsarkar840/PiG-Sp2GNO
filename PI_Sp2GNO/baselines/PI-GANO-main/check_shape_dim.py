#!/usr/bin/env python3
"""
Check actual shape_coor dimensions in plate data
"""
import torch
import yaml
import sys
import os

# Add lib to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lib'))

from utils_data import generate_plate_stress_data_loader

class Args:
    def __init__(self, model='DIMON', data='plate_stress_DG', phase='train', geo_node='vary_bound_sup'):
        self.model = model
        self.data = data
        self.phase = phase
        self.geo_node = geo_node

# Load Plate config
with open('./configs/DIMON_plate_stress_DG.yaml', 'r') as f:
    plate_config = yaml.load(f, yaml.FullLoader)

args_plate = Args(data='plate_stress_DG')
train_loader, val_loader, test_loader, num_nodes_list, params = generate_plate_stress_data_loader(args_plate, plate_config)

# Get first batch
for batch_data in train_loader:
    print(f"Number of items in batch: {len(batch_data)}")

    for i, item in enumerate(batch_data):
        if isinstance(item, torch.Tensor):
            print(f"  Item {i}: shape = {item.shape}")
        else:
            print(f"  Item {i}: type = {type(item)}")

    # Unpack the batch based on actual number of items
    if len(batch_data) == 6:
        par, shape_coor, shape_flag, t, ux, uy = batch_data
        print(f"\n✓ Found 6 items: par, shape_coor, shape_flag, t, ux, uy")
    else:
        print(f"\nUnexpected number of items: {len(batch_data)}")
        break

    print(f"\n=== ACTUAL DATA SHAPES ===")
    print(f"par: {par.shape}")
    print(f"shape_coor: {shape_coor.shape}")
    print(f"shape_flag: {shape_flag.shape}")
    print(f"t: {t.shape}")
    print(f"ux: {ux.shape}")
    print(f"uy: {uy.shape}")

    # Check what shape_coor actually is
    print(f"\nshape_coor details:")
    print(f"  Batch size: {shape_coor.shape[0]}")
    print(f"  Max number of shape points: {shape_coor.shape[1]}")
    print(f"  Coordinate dimension: {shape_coor.shape[2]}")

    M_shape = shape_coor.shape[1]
    M_par = par.shape[1]

    print(f"\n✓ ACTUAL M_shape (from shape_coor): {M_shape}")
    print(f"✓ ACTUAL M_par (from par): {M_par}")

    break
