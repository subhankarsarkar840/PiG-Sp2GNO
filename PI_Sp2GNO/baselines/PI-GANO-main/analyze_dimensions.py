#!/usr/bin/env python3
"""
Analyze data loaders to determine M_shape and M_par for DIMON model
"""
import torch
import yaml
import sys
import os

# Add lib to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lib'))

from utils_data import generate_darcy_data_loader, generate_plate_stress_data_loader

class Args:
    def __init__(self, model='DIMON', data='Darcy_DG', phase='train', geo_node='vary_bound_sup'):
        self.model = model
        self.data = data
        self.phase = phase
        self.geo_node = geo_node

print("=" * 80)
print("ANALYZING DARCY DATA")
print("=" * 80)

# Load Darcy config
with open('./configs/DIMON_Darcy_DG.yaml', 'r') as f:
    darcy_config = yaml.load(f, yaml.FullLoader)

# Load Darcy data
args_darcy = Args(data='Darcy_DG')
try:
    train_loader, val_loader, test_loader, num_nodes_list = generate_darcy_data_loader(args_darcy, darcy_config)

    # num_nodes_list = (max_pde_nodes, max_bc_nodes, max_par_nodes)
    max_pde_nodes, max_bc_nodes, max_par_nodes = num_nodes_list

    print(f"\nDarcy Data Dimensions:")
    print(f"  max_pde_nodes: {max_pde_nodes}")
    print(f"  max_bc_nodes: {max_bc_nodes}")
    print(f"  max_par_nodes: {max_par_nodes}")

    # For DIMON, M_shape corresponds to BC nodes (shape coordinates)
    # M_par corresponds to parameter nodes
    M_par_darcy = max_par_nodes
    M_shape_darcy = max_bc_nodes

    print(f"\n✓ DARCY DIMENSIONS:")
    print(f"  M_par = {M_par_darcy} (max parameter nodes, each has 3D)")
    print(f"  M_shape = {M_shape_darcy} (max BC/shape nodes, each has 2D)")
    print(f"  → Branch 1 input: 2 * {M_shape_darcy} = {2 * M_shape_darcy}")
    print(f"  → Branch 2 input: 3 * {M_par_darcy} = {3 * M_par_darcy}")

except Exception as e:
    print(f"Error loading Darcy data: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("ANALYZING PLATE DATA")
print("=" * 80)

# Load Plate config
with open('./configs/DIMON_plate_stress_DG.yaml', 'r') as f:
    plate_config = yaml.load(f, yaml.FullLoader)

# Load Plate data
args_plate = Args(data='plate_stress_DG')
try:
    train_loader, val_loader, test_loader, num_nodes_list, params = generate_plate_stress_data_loader(args_plate, plate_config)

    # num_nodes_list = (max_pde_nodes, max_bcxy_nodes, max_bcy_nodes, max_par_nodes)
    max_pde_nodes, max_bcxy_nodes, max_bcy_nodes, max_par_nodes = num_nodes_list

    print(f"\nPlate Data Dimensions:")
    print(f"  max_pde_nodes: {max_pde_nodes}")
    print(f"  max_bcxy_nodes: {max_bcxy_nodes}")
    print(f"  max_bcy_nodes: {max_bcy_nodes}")
    print(f"  max_par_nodes: {max_par_nodes}")

    # For DIMON, M_shape corresponds to BC nodes
    # M_par corresponds to parameter nodes
    M_par_plate = max_par_nodes
    M_shape_plate = max_bcxy_nodes + max_bcy_nodes  # Total BC nodes

    print(f"\n✓ PLATE DIMENSIONS:")
    print(f"  M_par = {M_par_plate} (max parameter nodes, each has 4D)")
    print(f"  M_shape = {M_shape_plate} (max BC nodes = bcxy + bcy, each has 2D)")
    print(f"  → Branch 1 input: 2 * {M_shape_plate} = {2 * M_shape_plate}")
    print(f"  → Branch 2 input: 4 * {M_par_plate} = {4 * M_par_plate}")

except Exception as e:
    print(f"Error loading Plate data: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("SUMMARY - UPDATE YOUR CONFIGS")
print("=" * 80)

try:
    print("\n📝 DARCY (DIMON_Darcy_DG.yaml):")
    print(f"   M_shape: {M_shape_darcy}")
    print(f"   M_par: {M_par_darcy}")
    print(f"   branch1_dim: [{2*M_shape_darcy}, 128, 128, 128]")
    print(f"   branch2_dim: [{3*M_par_darcy}, 128, 128, 128]")
except:
    pass

try:
    print("\n📝 PLATE (DIMON_plate_stress_DG.yaml):")
    print(f"   M_shape: {M_shape_plate}")
    print(f"   M_par: {M_par_plate}")
    print(f"   branch1_dim: [{2*M_shape_plate}, 128, 128, 128]")
    print(f"   branch2_dim: [{4*M_par_plate}, 128, 128, 128]")
except:
    pass
