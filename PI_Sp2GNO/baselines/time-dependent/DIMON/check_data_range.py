import numpy as np
import sys

data_path = '/scratch/scai/phd/aiz228171/PI-Sp2GNO_review_1/raw_data/ArDensED/Burgers1D/validation_data'

u = np.load(f'{data_path}/u0.npy')
print(f'Case 0 shape: {u.shape}')
print(f'Min: {u.min():.6f}, Max: {u.max():.6f}, Mean: {u.mean():.6f}, Std: {u.std():.6f}')

u = np.load(f'{data_path}/u50.npy')
print(f'\nCase 50 shape: {u.shape}')
print(f'Min: {u.min():.6f}, Max: {u.max():.6f}, Mean: {u.mean():.6f}, Std: {u.std():.6f}')
