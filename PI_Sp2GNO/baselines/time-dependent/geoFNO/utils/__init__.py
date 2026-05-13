"""
Utils package for Data-driven GeoFNO on 1D Burgers Equation
"""
from .model import FNO1d
from .utilities import (
    ParseArgument, to_numpy, generate_burgers_data,
    create_space_time_grid, LpLoss, count_parameters
)

__all__ = ['FNO1d', 'ParseArgument', 'to_numpy', 'generate_burgers_data',
           'create_space_time_grid', 'LpLoss', 'count_parameters']
