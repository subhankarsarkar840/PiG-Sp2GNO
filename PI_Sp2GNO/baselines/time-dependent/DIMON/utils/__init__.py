"""
Utils package for Data-driven OPNN on 1D Burgers Equation
"""
from .model import opnn
from .utilities import (
    ParseArgument, to_numpy, generate_burgers_data,
    create_space_time_grid, LpLoss, count_parameters
)

__all__ = ['opnn', 'ParseArgument', 'to_numpy', 'generate_burgers_data',
           'create_space_time_grid', 'LpLoss', 'count_parameters']
