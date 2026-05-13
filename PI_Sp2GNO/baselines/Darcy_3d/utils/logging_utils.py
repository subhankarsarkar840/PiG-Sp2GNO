"""
Logging utilities for Darcy 3D training
"""
import os
from datetime import datetime
import logging
import shutil


def setup_logging(log_folder, log_level=logging.INFO):
    """Configure logging"""
    logging.basicConfig(
        level=log_level, 
        format='%(message)s',
        filename=os.path.join(log_folder, "log.txt"), 
        filemode='w'
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO) 
    logging.getLogger('').addHandler(console)


def create_log_folder(dataset_name):
    """Create a folder with a timestamp for logging"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_folder = f"logs/training_logs_{timestamp}"
    os.makedirs(log_folder, exist_ok=True)
    path = f'./{log_folder}/{dataset_name}_Results/'
    path_model = path + 'model/'
    path_image_test = path + 'images/'
    os.makedirs(path_model, exist_ok=True)
    os.makedirs(path_image_test, exist_ok=True)

    return log_folder, path_model, path_image_test


def save_results(log_folder, results, training_info):
    """Save results to a text file"""
    with open(os.path.join(log_folder, "results.txt"), "w") as results_file:
        results_file.write(results)
        results_file.write("\n\nTraining Loop Information:\n")
        results_file.write(training_info)
        results_file.write("\n")
