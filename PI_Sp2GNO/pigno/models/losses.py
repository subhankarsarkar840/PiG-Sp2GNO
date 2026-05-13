import torch

def custom_mse_loss(x, y):
    return torch.mean((x - y) ** 2)
