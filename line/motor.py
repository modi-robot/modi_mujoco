"""Uniform first-order motor bandwidth for checkpoints trained with this model."""
import torch

def smooth_commands(raw, previous):
    rate = torch.tensor([.44] * 7 + [.74]).repeat(2)
    change = torch.tensor([.265] * 7 + [.55]).repeat(2)
    return previous + ((raw.cpu() - previous) * rate).clamp(-change, change)

def needs_filter(meta):
    return meta.get('curriculum') == 'steady-v1' or meta.get('motor_filter', False)
