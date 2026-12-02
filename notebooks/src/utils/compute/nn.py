import torch.nn as nn


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params) for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable