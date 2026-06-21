import torch
import logging
from typing import Optional


def check_valid_tensor(
    input_tensor: Optional[torch.Tensor], name: str = "tensor"
) -> None:
    """
    Check if a tensor contains NaN or Inf values and log a warning if found.

    Args:
        input_tensor: The tensor to check
        name: Name of the tensor for logging purposes
    """
    if input_tensor is not None:
        if torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any():
            logging.warning(f"NaN or Inf found in tensor: {name}")
