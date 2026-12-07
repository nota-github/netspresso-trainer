# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor

from .environment import get_device

__all__ = ['save_exir']


def save_exir(model: nn.Module, f: Union[str, Path], sample_input: Tensor):
    if not hasattr(torch, 'export'):
        logger.warning("Current torch version does not support torch.export. Please upgrade torch.")
        return
    sample_input = sample_input.to(get_device(model))
    exported_program = torch.export.export(model, (sample_input, ))
    torch.export.save(exported_program, f)
    return exported_program
