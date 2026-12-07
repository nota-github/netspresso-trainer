# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

import logging
from typing import TypedDict

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis

from .environment import get_device


def get_params_and_flops(model, sample_input: torch.Tensor):
    if not isinstance(model, nn.Module): # Only support nn.Module
        return 0, 0
    sample_input = sample_input.to(get_device(model))
    # From v0.0.9
    flops, params = _params_and_flops_fvcore(model, sample_input)

    return flops, params

def _params_and_flops_fvcore(model: nn.Module, sample_input: torch.Tensor):
    fvcore_logger = logging.getLogger('fvcore')
    fvcore_logger.setLevel(logging.CRITICAL)
    # According to https://detectron2.readthedocs.io/en/latest/modules/fvcore.html#fvcore.nn.FlopCountAnalysis,
    # fvcore's one flop is equivalent to one multiply-add operation. This is considered as a MAC operation.
    flops = FlopCountAnalysis(model, sample_input).total() * 2 # Multiply by 2 to get FLOPs
    params = sum(p.numel() for p in model.parameters())
    return flops, params
