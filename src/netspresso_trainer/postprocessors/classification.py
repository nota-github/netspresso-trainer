# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from typing import Optional

import torch

from ..models.utils import ModelOutput

TOPK_MAX = 20


class ClassificationPostprocessor():
    def __init__(self, conf_model):
        pass

    def __call__(self, outputs: ModelOutput, k: Optional[int]=None):
        pred = outputs['pred']
        maxk = min(TOPK_MAX, pred.size()[1])
        if k:
            maxk = min(k, maxk)
        conf_score = torch.softmax(pred, dim=-1)
        logits, pred = conf_score.topk(maxk, 1, True, True)
        return pred.detach().cpu().numpy(), logits.detach().cpu().numpy()
