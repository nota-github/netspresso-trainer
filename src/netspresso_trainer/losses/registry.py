# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from .common import CrossEntropyLoss, SigmoidFocalLoss
from .detection import DETRLoss, RetinaNetLoss, YOLOFastestLoss, YOLOv9Loss, YOLOXLoss
from .pose_estimation import RTMCCLoss
from .segmentation import PIDNetLoss, SegCrossEntropyLoss

LOSS_DICT = {
    'cross_entropy': CrossEntropyLoss,
    'seg_cross_entropy': SegCrossEntropyLoss,
    'pidnet_loss': PIDNetLoss,
    'yolox_loss': YOLOXLoss,
    'yolofastest_loss': YOLOFastestLoss,
    'yolov9_loss': YOLOv9Loss,
    'retinanet_loss': RetinaNetLoss,
    'detr_loss': DETRLoss,
    'focal_loss': SigmoidFocalLoss,
    'rtmcc_loss': RTMCCLoss,
}

PHASE_LIST = ['train', 'valid', 'test']
