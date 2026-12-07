# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from pathlib import Path
from typing import Callable, Dict, List, Type

import torch.nn as nn

from .backbones import (
    cspdarknet,
    efficientformer,
    gelan,
    mixnet,
    mixtransformer,
    mobilenetv3,
    mobilenetv4,
    mobilevit,
    resnet,
    shufflenetv2,
    vit,
)
from .base import ClassificationModel, DetectionModel, PoseEstimationModel, SegmentationModel, TaskModel
from .full import pidnet
from .heads.classification import fc, fc_conv
from .heads.detection import (
    anchor_decoupled_head,
    anchor_free_decoupled_head,
    rtdetr_head,
    yolo_detection_head,
    yolo_fastest_head_v2,
)
from .heads.pose_estimation import rtmcc
from .heads.segmentation import all_mlp_decoder
from .necks import fpn, lightfpn, rtdetr_hybrid_encoder, yolopafpn, yolov9fpn

MODEL_BACKBONE_DICT: Dict[str, Callable[..., nn.Module]] = {
    'resnet': resnet,
    'mobilenetv3': mobilenetv3,
    'mobilenetv4': mobilenetv4,
    'mixtransformer': mixtransformer,
    'mobilevit': mobilevit,
    'vit': vit,
    'efficientformer': efficientformer,
    'cspdarknet': cspdarknet,
    'shufflenetv2': shufflenetv2,
    'mixnet': mixnet,
    'gelan': gelan,
}

MODEL_NECK_DICT: Dict[str, Callable[..., nn.Module]] = {
    'fpn': fpn,
    'lightfpn': lightfpn,
    'yolopafpn': yolopafpn,
    'yolov9fpn': yolov9fpn,
    'rtdetr_hybrid_encoder': rtdetr_hybrid_encoder,
}

MODEL_HEAD_DICT: Dict[str, Callable[..., nn.Module]] = {
    'classification': {
        'fc': fc,
        'fc_conv': fc_conv,
    },
    'segmentation': {
        'all_mlp_decoder': all_mlp_decoder,
    },
    'detection': {
        'anchor_free_decoupled_head': anchor_free_decoupled_head,
        'anchor_decoupled_head': anchor_decoupled_head,
        'yolo_fastest_head_v2': yolo_fastest_head_v2,
        'yolo_detection_head': yolo_detection_head,
        'rtdetr_head': rtdetr_head
    },
    'pose_estimation': {
        'rtmcc': rtmcc,
    }
}

MODEL_FULL_DICT = {
    'pidnet': pidnet
}

SUPPORTING_MODEL_LIST = list(MODEL_BACKBONE_DICT.keys()) + list(MODEL_FULL_DICT.keys())
SUPPORTING_TASK_LIST: List[str] = ['classification', 'segmentation', 'detection', 'pose_estimation']

TASK_MODEL_DICT: Dict[str, Type[TaskModel]] = {
    'classification': ClassificationModel,
    'segmentation': SegmentationModel,
    'detection': DetectionModel,
    'pose_estimation': PoseEstimationModel,
}
