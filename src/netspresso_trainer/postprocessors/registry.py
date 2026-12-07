# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from typing import Dict, Type

from .classification import ClassificationPostprocessor
from .detection import DetectionPostprocessor
from .pose_estimation import PoseEstimationPostprocessor
from .segmentation import SegmentationPostprocessor

POSTPROCESSOR_DICT = {
    'fc': ClassificationPostprocessor,
    'fc_conv': ClassificationPostprocessor,
    'all_mlp_decoder': SegmentationPostprocessor,
    'anchor_free_decoupled_head': DetectionPostprocessor,
    'pidnet': SegmentationPostprocessor,
    'anchor_decoupled_head': DetectionPostprocessor,
    'yolo_fastest_head_v2': DetectionPostprocessor,
    'yolo_detection_head': DetectionPostprocessor,
    'rtmcc': PoseEstimationPostprocessor,
    'rtdetr_head': DetectionPostprocessor,
}
