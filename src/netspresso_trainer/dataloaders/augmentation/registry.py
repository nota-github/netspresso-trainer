# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from typing import Callable, Dict

from .custom.image_proc import (
    AutoAugment,
    CenterCrop,
    ColorJitter,
    HSVJitter,
    Normalize,
    Pad,
    PoseTopDownAffine,
    RandomCrop,
    RandomErasing,
    RandomHorizontalFlip,
    RandomIoUCrop,
    RandomResize,
    RandomResize2,
    RandomResizedCrop,
    RandomVerticalFlip,
    RandomZoomOut,
    Resize,
    ToTensor,
    TrivialAugmentWide,
)
from .custom.mixing import Mixing
from .custom.mosaic import MosaicDetection

TRANSFORM_DICT: Dict[str, Callable] = {
    'centercrop': CenterCrop,
    'colorjitter': ColorJitter,
    'pad': Pad,
    'randomcrop': RandomCrop,
    'randomresizedcrop': RandomResizedCrop,
    'randomhorizontalflip': RandomHorizontalFlip,
    'randomresize': RandomResize,
    'randomresize2': RandomResize2,
    'randomverticalflip': RandomVerticalFlip,
    'randomerasing': RandomErasing,
    'randomioucrop': RandomIoUCrop,
    'randomzoomout': RandomZoomOut,
    'resize': Resize,
    'mixing': Mixing,
    'mosaicdetection': MosaicDetection,
    'trivialaugmentwide': TrivialAugmentWide,
    'autoaugment': AutoAugment,
    'hsvjitter': HSVJitter,
    'posetopdownaffine': PoseTopDownAffine,
    'totensor': ToTensor,
    'normalize': Normalize,
}
