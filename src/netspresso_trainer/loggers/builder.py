# CONFIDENTIAL AND PROPRIETARY © 2026 Nota Inc.

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

from .base import TrainingLogger


def build_logger(
    conf,
    task: str,
    model_name: str,
    step_per_epoch: int,
    class_map: Dict[int, str],
    result_dir: Union[Path, str],
    dataloader,
    epoch: Optional[int] = None,
):
    training_logger = TrainingLogger(conf,
                                     task=task, model=model_name,
                                     step_per_epoch=step_per_epoch,
                                     class_map=class_map,
                                     result_dir=result_dir,
                                     epoch=epoch,
                                     dataloader=dataloader)

    return training_logger
