"""Trainer registry for CLEAR Stage 1."""

from clear.trainers.stage1 import SlurppTrainerWithR
from clear.trainers.trainer_util import get_predicted_original_sample  # noqa: F401

TRAINER_CLS_NAME_DICT = {
    "SlurppTrainerwithR": SlurppTrainerWithR,
    "ClearTrainerStage1": SlurppTrainerWithR,
}


def get_trainer_cls(trainer_cls_name: str):
    """Return the trainer class registered under ``trainer_cls_name``."""
    return TRAINER_CLS_NAME_DICT[trainer_cls_name]


__all__ = ["get_trainer_cls", "SlurppTrainerWithR", "TRAINER_CLS_NAME_DICT"]
