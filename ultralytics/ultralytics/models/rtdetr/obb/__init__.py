# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from .predict import RTDETROBBPredictor
from .train import RTDETROBBTrainer
from .val import RTDETROBBValidator

__all__ = ('RTDETROBBPredictor', 'RTDETROBBTrainer', 'RTDETROBBValidator')

# Task map for RT-DETR OBB
task_map = {
    'train': RTDETROBBTrainer,
    'val': RTDETROBBValidator,
    'predict': RTDETROBBPredictor,
}