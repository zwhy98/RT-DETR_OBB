from copy import copy

from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.utils import DEFAULT_CFG, RANK

class RTDETROBBTrainer(OBBTrainer):
    """RT-DETR OBB Trainer for rotated object detection training."""
    
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize RT-DETR OBB trainer."""
        super().__init__(cfg, overrides, _callbacks)
    
    def get_model(self, cfg=None, weights=None, verbose=True):
        """
        Initialize and return an RT-DETR OBB model.

        Args:
            cfg (str | dict, optional): Model configuration.
            weights (str, optional): Path to pre-trained model weights.
            verbose (bool): Verbose logging if True.

        Returns:
            (RTDETROBBModel): Initialized RT-DETR OBB model with RTDETROBBLoss.
        """
        # Import here to ensure we use the local version, not system-installed
        from ultralytics.nn.tasks import RTDETROBBModel
        
        model = RTDETROBBModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """Return an instance of RTDETROBBValidator for validation of RT-DETR OBB model."""
        # Import here to avoid circular import issues and ensure we use the local version
        from .val import RTDETROBBValidator
        
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return RTDETROBBValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )