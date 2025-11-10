# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Interface for Baidu's RT-DETR, a Vision Transformer-based real-time object detector.

RT-DETR offers real-time performance and high accuracy, excelling in accelerated backends like CUDA with TensorRT.
It features an efficient hybrid encoder and IoU-aware query selection for enhanced detection accuracy.

References:
    https://arxiv.org/pdf/2304.08069.pdf
"""

from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel,RTDETROBBModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import RTDETRPredictor
from .train import RTDETRTrainer
from .val import RTDETRValidator
from .obb import RTDETROBBPredictor, RTDETROBBTrainer, RTDETROBBValidator

class RTDETR(Model):
    """
    Interface for Baidu's RT-DETR model, a Vision Transformer-based real-time object detector.

    This model provides real-time performance with high accuracy. It supports efficient hybrid encoding, IoU-aware
    query selection, and adaptable inference speed.

    Attributes:
        model (str): Path to the pre-trained model.

    Methods:
        task_map: Return a task map for RT-DETR, associating tasks with corresponding Ultralytics classes.

    Examples:
        Initialize RT-DETR with a pre-trained model
        >>> from ultralytics import RTDETR
        >>> model = RTDETR("rtdetr-l.pt")
        >>> results = model("image.jpg")
    """

    def __init__(self, model: str = "rtdetr-l.pt") -> None:
        """
        Initialize the RT-DETR model with the given pre-trained model file.

        Args:
            model (str): Path to the pre-trained model. Supports .pt, .yaml, and .yml formats.
        """
        assert TORCH_1_11, "RTDETR requires torch>=1.11"
        # Detect task from YAML if provided
        task = "detect"  # default task
        if isinstance(model, str) and (model.endswith(".yaml") or model.endswith(".yml")):
            # Read task from YAML if available, otherwise default to detect
            try:
                from pathlib import Path
                import yaml
                # Try to find the YAML file
                model_path = Path(model)
                if not model_path.exists():
                    # Try relative to ultralytics package
                    from ultralytics import __file__ as ultralytics_init
                    pkg_path = Path(ultralytics_init).parent
                    model_path = pkg_path / model
                    if not model_path.exists():
                        # Try common model paths
                        model_path = pkg_path / "cfg" / "models" / model
                
                if model_path.exists():
                    with open(model_path, 'r') as f:
                        cfg = yaml.safe_load(f)
                        task = cfg.get("task", "detect")
            except Exception:
                # If reading YAML fails, fall back to detect
                pass
        if task == "detect" and isinstance(model, str):
            model_lower = model.lower()
            if "obb" in model_lower:
                task = "obb"
        super().__init__(model=model, task=task)

    @property
    def task_map(self) -> dict:
        """
        Return a task map for RT-DETR, associating tasks with corresponding Ultralytics classes.

        Returns:
            (dict): A dictionary mapping task names to Ultralytics task classes for the RT-DETR model.
        """
        return {
            "detect": {
                "predictor": RTDETRPredictor,
                "validator": RTDETRValidator,
                "trainer": RTDETRTrainer,
                "model": RTDETRDetectionModel,
            },
            "obb": {  # ⭐ 新增 OBB 任务支持
                "predictor": RTDETROBBPredictor,
                "validator": RTDETROBBValidator,
                "trainer": RTDETROBBTrainer,
                "model": RTDETROBBModel,
            },
        }
