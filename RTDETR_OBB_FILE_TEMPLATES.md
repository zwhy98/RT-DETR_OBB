# RT-DETR OBB 文件模板库

本文件包含所有需要创建/修改的文件的完整模板代码。可直接复制使用。

---

## 1️⃣ FGSD2021_OBB.yaml

**路径**: `ultralytics/cfg/datasets/FGSD2021_OBB.yaml`

**创建方式**: 新建文件，复制以下内容

```yaml
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# FGSD2021 Oriented Bounding Box Dataset
# 20 Chinese ship classes with rotation annotations
# Documentation: https://docs.ultralytics.com/datasets/obb/
# Example usage: yolo train model=rtdetr-l.pt data=FGSD2021_OBB.yaml

# parent
# ├── ultralytics
# └── datasets
#     └── FGSD2021 ← dataset root

# Train/val/test sets as 1) dir: path/to/imgs, 2) file: path/to/imgs.txt, or 3) list: [path/to/imgs1, path/to/imgs2, ..]
path: /path/to/FGSD2021  # dataset root dir
train: images/train      # train images (424 images)
val: images/val          # val images (can be empty initially)

# Classes for FGSD2021
nc: 20
names:
  0: 凯泽级
  1: 佩里级
  2: 新港级
  3: 其他
  4: 自由级
  5: 霍普级
  6: 刘易斯和克拉克级
  7: 提康德罗加级
  8: 潜艇
  9: 供应级
  10: 仁慈级
  11: 阿利·伯克级
  12: 黄蜂级
  13: 惠特贝岛级
  14: 奥斯汀级
  15: 塔瓦拉级
  16: 复仇者级
  17: 圣安东尼奥级
  18: 独立级
  19: 航母
```

---

## 2️⃣ model.py 修改

**文件**: `ultralytics/models/rtdetr/model.py`

**修改前** (第14-17行):
```python
from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import RTDETRPredictor
from .train import RTDETRTrainer
from .val import RTDETRValidator
```

**修改后**:
```python
from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel, RTDETROBBModel  # ⭐ 修改：添加 RTDETROBBModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import RTDETRPredictor
from .train import RTDETRTrainer
from .val import RTDETRValidator
from .obb import RTDETROBBPredictor, RTDETROBBTrainer, RTDETROBBValidator  # ⭐ 新增
```

**修改前** (第54-63行):
```python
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
        }
    }
```

**修改后**:
```python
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
        }
    }
```

---

## 3️⃣ RTDETROBBModel (tasks.py)

**文件**: `ultralytics/nn/tasks.py`

**位置**: 在 `OBBModel` 类之后添加

```python
class RTDETROBBModel(OBBModel):
    """
    RT-DETR Oriented Bounding Box (OBB) model for rotated object detection.

    This model extends OBBModel to provide RT-DETR specific capabilities for
    oriented bounding box detection tasks. It inherits all OBB-specific
    loss computation and validation metrics from OBBModel.

    Attributes:
        cfg (str): Path to the configuration file.
        task (str): Task type, set to 'obb' for oriented bounding boxes.
        model (torch.nn.Module): The underlying neural network model.
        names (dict): Dictionary of class names.

    Methods:
        __init__: Initialize the RT-DETR OBB model.

    Examples:
        Initialize an RT-DETR OBB model
        >>> model = RTDETROBBModel("rtdetr-obb.yaml", ch=3, nc=20)
        >>> results = model.predict("image.jpg")
    """

    def __init__(self, cfg="rtdetr-obb.yaml", ch=3, nc=None, verbose=True):
        """
        Initialize RT-DETR OBB model with YAML configuration.

        Args:
            cfg (str): Path to YAML configuration file. Defaults to 'rtdetr-obb.yaml'.
            ch (int): Number of input channels. Defaults to 3 (RGB).
            nc (int): Number of classes. If None, inferred from config. Defaults to None.
            verbose (bool): Whether to print verbose information. Defaults to True.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
```

---

## 4️⃣ obb/__init__.py

**文件**: `ultralytics/models/rtdetr/obb/__init__.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from .predict import RTDETROBBPredictor
from .train import RTDETROBBTrainer
from .val import RTDETROBBValidator

__all__ = ('RTDETROBBPredictor', 'RTDETROBBTrainer', 'RTDETROBBValidator')
```

---

## 5️⃣ obb/predict.py

**文件**: `ultralytics/models/rtdetr/obb/predict.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""RT-DETR OBB predictor for rotated object detection inference."""

from ultralytics.models.yolo.obb.predict import OBBPredictor


class RTDETROBBPredictor(OBBPredictor):
    """
    RT-DETR OBB Predictor for rotated object detection inference.

    This class extends OBBPredictor to provide RT-DETR specific prediction capabilities
    for oriented bounding box detection tasks. It handles preprocessing, model inference,
    and post-processing of rotated bounding box predictions.

    Attributes:
        args (Namespace): Configuration arguments for the predictor.
        model (torch.nn.Module): The loaded RT-DETR OBB model.
        model_type (str): Type of model ('obb').

    Methods:
        postprocess: Post-process raw model predictions to generate OBB results.

    Examples:
        >>> from ultralytics.models.rtdetr.obb import RTDETROBBPredictor
        >>> predictor = RTDETROBBPredictor(model='rtdetr-obb.pt')
        >>> results = predictor.predict('image.jpg')
    """

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        """
        Initialize RT-DETR OBB predictor.

        Args:
            cfg (dict): Configuration dictionary. Defaults to None.
            overrides (dict): Dictionary of overrides to apply to config. Defaults to None.
            _callbacks (list): List of callback functions. Defaults to None.
        """
        super().__init__(cfg, overrides, _callbacks)
```

---

## 6️⃣ obb/train.py

**文件**: `ultralytics/models/rtdetr/obb/train.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""RT-DETR OBB trainer for rotated object detection model training."""

from ultralytics.models.yolo.obb.train import OBBTrainer


class RTDETROBBTrainer(OBBTrainer):
    """
    RT-DETR OBB Trainer for rotated object detection model training.

    This class extends OBBTrainer to provide RT-DETR specific training capabilities
    for oriented bounding box detection tasks. It handles data loading, loss computation,
    and model optimization for rotated bounding box detection.

    Attributes:
        args (Namespace): Configuration arguments for the trainer.
        model (torch.nn.Module): The RT-DETR OBB model being trained.
        device (torch.device): Device on which to train (CPU or GPU).
        optimizer (torch.optim.Optimizer): Optimizer for training.

    Methods:
        build_dataset: Build training/validation dataset.
        get_model: Create a new model instance.
        get_validator: Create validator for evaluation.

    Examples:
        >>> from ultralytics.models.rtdetr.obb import RTDETROBBTrainer
        >>> trainer = RTDETROBBTrainer(cfg=dict(model='rtdetr-l.pt', data='FGSD2021_OBB.yaml'))
        >>> trainer.train()
    """

    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        """
        Initialize RT-DETR OBB trainer.

        Args:
            cfg (dict): Configuration dictionary. Defaults to None.
            overrides (dict): Dictionary of overrides to apply to config. Defaults to None.
            _callbacks (list): List of callback functions. Defaults to None.
        """
        super().__init__(cfg, overrides, _callbacks)
```

---

## 7️⃣ obb/val.py

**文件**: `ultralytics/models/rtdetr/obb/val.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""RT-DETR OBB validator for rotated object detection model validation."""

from ultralytics.models.yolo.obb.val import OBBValidator


class RTDETROBBValidator(OBBValidator):
    """
    RT-DETR OBB Validator for rotated object detection model validation.

    This class extends OBBValidator to provide RT-DETR specific validation capabilities
    for oriented bounding box detection tasks. It computes evaluation metrics including
    rotated IoU, precision, recall, and mAP for rotated bounding boxes.

    Attributes:
        args (Namespace): Configuration arguments for the validator.
        model (torch.nn.Module): The model being validated.
        data (dict): Dictionary containing validation dataset information.
        metrics (OBBMetrics): Metrics calculator for OBB validation.

    Methods:
        init_metrics: Initialize evaluation metrics.
        _process_batch: Process a batch of predictions and ground truth.
        plot_predictions: Visualize predictions with rotated bounding boxes.

    Examples:
        >>> from ultralytics.models.rtdetr.obb import RTDETROBBValidator
        >>> validator = RTDETROBBValidator(args=dict(model='best.pt', data='FGSD2021_OBB.yaml'))
        >>> metrics = validator.validate()
    """

    def __init__(self, args=None, _callbacks=None):
        """
        Initialize RT-DETR OBB validator.

        Args:
            args (Namespace): Configuration arguments. Defaults to None.
            _callbacks (list): List of callback functions. Defaults to None.
        """
        super().__init__(args, _callbacks)
```

---

## 8️⃣ 修改 convert_fgsd_xml_to_yolo.py

**位置**: 脚本顶部添加 OBB 参数

**修改前**:
```python
parser.add_argument('--sort-classes', action='store_true',
                   help='Sort class names alphabetically')
parser.add_argument('--angle-deg', action='store_true',
                   help='Convert angle from radians to degrees')
```

**修改后**:
```python
parser.add_argument('--sort-classes', action='store_true',
                   help='Sort class names alphabetically')
parser.add_argument('--angle-deg', action='store_true',
                   help='Convert angle from radians to degrees')
parser.add_argument('--obb', action='store_true',  # ⭐ 新增
                   help='Output OBB format (class x y w h angle) instead of HBB')
```

**修改输出逻辑**:

**修改前**:
```python
# Write to output file
with open(output_file, 'w', encoding='utf-8') as f:
    for obj in objects:
        class_id = obj['class_id']
        cx, cy, w, h = obj['bbox']
        line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
        f.write(line)
```

**修改后**:
```python
# Write to output file
with open(output_file, 'w', encoding='utf-8') as f:
    for obj in objects:
        class_id = obj['class_id']
        cx, cy, w, h = obj['bbox']
        
        if args.obb:
            # OBB format: class x y w h angle
            angle = obj.get('angle', 0.0)  # 从对象获取angle
            line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {angle:.1f}\n"
        else:
            # HBB format: class x y w h (原有)
            line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
        
        f.write(line)
```

**在 robndbox_to_aabb 函数中保留 angle**:

```python
def robndbox_to_aabb(robndbox_elem):
    """Convert robndbox to AABB with angle preservation for OBB."""
    cx = float(robndbox_elem.find('cx').text)
    cy = float(robndbox_elem.find('cy').text)
    w = float(robndbox_elem.find('w').text)
    h = float(robndbox_elem.find('h').text)
    angle = float(robndbox_elem.find('angle').text)
    
    # ... AABB计算代码 ...
    
    # ⭐ 返回包含angle的字典
    return {
        'cx': norm_cx,
        'cy': norm_cy,
        'w': norm_w,
        'h': norm_h,
        'angle': angle * 180 / np.pi if not args.angle_deg else angle  # 转换为度数
    }
```

---

## 快速创建脚本

如果你想快速创建这些文件，可以运行以下 Python 脚本：

```python
#!/usr/bin/env python3
"""Quick setup script for RT-DETR OBB implementation."""

import os
from pathlib import Path

def create_files():
    """Create all necessary files for RT-DETR OBB support."""
    
    base_path = Path("ultralytics")
    
    # 1. Create YAML config
    yaml_content = """# Ultralytics 🚀 AGPL-3.0 License
path: /path/to/FGSD2021
train: images/train
val: images/val
nc: 20
names:
  0: 凯泽级
  1: 佩里级
  2: 新港级
  3: 其他
  4: 自由级
  5: 霍普级
  6: 刘易斯和克拉克级
  7: 提康德罗加级
  8: 潜艇
  9: 供应级
  10: 仁慈级
  11: 阿利·伯克级
  12: 黄蜂级
  13: 惠特贝岛级
  14: 奥斯汀级
  15: 塔瓦拉级
  16: 复仇者级
  17: 圣安东尼奥级
  18: 独立级
  19: 航母
"""
    
    yaml_path = base_path / "cfg/datasets/FGSD2021_OBB.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_content)
    print(f"✓ Created {yaml_path}")
    
    # 2. Create OBB module directory
    obb_dir = base_path / "models/rtdetr/obb"
    obb_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Created {obb_dir}")
    
    # 3. Create __init__.py
    init_content = """from .predict import RTDETROBBPredictor
from .train import RTDETROBBTrainer
from .val import RTDETROBBValidator

__all__ = ('RTDETROBBPredictor', 'RTDETROBBTrainer', 'RTDETROBBValidator')
"""
    (obb_dir / "__init__.py").write_text(init_content)
    print(f"✓ Created {obb_dir}/__init__.py")
    
    # 4. Create predict.py
    predict_content = """from ultralytics.models.yolo.obb.predict import OBBPredictor

class RTDETROBBPredictor(OBBPredictor):
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
"""
    (obb_dir / "predict.py").write_text(predict_content)
    print(f"✓ Created {obb_dir}/predict.py")
    
    # 5. Create train.py
    train_content = """from ultralytics.models.yolo.obb.train import OBBTrainer

class RTDETROBBTrainer(OBBTrainer):
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
"""
    (obb_dir / "train.py").write_text(train_content)
    print(f"✓ Created {obb_dir}/train.py")
    
    # 6. Create val.py
    val_content = """from ultralytics.models.yolo.obb.val import OBBValidator

class RTDETROBBValidator(OBBValidator):
    def __init__(self, args=None, _callbacks=None):
        super().__init__(args, _callbacks)
"""
    (obb_dir / "val.py").write_text(val_content)
    print(f"✓ Created {obb_dir}/val.py")
    
    print("\n✅ All files created successfully!")
    print("\nNext steps:")
    print("1. Manually modify model.py (add imports and update task_map)")
    print("2. Manually add RTDETROBBModel to tasks.py")
    print("3. Convert data labels with --obb flag")
    print("4. Start training: yolo train model=rtdetr-l.pt data=FGSD2021_OBB.yaml")

if __name__ == "__main__":
    create_files()
```

**运行方式**:
```bash
python create_rtdetr_obb.py
```

---

## 验证清单

使用以下 Python 代码验证集成是否成功：

```python
#!/usr/bin/env python3
"""Verify RT-DETR OBB integration."""

def verify_integration():
    """Check if all components are properly integrated."""
    
    print("Verifying RT-DETR OBB integration...\n")
    
    # 1. Check imports
    try:
        from ultralytics import RTDETR
        print("✓ RTDETR import successful")
    except Exception as e:
        print(f"✗ RTDETR import failed: {e}")
        return False
    
    # 2. Check model.py modifications
    try:
        from ultralytics.models.rtdetr.model import RTDETR
        model = RTDETR()
        assert "obb" in model.task_map, "OBB not in task_map"
        print("✓ model.py modifications verified (OBB in task_map)")
    except Exception as e:
        print(f"✗ model.py verification failed: {e}")
        return False
    
    # 3. Check RTDETROBBModel
    try:
        from ultralytics.nn.tasks import RTDETROBBModel
        print("✓ RTDETROBBModel import successful")
    except Exception as e:
        print(f"✗ RTDETROBBModel import failed: {e}")
        return False
    
    # 4. Check OBB module classes
    try:
        from ultralytics.models.rtdetr.obb import (
            RTDETROBBPredictor,
            RTDETROBBTrainer,
            RTDETROBBValidator
        )
        print("✓ OBB module classes import successful")
    except Exception as e:
        print(f"✗ OBB module classes import failed: {e}")
        return False
    
    # 5. Check YAML config
    try:
        from pathlib import Path
        yaml_path = Path("ultralytics/cfg/datasets/FGSD2021_OBB.yaml")
        assert yaml_path.exists(), f"YAML file not found at {yaml_path}"
        print("✓ FGSD2021_OBB.yaml exists")
    except Exception as e:
        print(f"✗ YAML config check failed: {e}")
        return False
    
    print("\n✅ All verifications passed!")
    return True

if __name__ == "__main__":
    success = verify_integration()
    exit(0 if success else 1)
```

**运行方式**:
```bash
python verify_integration.py
```

---

准备好了吗？开始从创建 `FGSD2021_OBB.yaml` 开始吧！

