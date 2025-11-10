# RT-DETR OBB (旋转框检测) 实现指南

## 概述
本指南详细说明如何为 RT-DETR 添加 OBB (Oriented Bounding Box) 旋转框检测功能。

## 架构理解

### 当前结构
```
RT-DETR (检测任务)
├── model.py          # 模型接口，定义task_map
├── predict.py        # 预测器类
├── train.py          # 训练器类
├── val.py            # 验证器类

参考实现：YOLO OBB
├── ultralytics/models/yolo/obb/
│   ├── predict.py    # OBBPredictor(DetectionPredictor)
│   ├── train.py      # OBBTrainer(DetectionTrainer)
│   ├── val.py        # OBBValidator(DetectionValidator)
```

### 关键差异：检测 vs OBB

| 方面 | 检测 (Detection) | OBB (旋转框) |
|------|---|---|
| **标签格式** | `class x y w h` (4个值) | `class x y w h angle` (5个值) |
| **模型输出** | bbox + confidence + cls | bbox + angle + confidence + cls |
| **损失函数** | v8DetectionLoss | v8OBBLoss (带旋转损失) |
| **验证指标** | 标准IoU | 旋转IoU (GaussianBboxDist) |
| **结果格式** | Boxes | OBB (含xywhr) |

## 实现步骤

### 第一步：创建数据集配置 (FGSD2021_OBB.yaml)

**位置**: `ultralytics/cfg/datasets/FGSD2021_OBB.yaml`

```yaml
# Ultralytics 🚀 AGPL-3.0 License
# FGSD2021 Oriented Bounding Box Dataset
# 20 ship classes with rotation annotations

path: /path/to/FGSD2021  # dataset root
train: images/train      # train images (424)
val: images/val          # val images

nc: 20  # number of classes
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

### 第二步：修改 RT-DETR model.py

**文件**: `ultralytics/models/rtdetr/model.py`

需要修改的部分：

```python
# 1. 添加导入
from ultralytics.nn.tasks import RTDETROBBModel  # 新增
from .obb import RTDETROBBPredictor, RTDETROBBTrainer, RTDETROBBValidator  # 新增

# 2. 修改 task_map 属性
@property
def task_map(self) -> dict:
    """Return a task map for RT-DETR, associating tasks with corresponding Ultralytics classes."""
    return {
        "detect": {
            "predictor": RTDETRPredictor,
            "validator": RTDETRValidator,
            "trainer": RTDETRTrainer,
            "model": RTDETRDetectionModel,
        },
        "obb": {  # 新增OBB任务
            "predictor": RTDETROBBPredictor,
            "validator": RTDETROBBValidator,
            "trainer": RTDETROBBTrainer,
            "model": RTDETROBBModel,
        }
    }
```

### 第三步：在 nn/tasks.py 中创建 RTDETROBBModel

**文件**: `ultralytics/nn/tasks.py` (在OBBModel类前后)

需要添加的类 (参考OBBModel模式)：

```python
class RTDETROBBModel(OBBModel):
    """RT-DETR Oriented Bounding Box (OBB) model for rotated object detection.
    
    This model extends OBBModel to provide RT-DETR specific OBB detection capabilities,
    inheriting the rotation prediction and loss computation from OBBModel.
    """
    
    def __init__(self, cfg="rtdetr-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize RT-DETR OBB model with YAML config."""
        # OBBModel initialization handles the core setup
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
```

### 第四步：创建 OBB 模块文件夹结构

创建目录: `ultralytics/models/rtdetr/obb/`

```
obb/
├── __init__.py
├── predict.py      # RTDETROBBPredictor
├── train.py        # RTDETROBBTrainer
└── val.py          # RTDETROBBValidator
```

### 第五步：实现 predict.py

**文件**: `ultralytics/models/rtdetr/obb/predict.py`

```python
# 基于YOLO OBB predict.py的参考实现
# 主要区别：使用RT-DETR的预处理和后处理

from ultralytics.models.yolo.obb.predict import OBBPredictor
from ultralytics.engine.results import Results
from ultralytics import ops

class RTDETROBBPredictor(OBBPredictor):
    """RT-DETR OBB Predictor for rotated object detection inference."""
    
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize RT-DETR OBB predictor."""
        super().__init__(cfg, overrides, _callbacks)
    
    def postprocess(self, preds, img, orig_imgs):
        """Post-process predictions to generate OBB results."""
        # 继承OBBPredictor的后处理，确保正确处理旋转框
        return super().postprocess(preds, img, orig_imgs)
```

### 第六步：实现 train.py

**文件**: `ultralytics/models/rtdetr/obb/train.py`

```python
from ultralytics.models.yolo.obb.train import OBBTrainer

class RTDETROBBTrainer(OBBTrainer):
    """RT-DETR OBB Trainer for rotated object detection training."""
    
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize RT-DETR OBB trainer."""
        super().__init__(cfg, overrides, _callbacks)
```

### 第七步：实现 val.py

**文件**: `ultralytics/models/rtdetr/obb/val.py`

```python
from ultralytics.models.yolo.obb.val import OBBValidator

class RTDETROBBValidator(OBBValidator):
    """RT-DETR OBB Validator for rotated object detection validation."""
    
    def __init__(self, args=None, _callbacks=None):
        """Initialize RT-DETR OBB validator."""
        super().__init__(args, _callbacks)
```

### 第八步：创建 __init__.py

**文件**: `ultralytics/models/rtdetr/obb/__init__.py`

```python
from .predict import RTDETROBBPredictor
from .train import RTDETROBBTrainer
from .val import RTDETROBBValidator

__all__ = ('RTDETROBBPredictor', 'RTDETROBBTrainer', 'RTDETROBBValidator')
```

### 第九步：转换数据标签格式

需要修改 `convert_fgsd_xml_to_yolo.py`：

**关键变化**：

```python
# 当前输出格式 (HBB - 水平框):
# class x_center y_center width height (normalized)

# 需要改为 OBB 格式:
# class x_center y_center width height angle (normalized)

# 其中 angle 是旋转角度
# - 单位：度数 (degrees) 或弧度 (radians)
# - 范围：[0, 180) 度 或 [0, π) 弧度
# - 取自XML的robndbox angle字段或从AABB计算
```

**修改步骤**：

1. 提取XML robndbox的原始angle值
2. 转换为标准范围 (0-180°)
3. 输出格式：`class x y w h angle`

### 第十步：创建/修改模型配置 (可选)

可以创建 `ultralytics/models/rtdetr/obb_model.yaml` (如果需要自定义架构)

## 数据格式说明

### YOLO OBB 标签格式

**文件**: `images/train/xxxx.txt`

```
class x_center y_center width height angle
```

**参数说明**：
- `class`: 类别索引 (0-19, 对应20个船舶类别)
- `x_center, y_center`: 框中心坐标 (归一化到 0-1)
- `width, height`: 框宽高 (归一化到 0-1)
- `angle`: 旋转角度
  - 单位：度数 (0-180) 或弧度 (0-π)
  - 表示相对于水平轴的旋转角度

**示例**：
```
0 0.5 0.5 0.3 0.2 45
11 0.3 0.7 0.25 0.15 30
```

## 集成检查清单

- [ ] FGSD2021_OBB.yaml 创建并配置正确路径
- [ ] model.py task_map 添加OBB条目
- [ ] RTDETROBBModel 在nn/tasks.py中创建
- [ ] ultralytics/models/rtdetr/obb/ 目录创建
- [ ] predict.py 实现RTDETROBBPredictor
- [ ] train.py 实现RTDETROBBTrainer
- [ ] val.py 实现RTDETROBBValidator
- [ ] __init__.py 导出三个类
- [ ] convert_fgsd_xml_to_yolo.py 扩展支持OBB输出
- [ ] FGSD标签转换为OBB格式
- [ ] 测试训练：`yolo train model=rtdetr-obb.pt data=FGSD2021_OBB.yaml`
- [ ] 测试推理：`yolo predict model=runs/detect/train/weights/best.pt source=image.jpg`

## 参考实现位置

| 类 | 当前位置 | 参考位置 |
|---|---|---|
| OBBModel | `ultralytics/nn/tasks.py` | 了解OBBModel结构 |
| OBBPredictor | - | `ultralytics/models/yolo/obb/predict.py` |
| OBBTrainer | - | `ultralytics/models/yolo/obb/train.py` |
| OBBValidator | - | `ultralytics/models/yolo/obb/val.py` |
| v8OBBLoss | `ultralytics/utils/loss.py` | 损失计算参考 |

## 关键API

### 旋转框转换函数 (ultralytics/utils/ops.py)

```python
# 将8个角点转换为xywhr格式
xyxyxyxy2xywhr(x)  # (N,8) -> (N,5)

# 将xywhr格式转换为8个角点
xywhr2xyxyxyxy(x)  # (N,5) -> (N,4,2)
```

### 训练命令

```bash
# 训练RT-DETR OBB模型
yolo train model=rtdetr-obb.pt data=FGSD2021_OBB.yaml epochs=100 imgsz=640

# 推理
yolo predict model=runs/detect/train/weights/best.pt source=test_image.jpg

# 验证
yolo val model=runs/detect/train/weights/best.pt data=FGSD2021_OBB.yaml
```

## 常见问题排查

### Q: 如何确保标签格式正确？
A: 检查txt文件，每行应为 `class x y w h angle`，值为浮点数，范围0-1或0-180

### Q: 旋转角度的单位？
A: YOLO使用弧度 [0, π]，需要转换时除以π*180

### Q: 如何处理axis-aligned box转旋转框？
A: 从XML的robndbox角度直接提取，或使用cv2.minAreaRect计算

### Q: 损失函数为什么报错？
A: 确保使用v8OBBLoss而不是v8DetectionLoss，在model初始化时自动选择

## 接下来的步骤

1. 【优先】创建FGSD2021_OBB.yaml
2. 修改model.py添加OBB支持
3. 创建OBB模块文件
4. 扩展数据转换脚本
5. 测试训练和推理流程
