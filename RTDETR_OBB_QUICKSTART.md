# RT-DETR OBB 快速实现指南

> 本指南提供了逐步实现 RT-DETR 旋转框检测功能的具体代码和命令。

## 🎯 目标
为 RT-DETR 添加 OBB (Oriented Bounding Box) 旋转框检测支持，用于 FGSD2021 船舶数据集。

---

## 📋 前置条件

```bash
# 确认环境
python -c "import torch; print(torch.__version__)"
python -c "import ultralytics; print(ultralytics.__version__)"

# 确认数据
# - /datasets/FGSD2021/images/train/  (424张训练图片)
# - /datasets/FGSD2021/labels/train/  (需要转换为OBB格式)
```

---

## 🚀 快速实现步骤

### Step 1: 创建数据集配置文件

**路径**: `e:\yolo\transformer\RT-DETR\ultralytics\ultralytics\cfg\datasets\FGSD2021_OBB.yaml`

```yaml
# Ultralytics 🚀 AGPL-3.0 License
# FGSD2021 Oriented Bounding Box Dataset
# 20 ship classes with rotation annotations

path: /path/to/FGSD2021  # dataset root
train: images/train      # train images (424)
val: images/val          # val images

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

**验证**:
```bash
# 检查yaml能否被读取
python -c "from ultralytics.cfg import get_cfg; cfg = get_cfg('FGSD2021_OBB.yaml'); print(cfg)"
```

---

### Step 2: 修改 RT-DETR model.py

**文件**: `ultralytics/models/rtdetr/model.py`

**修改内容**：

```python
# 第一段：添加导入（第14行左右）
from ultralytics.engine.model import Model
from ultralytics.nn.tasks import RTDETRDetectionModel, RTDETROBBModel  # ⭐ 添加 RTDETROBBModel
from ultralytics.utils.torch_utils import TORCH_1_11

from .predict import RTDETRPredictor
from .train import RTDETRTrainer
from .val import RTDETRValidator
from .obb import RTDETROBBPredictor, RTDETROBBTrainer, RTDETROBBValidator  # ⭐ 新增此行


# 第二段：修改 task_map 属性（第50-65行）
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

### Step 3: 在 tasks.py 中添加 RTDETROBBModel

**文件**: `ultralytics/nn/tasks.py`

**位置**: 在 OBBModel 类之后添加（约第504行后）

```python
class RTDETROBBModel(OBBModel):
    """
    RT-DETR Oriented Bounding Box (OBB) model for rotated object detection.
    
    This model extends OBBModel to provide RT-DETR specific capabilities for 
    oriented bounding box detection tasks.
    
    Examples:
        Initialize an RT-DETR OBB model
        >>> model = RTDETROBBModel("rtdetr-obb.yaml", ch=3, nc=20)
    """
    
    def __init__(self, cfg="rtdetr-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize RT-DETR OBB model."""
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
```

**如何添加**:
1. 打开 `ultralytics/nn/tasks.py`
2. 搜索 `class OBBModel`
3. 在其下方添加上述代码
4. 保存文件

---

### Step 4: 创建 OBB 模块文件夹

```bash
# 创建目录
mkdir ultralytics/models/rtdetr/obb

# 创建 __init__.py
echo "from .predict import RTDETROBBPredictor" > ultralytics/models/rtdetr/obb/__init__.py
echo "from .train import RTDETROBBTrainer" >> ultralytics/models/rtdetr/obb/__init__.py
echo "from .val import RTDETROBBValidator" >> ultralytics/models/rtdetr/obb/__init__.py
echo "" >> ultralytics/models/rtdetr/obb/__init__.py
echo "__all__ = ('RTDETROBBPredictor', 'RTDETROBBTrainer', 'RTDETROBBValidator')" >> ultralytics/models/rtdetr/obb/__init__.py
```

---

### Step 5: 创建预测器 (predict.py)

**文件**: `ultralytics/models/rtdetr/obb/predict.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.yolo.obb.predict import OBBPredictor


class RTDETROBBPredictor(OBBPredictor):
    """
    RT-DETR OBB Predictor for rotated object detection inference.
    
    This class extends OBBPredictor to provide RT-DETR specific predictions
    for oriented bounding box detection tasks.
    """
    
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        """Initialize RT-DETR OBB predictor."""
        super().__init__(cfg, overrides, _callbacks)
```

---

### Step 6: 创建训练器 (train.py)

**文件**: `ultralytics/models/rtdetr/obb/train.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.yolo.obb.train import OBBTrainer


class RTDETROBBTrainer(OBBTrainer):
    """
    RT-DETR OBB Trainer for rotated object detection model training.
    
    This class extends OBBTrainer to provide RT-DETR specific training
    for oriented bounding box detection tasks.
    """
    
    def __init__(self, cfg=None, overrides=None, _callbacks=None):
        """Initialize RT-DETR OBB trainer."""
        super().__init__(cfg, overrides, _callbacks)
```

---

### Step 7: 创建验证器 (val.py)

**文件**: `ultralytics/models/rtdetr/obb/val.py`

```python
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from ultralytics.models.yolo.obb.val import OBBValidator


class RTDETROBBValidator(OBBValidator):
    """
    RT-DETR OBB Validator for rotated object detection model validation.
    
    This class extends OBBValidator to provide RT-DETR specific validation
    for oriented bounding box detection tasks.
    """
    
    def __init__(self, args=None, _callbacks=None):
        """Initialize RT-DETR OBB validator."""
        super().__init__(args, _callbacks)
```

---

### Step 8: 准备数据 (扩展转换脚本)

**修改**: `convert_fgsd_xml_to_yolo.py`

关键修改：添加 `--obb` 参数来输出旋转框格式

```python
# 在脚本顶部添加参数
import argparse

parser.add_argument('--obb', action='store_true', 
                   help='Output OBB format (class x y w h angle) instead of HBB')

# 在输出逻辑中添加
if args.obb:
    # 输出OBB格式：class x y w h angle
    line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {angle:.1f}\n"
else:
    # 输出HBB格式：class x y w h (原有逻辑)
    line = f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
```

**运行转换**:
```bash
# 转换为OBB格式
python convert_fgsd_xml_to_yolo.py --input_dir /datasets/FGSD2021/images/train \
                                   --output_dir /datasets/FGSD2021/labels/train \
                                   --obb
```

---

## ✅ 验证安装

### 1. 检查模型加载
```python
from ultralytics import RTDETR

# 查看任务映射
model = RTDETR()
print(model.task_map)

# 应该输出包含 "obb" 键的字典
```

### 2. 检查数据配置
```python
from pathlib import Path
yaml_path = Path("ultralytics/cfg/datasets/FGSD2021_OBB.yaml")
print(f"YAML file exists: {yaml_path.exists()}")

# 验证YAML内容
import yaml
with open(yaml_path) as f:
    data = yaml.safe_load(f)
    print(f"Classes: {data['nc']}")
    print(f"Names: {list(data['names'].values())[:3]}...")  # 前3个类名
```

### 3. 检查标签格式
```python
# 打开一个标签文件查看格式
with open("/datasets/FGSD2021/labels/train/000000000009.txt") as f:
    for line in f:
        parts = line.strip().split()
        print(f"Class: {parts[0]}, Values: {len(parts)-1}")  # 应为 5 (x,y,w,h,angle)
        break
```

---

## 🎓 训练模型

### 命令行方式
```bash
# 基本训练
yolo train model=rtdetr-l.pt data=FGSD2021_OBB.yaml epochs=100 imgsz=640

# 自定义参数
yolo train model=rtdetr-l.pt \
           data=FGSD2021_OBB.yaml \
           epochs=100 \
           imgsz=640 \
           batch=16 \
           device=0 \
           lr0=0.001 \
           patience=20
```

### Python API方式
```python
from ultralytics import RTDETR

# 训练
model = RTDETR("rtdetr-l.pt")
results = model.train(
    data="FGSD2021_OBB.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=20,
    save=True,
    verbose=True
)

# 推理
results = model.predict("image.jpg", conf=0.5)

# 验证
metrics = model.val()
```

---

## 🔍 推理/预测

### 命令行
```bash
# 单张图片
yolo predict model=runs/detect/train/weights/best.pt source=test_image.jpg

# 文件夹
yolo predict model=runs/detect/train/weights/best.pt source=/path/to/images/

# 摄像头
yolo predict model=runs/detect/train/weights/best.pt source=0
```

### Python API
```python
from ultralytics import RTDETR

model = RTDETR("runs/detect/train/weights/best.pt")

# 推理
results = model.predict("image.jpg", conf=0.5)

# 访问旋转框结果
for result in results:
    print(result.obb)  # OBB 对象
    print(result.obb.xywhr)  # [x_center, y_center, w, h, angle] 格式
    print(result.obb.xyxyxyxy)  # 8个角点格式
```

---

## 📊 验证模型

```bash
yolo val model=runs/detect/train/weights/best.pt data=FGSD2021_OBB.yaml
```

---

## 🐛 故障排查

### 问题1: 模块导入错误
```
ModuleNotFoundError: No module named 'ultralytics.models.rtdetr.obb'
```

**解决**:
- 确认 `ultralytics/models/rtdetr/obb/` 目录存在
- 检查 `__init__.py` 文件内容
- 确认三个 `.py` 文件都在该目录下

### 问题2: 标签格式错误
```
ERROR ❌ OBB dataset incorrectly formatted
```

**解决**:
- 检查标签文件每行有 5 个值（class x y w h angle）
- 确保值为浮点数或整数
- 坐标应归一化到 [0, 1] 范围
- 角度应在 [0, 180] 度或 [0, π] 弧度

### 问题3: 模型初始化失败
```
AttributeError: RTDETROBBModel not found
```

**解决**:
- 检查 `ultralytics/nn/tasks.py` 中是否有 `RTDETROBBModel` 类
- 检查 `model.py` 导入语句
- 重启Python环境

---

## 📈 预期结果

训练完成后应该得到：

```
runs/detect/train/
├── weights/
│   ├── best.pt        # 最佳模型
│   └── last.pt        # 最后一个模型
├── results.csv        # 训练曲线数据
└── plots/
    ├── results.png    # 指标图表
    └── confusion_matrix.png
```

---

## 📚 进阶配置

### 自定义模型配置
创建 `rtdetr-obb-custom.yaml`:
```yaml
# RT-DETR OBB 自定义配置
path: FGSD2021
train: images/train
val: images/val
nc: 20
names: [...]  # 20个类名
```

### 使用预训练权重
```python
# 使用YOLO OBB预训练权重初始化
model = RTDETR("yolo11n-obb.pt")  # 如果支持
```

---

## 🎯 下一步

1. ✅ 创建数据集配置
2. ✅ 修改model.py
3. ✅ 创建OBB模块
4. ⏳ 转换数据标签
5. ⏳ 训练模型
6. ⏳ 测试推理
7. ⏳ 优化性能

---

## 💡 提示

- 首先在小数据子集上测试（如10张图片）
- 监控 GPU 内存使用，如OOM则减小 batch size
- 使用 TensorBoard 监控训练过程：`tensorboard --logdir runs/`
- 定期保存检查点，以防训练中断

