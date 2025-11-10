# RT-DETR OBB 实现流程

## 整体流程

```
┌─────────────────────────────────────────────────────────────────┐
│                    RT-DETR OBB 实现步骤                           │
└─────────────────────────────────────────────────────────────────┘

第1步：数据准备
│
├─ 创建 FGSD2021_OBB.yaml
│  └─ path: /datasets/FGSD2021
│     ├─ images/train (424张)
│     └─ labels/train (OBB格式)
│
└─ 转换标签格式 (XML → YOLO OBB)
   └─ class x y w h angle (每行一个对象)

       ↓

第2步：代码集成
│
├─ 修改 ultralytics/models/rtdetr/model.py
│  └─ 在 task_map 添加 "obb" 条目
│
├─ 在 ultralytics/nn/tasks.py 添加
│  └─ class RTDETROBBModel(OBBModel)
│
├─ 创建 ultralytics/models/rtdetr/obb/
│  ├─ __init__.py
│  ├─ predict.py (RTDETROBBPredictor)
│  ├─ train.py (RTDETROBBTrainer)
│  └─ val.py (RTDETROBBValidator)
│
└─ 利用现有框架
   ├─ 继承 YOLO OBB 类
   ├─ 复用 v8OBBLoss
   └─ 复用 OBB 指标计算

       ↓

第3步：测试验证
│
├─ 训练测试
│  └─ yolo train model=rtdetr-obb.pt data=FGSD2021_OBB.yaml
│
├─ 推理测试
│  └─ yolo predict model=best.pt source=image.jpg
│
└─ 性能评估
   └─ yolo val model=best.pt data=FGSD2021_OBB.yaml
```

## 代码修改位置概览

```
ultralytics/
├── models/
│   ├── rtdetr/
│   │   ├── model.py ⭐ 修改：添加OBB到task_map
│   │   ├── predict.py (不变)
│   │   ├── train.py (不变)
│   │   ├── val.py (不变)
│   │   └── obb/ ⭐ 新建
│   │       ├── __init__.py
│   │       ├── predict.py
│   │       ├── train.py
│   │       └── val.py
│   └── yolo/
│       └── obb/ (参考实现)
│
├── nn/
│   └── tasks.py ⭐ 添加：RTDETROBBModel类
│
└── cfg/
    └── datasets/
        └── FGSD2021_OBB.yaml ⭐ 新建
```

## 关键修改详情

### 1️⃣ model.py 修改

```python
# 文件：ultralytics/models/rtdetr/model.py

# 新增导入
from ultralytics.nn.tasks import RTDETROBBModel  # 第14行左右
from .obb import RTDETROBBPredictor, RTDETROBBTrainer, RTDETROBBValidator  # 第17行左右

# 修改 task_map（第54-63行）
@property
def task_map(self) -> dict:
    return {
        "detect": {  # 保留原有的detect
            "predictor": RTDETRPredictor,
            "validator": RTDETRValidator,
            "trainer": RTDETRTrainer,
            "model": RTDETRDetectionModel,
        },
        "obb": {  # ⭐ 新增此块
            "predictor": RTDETROBBPredictor,
            "validator": RTDETROBBValidator,
            "trainer": RTDETROBBTrainer,
            "model": RTDETROBBModel,
        }
    }
```

### 2️⃣ nn/tasks.py 添加

```python
# 文件：ultralytics/nn/tasks.py
# 在 OBBModel 类后面添加

class RTDETROBBModel(OBBModel):
    """RT-DETR OBB Model for rotated object detection."""
    
    def __init__(self, cfg="rtdetr-obb.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
```

### 3️⃣ obb 模块创建

```
predict.py: 继承OBBPredictor → RTDETROBBPredictor
train.py:   继承OBBTrainer   → RTDETROBBTrainer
val.py:     继承OBBValidator → RTDETROBBValidator
```

## 各类之间的继承关系

```
Python类层级
│
├─ Model (基类)
│  └─ RTDETR
│     ├─ task_map["detect"] → RTDETRDetectionModel + RTDETRPredictor + ...
│     └─ task_map["obb"] ⭐  → RTDETROBBModel + RTDETROBBPredictor + ...
│
└─ 神经网络任务
   ├─ DetectionModel
   │  └─ OBBModel
   │     └─ RTDETROBBModel ⭐
   │
   └─ RTDETRDetectionModel (不变)
```

## 推理/训练流程

```
用户代码
│
└─ model = RTDETR("rtdetr-obb.pt")
   ├─ model.task = "obb"
   ├─ 查询 task_map["obb"]
   └─ 获取对应的类：
      ├─ predictor: RTDETROBBPredictor
      ├─ trainer: RTDETROBBTrainer
      ├─ validator: RTDETROBBValidator
      └─ model: RTDETROBBModel

       ↓

执行推理
│
└─ results = model.predict("image.jpg")
   ├─ RTDETROBBPredictor.predict()
   ├─ 调用 RTDETROBBModel 前向
   ├─ 处理旋转框输出 (xywhr格式)
   └─ 返回 Results 对象
      └─ result.obb (包含旋转角度)
```

## 标签文件示例

### 源数据（XML robndbox）
```xml
<robndbox>
    <cx>100.5</cx>
    <cy>150.3</cy>
    <w>50.0</w>
    <h>30.0</h>
    <angle>0.7854</angle>  <!-- 弧度，约45度 -->
</robndbox>
```

### 目标格式（YOLO OBB .txt）
```
11 0.157 0.234 0.078 0.047 45.0
# 类别11，中心(0.157,0.234)，宽高(0.078,0.047)，45度旋转
```

## 关键文件清单

| 文件 | 操作 | 优先级 |
|------|------|--------|
| ultralytics/cfg/datasets/FGSD2021_OBB.yaml | 创建 | 🔴 必须 |
| ultralytics/models/rtdetr/model.py | 修改 | 🔴 必须 |
| ultralytics/nn/tasks.py | 添加RTDETROBBModel | 🔴 必须 |
| ultralytics/models/rtdetr/obb/__init__.py | 创建 | 🔴 必须 |
| ultralytics/models/rtdetr/obb/predict.py | 创建 | 🔴 必须 |
| ultralytics/models/rtdetr/obb/train.py | 创建 | 🔴 必须 |
| ultralytics/models/rtdetr/obb/val.py | 创建 | 🔴 必须 |
| convert_fgsd_xml_to_yolo.py | 扩展 | 🟡 重要 |

## 验证清单

- [ ] FGSD2021_OBB.yaml 能被框架正确读取
- [ ] model.py task_map 包含"obb"条目
- [ ] RTDETROBBModel 类可正确初始化
- [ ] 三个预测/训练/验证类能正确导入
- [ ] 标签文件格式正确（5个值/行）
- [ ] 可以启动训练：`yolo train model=rtdetr-obb.pt data=FGSD2021_OBB.yaml`
- [ ] 训练不报告标签格式错误
- [ ] 可以进行推理
- [ ] OBB结果包含旋转角度信息

## 调试技巧

### 1. 检查标签格式
```python
# 在数据加载器中调试
import torch
from ultralytics.data import build_dataloader
loader = build_dataloader(cfg, batch_size=1, rank=0)
for batch in loader:
    print(batch['bboxes'].shape)  # 应为 (1, N, 5)
    print(batch['bboxes'][0])     # 应包含 class x y w h angle
    break
```

### 2. 检查task_map
```python
from ultralytics import RTDETR
model = RTDETR("rtdetr-obb.pt")
print(model.task_map)  # 应包含 "obb" 键
```

### 3. 检查模型初始化
```python
from ultralytics.nn.tasks import RTDETROBBModel
model = RTDETROBBModel()
print(model.nc)  # 应为 20
```

## 性能期望

### 硬件
- GPU: NVIDIA RTX 30系列或以上
- 内存: 8GB+ VRAM
- 时间: ~2-4小时 (100 epochs, 424图片)

### 指标
- 预期mAP:50: ~0.60-0.75 (基于数据质量)
- 推理速度: ~15-30 ms/img (CUDA)

## 后续优化方向

1. **数据增强**：添加旋转特定的augmentation
2. **模型量化**：ONNX导出支持旋转框
3. **性能优化**：TensorRT加速
4. **多任务**：联合检测+分割+旋转框
