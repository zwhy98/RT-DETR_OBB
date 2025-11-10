# RT-DETR 旋转框检测 - 完整实现总结

## 📝 方案概述

你要为 RT-DETR 添加旋转框(OBB)检测功能用于 FGSD2021 船舶数据集。这是一个**代码集成工作**，主要涉及：
- 数据集配置
- 模型架构扩展  
- 三个预测/训练/验证类的实现

---

## 🏗️ 核心原理

### 为什么要这样做？

**检测框 vs 旋转框**：

| 特性 | 检测框(HBB) | 旋转框(OBB) |
|------|-----------|----------|
| 格式 | `class x y w h` | `class x y w h angle` |
| 标注方式 | 轴对齐矩形 | 可旋转矩形 |
| 适用场景 | 通用检测 | 航拍/卫星/船舶等 |
| 复杂度 | 低 | 中等 |

你的 FGSD2021 数据集有**旋转标注**(XML robndbox)，所以需要 OBB 支持才能正确利用这些信息。

### 实现策略

```
现状: RT-DETR 只支持 detect 任务
        ↓
目标: 扩展支持 obb 任务
        ↓
方法: 继承 YOLO OBB 的成熟实现
        ↓
复用: v8OBBLoss, OBBValidator, OBBMetrics 等
```

---

## 📂 需要修改/创建的文件

### 1️⃣ 数据集配置 (创建)
```
ultralytics/cfg/datasets/FGSD2021_OBB.yaml
```
- 定义数据路径、类别数、类名
- 参考 `dota8.yaml`

### 2️⃣ 模型接口 (修改)
```
ultralytics/models/rtdetr/model.py
```
- 添加 OBB 到 `task_map`
- 导入 OBB 相关类

### 3️⃣ 任务定义 (修改)
```
ultralytics/nn/tasks.py
```
- 添加 `RTDETROBBModel` 类

### 4️⃣ OBB 模块 (创建)
```
ultralytics/models/rtdetr/obb/
├── __init__.py
├── predict.py        (RTDETROBBPredictor)
├── train.py          (RTDETROBBTrainer)
└── val.py            (RTDETROBBValidator)
```

### 5️⃣ 数据转换 (扩展)
```
convert_fgsd_xml_to_yolo.py
```
- 添加 `--obb` 参数
- 输出 OBB 格式标签

---

## 🎯 实现重点

### ✅ 已有的基础
- ✅ YOLO 已实现完整的 OBB 支持
  - `v8OBBLoss` (旋转损失函数)
  - `OBBValidator` (旋转框验证)
  - `OBBModel` (旋转框模型基类)
  - `OBBPredictor` (旋转框推理)
  
- ✅ RT-DETR 架构支持任意任务
  - 通过 `task_map` 动态选择
  - 已支持 detect 任务

### 🔧 需要做的工作
1. **配置层**：创建 YAML 数据集配置
2. **接口层**：修改 model.py 的 task_map
3. **定义层**：在 tasks.py 添加 RTDETROBBModel
4. **实现层**：创建三个 OBB 专用类
5. **数据层**：转换标签格式为 OBB

### 🎓 关键是什么？

**复用性**！不需要重新实现 OBB 损失/指标计算，直接继承 YOLO OBB 的实现即可。

---

## 💻 代码片段速览

### model.py 修改前后

```python
# 修改前
@property
def task_map(self) -> dict:
    return {
        "detect": { ... }
    }

# 修改后
@property
def task_map(self) -> dict:
    return {
        "detect": { ... },
        "obb": {
            "predictor": RTDETROBBPredictor,
            "validator": RTDETROBBValidator,
            "trainer": RTDETROBBTrainer,
            "model": RTDETROBBModel,
        }
    }
```

### 三个 OBB 类的代码框架

```python
# predict.py
from ultralytics.models.yolo.obb.predict import OBBPredictor

class RTDETROBBPredictor(OBBPredictor):
    """继承即可，无需修改"""
    pass

# train.py
from ultralytics.models.yolo.obb.train import OBBTrainer

class RTDETROBBTrainer(OBBTrainer):
    """继承即可，无需修改"""
    pass

# val.py
from ultralytics.models.yolo.obb.val import OBBValidator

class RTDETROBBValidator(OBBValidator):
    """继承即可，无需修改"""
    pass
```

### RTDETROBBModel 类

```python
# 在 tasks.py 中添加
class RTDETROBBModel(OBBModel):
    def __init__(self, cfg="rtdetr-obb.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
```

---

## 📊 整体流程图

```
用户运行训练
    ↓
model = RTDETR("rtdetr-l.pt")
model.train(data="FGSD2021_OBB.yaml", task="obb")
    ↓
[1] 加载 FGSD2021_OBB.yaml 配置
    ├─ path: /datasets/FGSD2021
    ├─ train/val images 路径
    └─ 20 个船舶类别
    ↓
[2] 查询 task_map["obb"]
    └─ 获取 RTDETROBBTrainer 类
    ↓
[3] 初始化 RTDETROBBModel
    ├─ 继承自 OBBModel
    ├─ 使用 v8OBBLoss
    └─ 支持角度预测
    ↓
[4] 数据加载
    ├─ 读取 YOLO OBB 标签 (class x y w h angle)
    ├─ 转为 xywhr 张量
    └─ batch['bboxes'] shape: (N, 5)
    ↓
[5] 前向传播
    ├─ RT-DETR backbone + encoder
    ├─ OBB head (预测 angle)
    └─ 输出: bbox + angle + conf + cls
    ↓
[6] 损失计算 (v8OBBLoss)
    ├─ bbox loss (旋转GIoU)
    ├─ angle loss (旋转差异)
    └─ cls loss
    ↓
[7] 反向传播 + 优化
    ↓
[8] 验证 (OBBValidator)
    ├─ 计算旋转IoU
    ├─ mAP50, mAP50-95
    └─ 保存最佳权重
    ↓
训练完成，得到 best.pt
```

---

## 🚀 使用示例

### 训练
```bash
yolo train model=rtdetr-l.pt data=FGSD2021_OBB.yaml epochs=100
```

### 推理
```bash
yolo predict model=best.pt source=image.jpg

# Python API
from ultralytics import RTDETR
model = RTDETR("best.pt")
results = model.predict("image.jpg")
for r in results:
    print(r.obb.xywhr)  # [x_center, y_center, w, h, angle]
```

---

## 📋 完整检查清单

### 代码修改
- [ ] 创建 `FGSD2021_OBB.yaml`
- [ ] 修改 `model.py` (task_map + 导入)
- [ ] 在 `tasks.py` 添加 `RTDETROBBModel`
- [ ] 创建 `obb/` 目录和三个文件
- [ ] 创建 `obb/__init__.py`

### 数据准备
- [ ] 转换 XML 标签为 OBB 格式 (class x y w h angle)
- [ ] 验证标签文件格式正确
- [ ] 检查类别数和类名匹配

### 测试
- [ ] 检查模型加载不报错
- [ ] 检查 `model.task_map` 包含 "obb"
- [ ] 运行小规模训练测试 (2-3 epochs)
- [ ] 验证推理结果包含角度信息

---

## 🎓 关键概念

### OBB 格式解析

**标签文件示例** (`000000000009.txt`):
```
11 0.157 0.234 0.078 0.047 45.0
0  0.5   0.5   0.3   0.2   0.0
```

解读：
- `11`: 类别 (11 = 阿利·伯克级)
- `0.157`: 中心 X (归一化)
- `0.234`: 中心 Y (归一化)
- `0.078`: 宽度 (归一化)
- `0.047`: 高度 (归一化)
- `45.0`: 旋转角度 (度数)

### 内部格式 (xywhr)

模型内部使用 xywhr 格式：
- 位置：4个值 (x, y, w, h)
- 旋转：1个值 (r，弧度制)

---

## ⚠️ 常见坑

1. **导入错误**
   - 确保 `obb/__init__.py` 正确导出三个类
   - 确保 `model.py` 导入了 OBB 类

2. **标签格式**
   - 必须是 5 列 (class + 4个坐标 + angle)
   - 坐标必须归一化 [0, 1]
   - 角度范围 [0, 180] 度

3. **数据路径**
   - YAML 中的路径必须指向正确位置
   - 检查 `images/` 和 `labels/` 子目录是否存在

4. **模型权重**
   - RT-DETR 和 YOLO OBB 模型权重不兼容
   - 需要从检测权重重新训练 OBB

---

## 📚 文档参考

已为你创建的文档：
1. `RTDETR_OBB_IMPLEMENTATION_GUIDE.md` - 详细设计文档
2. `RTDETR_OBB_WORKFLOW.md` - 流程图和架构
3. `RTDETR_OBB_QUICKSTART.md` - 快速开始指南

---

## 🎯 建议的实施顺序

```
Day 1: 代码修改
├─ 创建 FGSD2021_OBB.yaml
├─ 修改 model.py
├─ 添加 RTDETROBBModel
└─ 创建 obb/ 模块

Day 2: 数据准备
├─ 扩展转换脚本
├─ 转换所有标签
├─ 验证标签格式
└─ 检查数据完整性

Day 3: 测试训练
├─ 测试小规模训练
├─ 调试任何问题
├─ 尝试完整训练
└─ 保存最佳权重

Day 4: 验证推理
├─ 测试推理结果
├─ 可视化旋转框
├─ 评估检测质量
└─ 文档化结果
```

---

## 💬 常见问题

**Q: RT-DETR 为什么要支持 OBB？**
A: 你的数据集本来就有旋转标注。不使用旋转信息就浪费了。

**Q: 能复用 YOLO OBB 的权重吗？**
A: 不能。RT-DETR 架构不同，需要从头训练。

**Q: 推理速度会变慢吗？**
A: 略微变慢（多一个角度预测分支），但性能更好。

**Q: 可以混合 HBB 和 OBB 训练吗？**
A: 不建议。标签格式必须统一。

**Q: 需要修改模型权重文件吗？**
A: 不需要。从 YAML 自动初始化。

---

## 🏁 下一步行动

1. **立即可做**：阅读详细文档，理解架构
2. **然后做**：按顺序创建/修改文件
3. **测试做**：验证加载、训练、推理流程
4. **优化做**：调参、评估性能

---

该方案的优势：
- ✅ 复用成熟的 YOLO OBB 实现
- ✅ 最小化代码修改
- ✅ 充分利用旋转标注信息
- ✅ 支持完整的训练/验证/推理流程

准备好开始了吗？建议从第一个文件开始：创建 `FGSD2021_OBB.yaml`！

