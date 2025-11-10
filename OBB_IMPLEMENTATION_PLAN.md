# RT-DETR 旋转框检测（OBB）扩展方案

## 📋 总体规划

### 目标
为 RT-DETR 添加旋转框（OBB - Oriented Bounding Box）检测能力，用于检测 FGSD2021 舰船数据集中的旋转目标。

### 核心模块结构

```
ultralytics/
├── models/
│   ├── rtdetr/
│   │   ├── __init__.py
│   │   ├── model.py              ← 修改：添加 OBB task_map
│   │   ├── predict.py
│   │   ├── train.py
│   │   ├── val.py
│   │   └── obb/                  ← 新建：OBB 任务模块
│   │       ├── __init__.py
│   │       ├── predict.py        ← RTDETROBBPredictor
│   │       ├── train.py          ← RTDETROBBTrainer
│   │       └── val.py            ← RTDETROBBValidator
│   └── ...
├── nn/
│   └── tasks.py                  ← 修改：添加 RTDETROBBModel
└── ...

data/
└── datasets/
    └── FGSD2021_OBB/             ← 新建：FGSD2021 OBB 数据集
        ├── images/
        │   ├── train/
        │   └── val/
        └── labels/
            ├── train/
            └── val/

cfg/
└── datasets/
    └── FGSD2021_OBB.yaml         ← 新建：数据集配置
```

---

## 🔄 实现步骤

### 步骤1：准备数据集配置
- 创建 `FGSD2021_OBB.yaml` 配置文件
- 指定训练/验证集路径
- 定义 20 个舰船类别

### 步骤2：转换标签格式
- 从 YOLO HBB 格式（class x y w h）转换为 YOLO OBB 格式（class x y w h angle）
- 利用现有的 XML → YOLO 转换脚本，添加 angle 字段

### 步骤3：修改 RT-DETR 模型
- 添加 OBB 任务支持到 `model.py`
- 参考 YOLO OBB 的实现
- 创建对应的预测、训练、验证器

### 步骤4：创建 OBB 模型文件
- `RTDETROBBModel`：修改输出头支持角度预测
- `RTDETROBBPredictor`：解析旋转框预测结果
- `RTDETROBBTrainer`：支持 OBB 损失函数
- `RTDETROBBValidator`：计算 OBB 指标（OBB IoU）

### 步骤5：测试与验证
- 使用 FGSD2021 数据训练 OBB 模型
- 验证旋转框预测结果
- 可视化检测结果

---

## 📊 数据格式转换

### 当前 YOLO 水平框格式（HBB）
```
<class_id> <x_center> <y_center> <width> <height>
0 0.5 0.5 0.2 0.3
```

### 目标 YOLO 旋转框格式（OBB）
```
<class_id> <x_center> <y_center> <width> <height> <angle>
0 0.5 0.5 0.2 0.3 45.0  # angle 单位：度（0-180）或弧度（-π/2 到 π/2）
```

---

## 🛠️ 关键技术点

### 1. OBB IoU 计算
- 需要实现旋转框之间的 IoU 计算
- 可参考：Shapely 库或 cv2.rotatedRectangleIntersection()

### 2. 旋转框损失函数
- 扩展 CIoU/GIoU 损失以支持角度
- 角度预测的周期性处理（0-180° 的周期性）

### 3. NMS（非极大值抑制）
- 针对旋转框的 NMS 实现
- 考虑旋转的特性

### 4. 数据增强
- 随机旋转可能会改变角度标签
- 需要相应更新增强后的 angle

---

## 📌 参考资源

### YOLO OBB 参考
- 文档：https://docs.ultralytics.com/tasks/obb/
- 源码：https://github.com/ultralytics/ultralytics/tree/main/ultralytics/models/yolo/obb

### RT-DETR 参考
- 论文：https://arxiv.org/pdf/2304.08069.pdf
- 源码：https://github.com/lyh-18/RT-DETR

---

## 🚀 快速开始命令

（实现后）
```python
from ultralytics import RTDETR

# 加载模型
model = RTDETR("rtdetr-l-obb.pt")

# 训练
results = model.train(
    data="path/to/FGSD2021_OBB.yaml",
    epochs=100,
    imgsz=640,
    device=0
)

# 预测
predictions = model.predict("image.jpg", conf=0.5)

# 验证
metrics = model.val()
```

---

## ⚠️ 注意事项

1. **角度单位一致性**：确保整个流程中角度单位统一（度数或弧度）
2. **角度范围**：OBB 角度通常在 [-90°, 90°] 或 [0°, 180°] 范围
3. **与 YOLO OBB 兼容**：如果可能，保持与 YOLO OBB 格式一致
4. **计算成本**：旋转框检测的计算成本比水平框高，训练和推理都会变慢
5. **数据集大小**：确保有足够的数据用于 OBB 模型训练

---

## 📝 下一步

1. ✅ 理解 RT-DETR 和 YOLO OBB 的实现
2. ✅ 创建 FGSD2021_OBB 数据集配置
3. ⏭️ 实现 OBB 模型和相关类
4. ⏭️ 转换标签数据
5. ⏭️ 训练和测试

选择你想首先实现的步骤！
