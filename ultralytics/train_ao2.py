"""
使用 AO2-DETR 改进损失训练 RT-DETR OBB

改进:
1. Rotation-aware Hungarian Matcher (旋转感知匹配)
2. Orientation-Guided Loss (方向引导损失)
"""

import sys
from pathlib import Path

# 添加仓库根目录到路径
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import RTDETR

def train_with_ao2():
    """使用 AO2-DETR 损失训练"""
    
    # 使用 AO2 改进的配置
    model = RTDETR("ultralytics/ultralytics/cfg/models/rt-detr/rtdetr-l-obb-ao2.yaml")
    
    # 训练参数
    results = model.train(
        data="ultralytics/ultralytics/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        workers=8,
        device="0",
        optimizer="AdamW",
        lr0=1e-4,
        amp=False,        # 禁用 AMP 避免 NaN
        patience=50,      # 增加 patience
        resume=False,
        verbose=True,
        project="runs/obb",
        name="train_ao2",
    )
    
    print("\n训练完成！")
    print(f"最佳模型: runs/obb/train_ao2/weights/best.pt")
    return results


if __name__ == "__main__":
    train_with_ao2()
