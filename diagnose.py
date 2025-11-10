#!/usr/bin/env python3
"""
快速诊断脚本：测试模型加载和损失函数
"""

import sys
import os

# 确保使用本地ultralytics
local_ultralytics_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, local_ultralytics_path)

print("[Diagnostics] RT-DETR OBB 系统诊断")
print("="*60)

# 1. 检查版本
print("\n[1/3] 检查 ultralytics 版本")
import ultralytics
print(f"  ✓ 位置: {ultralytics.__file__}")
print(f"  ✓ 版本: {ultralytics.__version__}")

# 2. 测试模型加载
print("\n[2/3] 测试模型加载")
try:
    from ultralytics.models import RTDETR
    model_yaml = os.path.join(local_ultralytics_path, "ultralytics", "cfg", "models", "rt-detr", "rtdetr-l-obb.yaml")
    model = RTDETR(model_yaml)
    print(f"  ✓ 模型加载成功")
    print(f"    - Task: {model.task}")
    print(f"    - Model class: {type(model.model).__name__}")
    
    # 检查是否有 RTDETRDecoderOBB
    found_decoder = False
    for name, mod in model.model.named_modules():
        if 'RTDETRDecoderOBB' in str(type(mod).__name__):
            print(f"    - ✓ RTDETRDecoderOBB found: {name}")
            found_decoder = True
            break
    if not found_decoder:
        print(f"    - ⚠ RTDETRDecoderOBB not found in model!")
        
except Exception as e:
    print(f"  ✗ 失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. 测试损失函数
print("\n[3/3] 测试损失函数")
try:
    criterion = model.model.init_criterion()
    print(f"  ✓ 损失函数初始化成功")
    print(f"    - Loss class: {type(criterion).__name__}")
except Exception as e:
    print(f"  ✗ 失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("✓ 所有诊断检查通过！")
print("\n接下来：准备数据并开始训练")
