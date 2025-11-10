"""
RT-DETR 环境验证脚本
在目标机器上运行此脚本以验证环境配置是否正确
"""

import sys
import os

def print_section(title):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def check_python():
    print_section("1. Python 环境")
    print(f"Python 版本: {sys.version}")
    print(f"Python 路径: {sys.executable}")
    print(f"当前工作目录: {os.getcwd()}")
    return True

def check_pytorch():
    print_section("2. PyTorch 环境")
    try:
        import torch
        print(f"✓ PyTorch 版本: {torch.__version__}")
        print(f"✓ PyTorch 路径: {torch.__file__}")
        
        # CUDA 信息
        print(f"\nCUDA 编译版本: {torch.version.cuda}")
        print(f"cuDNN 版本: {torch.backends.cudnn.version()}")
        print(f"CUDA 可用: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"✓ GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"    显存: {props.total_memory / 1024**3:.2f} GB")
                print(f"    计算能力: {props.major}.{props.minor}")
        else:
            print("✗ 警告: CUDA 不可用！")
            print("  请检查:")
            print("  1. NVIDIA 驱动是否正确安装 (运行 nvidia-smi)")
            print("  2. PyTorch 是否为 GPU 版本")
            return False
        return True
    except ImportError as e:
        print(f"✗ 错误: 无法导入 PyTorch: {e}")
        return False

def check_ultralytics():
    print_section("3. Ultralytics 库")
    try:
        import ultralytics
        print(f"✓ Ultralytics 版本: {ultralytics.__version__}")
        print(f"✓ Ultralytics 路径: {ultralytics.__file__}")
        
        from ultralytics import RTDETR
        print(f"✓ RTDETR 类可导入")
        return True
    except ImportError as e:
        print(f"✗ 错误: 无法导入 Ultralytics: {e}")
        return False

def check_files():
    print_section("4. 必需文件检查")
    required_files = [
        'cfg/models/rt-detr/rtdetr-l-copy.yaml',
        'data.yaml',
        'rtdetr-l.pt'
    ]
    
    all_exist = True
    for file in required_files:
        exists = os.path.exists(file)
        status = "✓" if exists else "✗"
        print(f"{status} {file}: {'存在' if exists else '缺失'}")
        if not exists:
            all_exist = False
    
    return all_exist

def test_gpu_operation():
    print_section("5. GPU 操作测试")
    try:
        import torch
        if not torch.cuda.is_available():
            print("跳过 GPU 测试（CUDA 不可用）")
            return False
        
        # 创建小张量测试
        print("创建测试张量...")
        x = torch.randn(100, 100).cuda()
        y = torch.randn(100, 100).cuda()
        
        print("执行矩阵乘法...")
        z = torch.matmul(x, y)
        
        print("✓ GPU 基本操作正常")
        
        # 显存使用
        allocated = torch.cuda.memory_allocated(0) / 1024**2
        reserved = torch.cuda.memory_reserved(0) / 1024**2
        print(f"当前显存使用: {allocated:.2f} MB (已分配) / {reserved:.2f} MB (已保留)")
        
        # 清理
        del x, y, z
        torch.cuda.empty_cache()
        print("✓ 显存已清理")
        
        return True
    except Exception as e:
        print(f"✗ GPU 操作失败: {e}")
        return False

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║         RT-DETR 环境验证脚本                                ║
║         Environment Verification Script                      ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    results = {
        'Python': check_python(),
        'PyTorch': check_pytorch(),
        'Ultralytics': check_ultralytics(),
        'Files': check_files(),
        'GPU Test': test_gpu_operation()
    }
    
    print_section("验证结果汇总")
    for name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{status:8} - {name}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*60)
    if all_passed:
        print("✓✓✓ 所有检查通过！环境配置正确，可以开始训练。")
        print("\n建议的下一步:")
        print("  1. 检查 data.yaml 中的数据集路径是否正确")
        print("  2. 运行小规模测试训练 (epochs=1, batch=1, imgsz=320)")
        print("  3. 确认无误后开始正式训练")
    else:
        print("✗✗✗ 部分检查未通过，请根据上述提示修复问题。")
        print("\n常见问题:")
        print("  • CUDA 不可用: 检查 NVIDIA 驱动安装和版本")
        print("  • 文件缺失: 确认模型权重和配置文件已复制")
        print("  • 导入错误: 确认使用正确的 Python 环境")
    print("="*60 + "\n")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    exit(main())
