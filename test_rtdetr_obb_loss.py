#!/usr/bin/env python3
"""测试 RTDETROBBLoss 实现"""

import torch
import sys
sys.path.insert(0, 'ultralytics')

def test_rtdetr_obb_loss():
    """测试 RTDETROBBLoss 能否正常初始化和计算"""
    
    print("=" * 60)
    print("测试 RTDETROBBLoss 实现")
    print("=" * 60)
    
    # 1. 测试导入
    print("\n1. 测试导入...")
    try:
        from ultralytics.models.utils.loss import RTDETROBBLoss
        print("   ✅ RTDETROBBLoss 导入成功")
    except ImportError as e:
        print(f"   ❌ 导入失败: {e}")
        return False
    
    # 2. 测试初始化
    print("\n2. 测试初始化...")
    try:
        loss_fn = RTDETROBBLoss(nc=20, use_vfl=True)
        print("   ✅ RTDETROBBLoss 初始化成功")
        print(f"   类别数: {loss_fn.nc}")
        print(f"   使用 VFL: {loss_fn.use_vfl}")
    except Exception as e:
        print(f"   ❌ 初始化失败: {e}")
        return False
    
    # 3. 测试 RTDETROBBModel
    print("\n3. 测试 RTDETROBBModel...")
    try:
        from ultralytics.nn.tasks import RTDETROBBModel
        print("   ✅ RTDETROBBModel 导入成功")
        
        # 检查 init_criterion 方法
        if hasattr(RTDETROBBModel, 'init_criterion'):
            print("   ✅ init_criterion 方法存在")
        else:
            print("   ❌ init_criterion 方法不存在")
            return False
            
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
        return False
    
    # 4. 测试前向传播（模拟数据）
    print("\n4. 测试前向传播（模拟数据）...")
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        loss_fn = RTDETROBBLoss(nc=20, use_vfl=True)
        loss_fn.to(device)
        
        # 模拟预测数据
        bs = 2  # batch size
        num_queries = 300
        num_layers = 6
        nc = 20
        
        # pred_bboxes: [num_layers, bs, num_queries, 5]
        pred_bboxes = torch.randn(num_layers, bs, num_queries, 5, device=device)
        # pred_scores: [num_layers, bs, num_queries, nc]
        pred_scores = torch.randn(num_layers, bs, num_queries, nc, device=device)
        
        # 模拟 ground truth
        batch = {
            'cls': torch.randint(0, nc, (10,), device=device),  # 10 个目标
            'bboxes': torch.randn(10, 5, device=device),  # [x, y, w, h, angle]
            'batch_idx': torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], device=device),
            'gt_groups': [5, 5],  # 每张图 5 个目标
        }
        
        # 计算损失
        loss = loss_fn((pred_bboxes, pred_scores), batch)
        
        print(f"   ✅ 前向传播成功")
        print(f"   损失项:")
        for k, v in loss.items():
            print(f"      {k}: {v.item():.4f}")
            
    except Exception as e:
        print(f"   ❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. 测试 denoising 损失
    print("\n5. 测试 denoising 损失...")
    try:
        # 模拟 denoising 数据
        dn_bboxes = torch.randn(num_layers, bs, 100, 5, device=device)
        dn_scores = torch.randn(num_layers, bs, 100, nc, device=device)
        dn_meta = {
            'dn_pos_idx': [
                torch.randint(0, 100, (25,), device=device),
                torch.randint(0, 100, (25,), device=device)
            ],
            'dn_num_group': 5,
        }
        
        loss_with_dn = loss_fn(
            (pred_bboxes, pred_scores), 
            batch,
            dn_bboxes=dn_bboxes,
            dn_scores=dn_scores,
            dn_meta=dn_meta
        )
        
        print(f"   ✅ Denoising 损失计算成功")
        print(f"   损失项:")
        for k, v in loss_with_dn.items():
            if '_dn' in k:
                print(f"      {k}: {v.item():.4f}")
                
    except Exception as e:
        print(f"   ❌ Denoising 损失失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过！")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_rtdetr_obb_loss()
    sys.exit(0 if success else 1)
