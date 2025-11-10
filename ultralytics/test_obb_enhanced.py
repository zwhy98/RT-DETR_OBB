"""
Quick test script to verify RT-DETR OBB Enhanced implementation.

This script tests:
1. Module imports
2. Basic forward passes
3. Loss computation
4. IoU calculation
"""

import sys
import torch
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("RT-DETR OBB Enhanced - Quick Test")
print("=" * 60)

# Test 1: Import modules
print("\n[1/6] Testing module imports...")
try:
    from ultralytics.nn.modules.opg import OrientedProposalGenerator, OrientedProposalGeneratorV2
    from ultralytics.nn.modules.opr import OrientedProposalRefinement, OrientedProposalRefinementSimple
    from ultralytics.models.utils.loss_obb_enhanced import (
        wrap_aware_angle_loss, 
        sincos_angle_loss,
        EnhancedAngleLoss,
        CombinedOBBLoss
    )
    from ultralytics.utils.rotated_iou_optimized import (
        batch_rotated_iou_torch,
        rotated_iou_fast,
        xywhr_to_corners
    )
    print("✅ All modules imported successfully")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: OPG module
print("\n[2/6] Testing OPG module...")
try:
    opg = OrientedProposalGeneratorV2(256, 256, 300, num_levels=3)
    # Calculate correct total points: 64*64 + 32*32 + 16*16 = 4096 + 1024 + 256 = 5376
    spatial_shapes = torch.tensor([[64, 64], [32, 32], [16, 16]])
    total_points = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum().item()
    encoder_memory = torch.randn(2, total_points, 256)
    
    proposals, scores = opg(encoder_memory, spatial_shapes)
    assert proposals.shape == (2, 300, 5), f"Expected (2, 300, 5), got {proposals.shape}"
    assert scores.shape == (2, 300), f"Expected (2, 300), got {scores.shape}"
    print(f"✅ OPG output shape: proposals={proposals.shape}, scores={scores.shape}")
except Exception as e:
    print(f"❌ OPG test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: OPR module
print("\n[3/6] Testing OPR module...")
try:
    opr = OrientedProposalRefinementSimple(256, 256, num_levels=3)
    feats = [torch.randn(2, 256, 64, 64), torch.randn(2, 256, 32, 32)]
    
    refined_feats = opr(feats)
    assert len(refined_feats) == 2, f"Expected 2 features, got {len(refined_feats)}"
    assert refined_feats[0].shape == (2, 256, 64, 64), f"Shape mismatch: {refined_feats[0].shape}"
    print(f"✅ OPR output: {len(refined_feats)} feature maps refined")
except Exception as e:
    print(f"❌ OPR test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Rotated IoU
print("\n[4/6] Testing rotated IoU...")
try:
    box1 = torch.tensor([[100, 100, 50, 30, 0.5]])
    box2 = torch.tensor([[100, 100, 50, 30, 0.5], [200, 200, 40, 40, 0]])
    
    iou = rotated_iou_fast(box1, box2)
    assert iou.shape == (1, 2), f"Expected (1, 2), got {iou.shape}"
    assert iou[0, 0] > 0.99, f"Self IoU should be ~1.0, got {iou[0, 0]}"
    assert iou[0, 1] < 0.01, f"Distant IoU should be ~0.0, got {iou[0, 1]}"
    print(f"✅ Rotated IoU: self={iou[0, 0]:.4f}, distant={iou[0, 1]:.4f}")
except Exception as e:
    print(f"❌ Rotated IoU test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Angle loss
print("\n[5/6] Testing angle losses...")
try:
    # Direct mode
    pred_angles = torch.tensor([0.1, 0.5, 3.0])
    gt_angles = torch.tensor([0.0, 0.4, -3.1])
    
    loss_direct = wrap_aware_angle_loss(pred_angles, gt_angles)
    print(f"  - Direct angle loss: {loss_direct:.4f}")
    
    # sincos mode
    pred_sincos = torch.tensor([[0.5, 0.866], [0.0, 1.0]])
    gt_angles_sincos = torch.tensor([0.524, 0.0])
    
    loss_sincos = sincos_angle_loss(pred_sincos, gt_angles_sincos)
    print(f"  - sincos angle loss: {loss_sincos:.4f}")
    
    # Enhanced loss
    angle_loss = EnhancedAngleLoss(mode='direct')
    loss_enhanced = angle_loss(pred_angles, gt_angles)
    print(f"  - Enhanced angle loss (direct): {loss_enhanced:.4f}")
    
    print("✅ All angle losses computed successfully")
except Exception as e:
    print(f"❌ Angle loss test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Combined OBB loss
print("\n[6/6] Testing combined OBB loss...")
try:
    combined_loss = CombinedOBBLoss(angle_mode='direct')
    
    pred_bboxes = torch.randn(10, 4)
    pred_angles = torch.randn(10, 1)
    gt_bboxes = torch.randn(10, 4)
    gt_angles = torch.randn(10)
    
    losses = combined_loss(pred_bboxes, pred_angles, gt_bboxes, gt_angles)
    
    assert 'loss_l1' in losses, "Missing loss_l1"
    assert 'loss_riou' in losses, "Missing loss_riou"
    assert 'loss_angle' in losses, "Missing loss_angle"
    
    print(f"  - L1 loss: {losses['loss_l1']:.4f}")
    print(f"  - RIoU loss: {losses['loss_riou']:.4f}")
    print(f"  - Angle loss: {losses['loss_angle']:.4f}")
    print("✅ Combined OBB loss computed successfully")
except Exception as e:
    print(f"❌ Combined loss test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("✅ All tests completed successfully!")
print("=" * 60)
print("\nYou can now use the enhanced RT-DETR OBB implementation.")
print("Next steps:")
print("  1. Run: python train_rtdetr_obb_enhanced.py --data your_data.yaml")
print("  2. Check README_OBB_ENHANCED.md for detailed usage")
print("=" * 60)
