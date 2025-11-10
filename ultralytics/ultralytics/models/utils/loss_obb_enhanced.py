"""
Enhanced loss functions for RT-DETR OBB with sincos angle mode support.

This module provides improved loss computation for oriented bounding box detection,
including wrap-aware angle loss and sincos representation support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def wrap_aware_angle_loss(
    pred_angles: torch.Tensor,
    gt_angles: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Compute wrap-aware angle loss that handles periodicity.
    
    Angles are assumed to be in radians. The loss uses the minimum
    angular difference considering wrap-around at π.
    
    Args:
        pred_angles: Predicted angles (N,) in radians
        gt_angles: Ground truth angles (N,) in radians
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        loss: Scalar loss or per-sample loss
    
    Examples:
        >>> pred = torch.tensor([0.1, 3.0])
        >>> gt = torch.tensor([0.0, -3.1])
        >>> loss = wrap_aware_angle_loss(pred, gt)
    """
    # Compute angular difference
    diff = pred_angles - gt_angles
    
    # Wrap to [-π, π]
    diff = torch.atan2(torch.sin(diff), torch.cos(diff))
    
    # L1 loss on wrapped difference
    loss = torch.abs(diff)
    
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def sincos_angle_loss(
    pred_sincos: torch.Tensor,
    gt_angles: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Compute angle loss for sincos representation.
    
    Args:
        pred_sincos: Predicted (sin, cos) pairs (N, 2)
        gt_angles: Ground truth angles (N,) in radians
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        loss: Scalar loss or per-sample loss
    
    Examples:
        >>> pred = torch.tensor([[0.5, 0.866], [0.0, 1.0]])  # ~30°, 0°
        >>> gt = torch.tensor([0.524, 0.0])  # 30°, 0° in radians
        >>> loss = sincos_angle_loss(pred, gt)
    """
    # Compute target sin and cos
    gt_sin = torch.sin(gt_angles)
    gt_cos = torch.cos(gt_angles)
    gt_sincos = torch.stack([gt_sin, gt_cos], dim=-1)  # (N, 2)
    
    # Smooth L1 loss
    loss = F.smooth_l1_loss(pred_sincos, gt_sincos, reduction=reduction, beta=0.1)
    
    return loss


def angle_consistency_loss(
    pred_sincos: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Enforce unit circle constraint: sin²(θ) + cos²(θ) = 1.
    
    Args:
        pred_sincos: Predicted (sin, cos) pairs (N, 2)
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        loss: Scalar loss or per-sample loss
    """
    sin_val = pred_sincos[:, 0]
    cos_val = pred_sincos[:, 1]
    
    norm_squared = sin_val ** 2 + cos_val ** 2
    target = torch.ones_like(norm_squared)
    
    loss = F.mse_loss(norm_squared, target, reduction=reduction)
    
    return loss


class EnhancedAngleLoss(nn.Module):
    """
    Enhanced angle loss with sincos mode support.
    
    Supports two modes:
    - 'direct': Direct angle prediction with wrap-aware loss
    - 'sincos': sin/cos representation with L1 loss + consistency
    
    Args:
        mode (str): 'direct' or 'sincos'
        consistency_weight (float): Weight for sincos consistency loss
    """
    
    def __init__(self, mode: str = 'direct', consistency_weight: float = 0.1):
        super().__init__()
        self.mode = mode
        self.consistency_weight = consistency_weight
    
    def forward(
        self,
        pred_angles: torch.Tensor,
        gt_angles: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute angle loss.
        
        Args:
            pred_angles: Predicted angles
                - If mode='direct': (N,) or (N, 1) in radians
                - If mode='sincos': (N, 2) as (sin, cos)
            gt_angles: Ground truth angles (N,) in radians
        
        Returns:
            loss: Scalar loss
        """
        if self.mode == 'sincos':
            # pred_angles: (N, 2)
            if pred_angles.dim() == 3:
                # Handle (B, N, 2) -> flatten to (B*N, 2)
                pred_angles = pred_angles.reshape(-1, 2)
            if gt_angles.dim() == 2:
                gt_angles = gt_angles.flatten()
            
            # Main loss
            loss = sincos_angle_loss(pred_angles, gt_angles, reduction='mean')
            
            # Consistency regularization
            if self.consistency_weight > 0:
                consistency = angle_consistency_loss(pred_angles, reduction='mean')
                loss = loss + self.consistency_weight * consistency
        else:
            # Direct mode
            if pred_angles.dim() > 1:
                pred_angles = pred_angles.flatten()
            if gt_angles.dim() > 1:
                gt_angles = gt_angles.flatten()
            
            loss = wrap_aware_angle_loss(pred_angles, gt_angles, reduction='mean')
        
        return loss


def oriented_iou_loss(
    pred_bboxes_5d: torch.Tensor,
    gt_bboxes_5d: torch.Tensor,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Compute Rotated IoU loss for oriented bounding boxes.
    
    Args:
        pred_bboxes_5d: Predicted OBBs (N, 5) - (cx, cy, w, h, θ)
        gt_bboxes_5d: Ground truth OBBs (N, 5) - (cx, cy, w, h, θ)
        eps: Small epsilon value
    
    Returns:
        loss: Scalar IoU loss (1 - IoU)
    """
    from ultralytics.utils.obb_utils import rotated_iou
    
    # Compute rotated IoU
    # rotated_iou expects (N, 5) and (M, 5), returns (N, M)
    # For matched pairs, we compute diagonal elements
    N = pred_bboxes_5d.shape[0]
    
    if N == 0:
        return torch.tensor(0.0, device=pred_bboxes_5d.device, dtype=pred_bboxes_5d.dtype)
    
    # Compute IoU matrix (N, N) but we only need diagonal
    # More efficient: compute one-to-one IoU
    ious = []
    for i in range(N):
        iou = rotated_iou(
            pred_bboxes_5d[i:i+1],
            gt_bboxes_5d[i:i+1],
            eps=eps
        )
        ious.append(iou[0, 0])
    
    ious = torch.stack(ious)
    
    # IoU loss: 1 - IoU
    loss = 1.0 - ious
    
    return loss.mean()


class CombinedOBBLoss(nn.Module):
    """
    Combined loss for OBB detection with configurable components.
    
    Combines:
    - L1 loss for bbox center and size
    - Rotated IoU loss
    - Angle loss (wrap-aware or sincos)
    
    Args:
        angle_mode (str): 'direct' or 'sincos'
        loss_weights (dict): Weights for each loss component
            - 'l1': L1 loss weight (default: 5.0)
            - 'riou': Rotated IoU weight (default: 8.0)
            - 'angle': Angle loss weight (default: 2.0)
    """
    
    def __init__(
        self,
        angle_mode: str = 'direct',
        loss_weights: dict | None = None
    ):
        super().__init__()
        self.angle_mode = angle_mode
        
        # Default weights from specification
        default_weights = {
            'l1': 5.0,
            'riou': 8.0,
            'angle': 2.0,
        }
        self.loss_weights = {**default_weights, **(loss_weights or {})}
        
        self.angle_loss = EnhancedAngleLoss(mode=angle_mode)
    
    def forward(
        self,
        pred_bboxes: torch.Tensor,
        pred_angles: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_angles: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute combined OBB loss.
        
        Args:
            pred_bboxes: Predicted bbox (N, 4) - (cx, cy, w, h)
            pred_angles: Predicted angles
                - If direct: (N, 1) in radians
                - If sincos: (N, 2) as (sin, cos)
            gt_bboxes: Ground truth bbox (N, 4)
            gt_angles: Ground truth angles (N,) in radians
        
        Returns:
            losses: Dictionary of loss components
        """
        N = pred_bboxes.shape[0]
        
        if N == 0:
            device = pred_bboxes.device
            dtype = pred_bboxes.dtype
            return {
                'loss_l1': torch.tensor(0.0, device=device, dtype=dtype),
                'loss_riou': torch.tensor(0.0, device=device, dtype=dtype),
                'loss_angle': torch.tensor(0.0, device=device, dtype=dtype),
            }
        
        # L1 loss for bbox
        loss_l1 = F.l1_loss(pred_bboxes, gt_bboxes, reduction='mean')
        
        # Convert angle to single value for IoU computation
        if self.angle_mode == 'sincos':
            # pred_angles: (N, 2)
            pred_angle_val = torch.atan2(pred_angles[:, 0], pred_angles[:, 1])  # (N,)
        else:
            # pred_angles: (N, 1) or (N,)
            pred_angle_val = pred_angles.squeeze(-1) if pred_angles.dim() > 1 else pred_angles
        
        # Construct 5D bboxes
        pred_bboxes_5d = torch.cat([pred_bboxes, pred_angle_val.unsqueeze(-1)], dim=-1)
        gt_bboxes_5d = torch.cat([gt_bboxes, gt_angles.unsqueeze(-1)], dim=-1)
        
        # Rotated IoU loss
        loss_riou = oriented_iou_loss(pred_bboxes_5d, gt_bboxes_5d)
        
        # Angle loss
        loss_angle = self.angle_loss(pred_angles, gt_angles)
        
        # Weighted combination
        losses = {
            'loss_l1': loss_l1 * self.loss_weights['l1'],
            'loss_riou': loss_riou * self.loss_weights['riou'],
            'loss_angle': loss_angle * self.loss_weights['angle'],
        }
        
        return losses


# Unit tests
def test_wrap_aware_angle_loss():
    """Test wrap-aware angle loss."""
    # Test 1: No wrapping needed
    pred = torch.tensor([0.1, 0.5])
    gt = torch.tensor([0.0, 0.4])
    loss = wrap_aware_angle_loss(pred, gt)
    expected = (0.1 + 0.1) / 2
    assert torch.isclose(loss, torch.tensor(expected), atol=1e-5), f"Expected {expected}, got {loss}"
    
    # Test 2: Wrapping at π
    pred = torch.tensor([3.0])
    gt = torch.tensor([-3.1])
    loss = wrap_aware_angle_loss(pred, gt)
    # Difference should be ~0.14 (wrapped), not 6.1
    assert loss < 0.2, f"Wrapped loss should be small, got {loss}"
    
    print("✓ wrap_aware_angle_loss tests passed")


def test_sincos_angle_loss():
    """Test sincos angle loss."""
    # Test: 30 degrees and 0 degrees
    pred = torch.tensor([[0.5, 0.866], [0.0, 1.0]])
    gt = torch.tensor([0.524, 0.0])  # 30° and 0° in radians
    loss = sincos_angle_loss(pred, gt)
    assert loss < 0.1, f"Loss should be small for accurate predictions, got {loss}"
    
    print("✓ sincos_angle_loss tests passed")


def test_angle_consistency_loss():
    """Test angle consistency loss."""
    # Perfect unit vectors
    pred = torch.tensor([[0.6, 0.8], [1.0, 0.0]])  # Norm = 1
    loss = angle_consistency_loss(pred)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5), f"Perfect vectors should have 0 loss, got {loss}"
    
    # Imperfect vectors
    pred = torch.tensor([[0.5, 0.5]])  # Norm² = 0.5
    loss = angle_consistency_loss(pred)
    expected = (0.5 - 1.0) ** 2  # MSE loss
    assert torch.isclose(loss, torch.tensor(expected), atol=1e-5), f"Expected {expected}, got {loss}"
    
    print("✓ angle_consistency_loss tests passed")


if __name__ == '__main__':
    print("Running unit tests for enhanced OBB loss...")
    test_wrap_aware_angle_loss()
    test_sincos_angle_loss()
    test_angle_consistency_loss()
    print("\n✅ All tests passed!")
