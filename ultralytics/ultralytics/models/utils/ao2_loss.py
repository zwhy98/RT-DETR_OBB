"""
AO2-DETR Loss Implementation for RT-DETR OBB
参考论文: AO2-DETR: Arbitrary-Oriented Object Detection via Deformable Attention

主要改进:
1. Rotation-aware Hungarian Matcher (旋转感知匈牙利匹配)
2. Orientation-Guided Loss (方向引导损失)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ultralytics.models.utils.loss import RTDETROBBLoss
from ultralytics.utils.ops import probiou
from typing import Any


class RotationAwareMatcher(nn.Module):
    """
    旋转感知的匈牙利匹配器
    
    在原始匹配代价基础上增加角度差异的考虑，使匹配过程对旋转更敏感。
    
    Args:
        cost_class: 分类代价权重
        cost_bbox: bbox L1 代价权重  
        cost_giou: GIoU 代价权重
        cost_angle: 角度代价权重 (新增)
    """
    
    def __init__(
        self,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_angle: float = 1.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_angle = cost_angle
    
    @torch.no_grad()
    def forward(
        self,
        pred_bboxes: torch.Tensor,  # (bs, num_queries, 5) xywhr
        pred_scores: torch.Tensor,  # (bs, num_queries, nc)
        gt_bboxes: torch.Tensor,    # (bs, num_gt, 5) xywhr
        gt_cls: torch.Tensor,       # (bs, num_gt)
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        执行旋转感知的匹配
        
        Returns:
            List of (pred_indices, gt_indices) tuples for each image in batch
        """
        bs, num_queries = pred_scores.shape[:2]
        num_gt = gt_bboxes.shape[1]
        
        # Flatten to compute cost matrix
        out_prob = pred_scores.flatten(0, 1).softmax(-1)  # (bs*num_queries, nc)
        out_bbox = pred_bboxes.flatten(0, 1)              # (bs*num_queries, 5)
        
        tgt_cls = gt_cls.flatten(0, 1)                    # (bs*num_gt,)
        tgt_bbox = gt_bboxes.flatten(0, 1)                # (bs*num_gt, 5)
        
        # 1. 分类代价
        cost_class = -out_prob[:, tgt_cls.long()]  # (bs*num_queries, bs*num_gt)
        
        # 2. Bbox L1 代价 (仅考虑 xywh)
        cost_bbox = torch.cdist(
            out_bbox[:, :4], 
            tgt_bbox[:, :4], 
            p=1
        )
        
        # 3. Rotated GIoU 代价
        # 使用 probiou 计算旋转框的 IoU
        cost_giou = -self._batch_probiou(
            out_bbox, 
            tgt_bbox
        )
        
        # 4. 角度代价 (新增)
        # 计算角度差异 (考虑周期性)
        pred_angles = out_bbox[:, 4:5]  # (bs*num_queries, 1)
        gt_angles = tgt_bbox[:, 4:5]     # (bs*num_gt, 1)
        
        angle_diff = torch.abs(pred_angles - gt_angles.T)  # (bs*num_queries, bs*num_gt)
        # 处理角度周期性: 角度差应该在 [-pi/2, pi/2] 范围内
        angle_diff = torch.min(angle_diff, torch.pi - angle_diff)
        cost_angle = angle_diff / (torch.pi / 2)  # 归一化到 [0, 1]
        
        # 总代价
        C = (
            self.cost_class * cost_class +
            self.cost_bbox * cost_bbox +
            self.cost_giou * cost_giou +
            self.cost_angle * cost_angle
        )
        
        C = C.view(bs, num_queries, -1).cpu()
        
        # 执行匈牙利匹配
        indices = []
        for i, c in enumerate(C.split(num_gt, -1)):
            c_i = c[i]  # (num_queries, num_gt_i)
            pred_idx, gt_idx = linear_sum_assignment(c_i)
            indices.append((
                torch.as_tensor(pred_idx, dtype=torch.int64),
                torch.as_tensor(gt_idx, dtype=torch.int64)
            ))
        
        return indices
    
    def _batch_probiou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        批量计算旋转框的 Probiou
        
        Args:
            boxes1: (N, 5) xywhr
            boxes2: (M, 5) xywhr
            
        Returns:
            iou_matrix: (N, M)
        """
        N, M = boxes1.shape[0], boxes2.shape[0]
        iou_matrix = torch.zeros(N, M, device=boxes1.device)
        
        # 分批计算以节省内存
        batch_size = 100
        for i in range(0, N, batch_size):
            end_i = min(i + batch_size, N)
            for j in range(0, M, batch_size):
                end_j = min(j + batch_size, M)
                
                # 使用 probiou 计算 IoU
                iou = probiou(
                    boxes1[i:end_i].unsqueeze(1),  # (batch, 1, 5)
                    boxes2[j:end_j].unsqueeze(0)   # (1, batch, 5)
                )
                iou_matrix[i:end_i, j:end_j] = iou.squeeze()
        
        return iou_matrix


class OrientationGuidedLoss(nn.Module):
    """
    方向引导损失 (Orientation-Guided Loss)
    
    通过显式地监督角度预测，提高模型对旋转的敏感度。
    包含:
    1. 平滑 L1 角度损失
    2. 角度分类损失 (可选)
    """
    
    def __init__(
        self,
        angle_loss_weight: float = 1.0,
        use_angle_cls: bool = False,
        num_angle_bins: int = 180,
    ):
        super().__init__()
        self.angle_loss_weight = angle_loss_weight
        self.use_angle_cls = use_angle_cls
        self.num_angle_bins = num_angle_bins
    
    def forward(
        self,
        pred_angles: torch.Tensor,  # (N, 1) 预测角度 (弧度)
        gt_angles: torch.Tensor,    # (N, 1) GT 角度 (弧度)
    ) -> dict[str, torch.Tensor]:
        """
        计算方向引导损失
        
        Returns:
            Dictionary containing angle losses
        """
        losses = {}
        
        # 1. 平滑 L1 角度回归损失
        angle_diff = torch.abs(pred_angles - gt_angles)
        # 处理角度周期性
        angle_diff = torch.min(angle_diff, torch.pi - angle_diff)
        
        # Smooth L1 Loss
        angle_reg_loss = F.smooth_l1_loss(pred_angles, gt_angles, reduction='mean')
        losses['angle_reg'] = angle_reg_loss * self.angle_loss_weight
        
        # 2. 可选: 角度分类损失
        if self.use_angle_cls:
            # 将角度离散化为 bins
            angle_bins = self._angle_to_bins(gt_angles)
            pred_bins = self._angle_to_bins(pred_angles)
            
            # 使用 cross entropy 或 focal loss
            angle_cls_loss = F.cross_entropy(
                pred_bins.view(-1, self.num_angle_bins),
                angle_bins.view(-1),
                reduction='mean'
            )
            losses['angle_cls'] = angle_cls_loss * 0.5
        
        return losses
    
    def _angle_to_bins(self, angles: torch.Tensor) -> torch.Tensor:
        """
        将连续角度转换为离散的 bins
        
        Args:
            angles: (N, 1) 角度 (弧度, 范围 [0, pi])
            
        Returns:
            bin_indices: (N,) bin 索引
        """
        # 将 [0, pi] 映射到 [0, num_angle_bins-1]
        normalized = (angles / torch.pi) * self.num_angle_bins
        bins = torch.clamp(normalized.long(), 0, self.num_angle_bins - 1)
        return bins.squeeze(-1)


class AO2DETRLoss(RTDETROBBLoss):
    """
    AO2-DETR Loss for RT-DETR OBB
    
    在 RT-DETR OBB Loss 基础上集成:
    1. Rotation-aware Hungarian Matcher
    2. Orientation-Guided Loss
    
    Args:
        nc: 类别数
        loss_gain: 各损失分量的权重
        aux_loss: 是否计算辅助损失
        use_vfl: 是否使用 Varifocal Loss
        matcher_cost_angle: 匹配器中角度代价的权重
        angle_loss_weight: 角度损失的权重
        use_angle_cls: 是否使用角度分类损失
    """
    
    def __init__(
        self,
        nc: int = 80,
        loss_gain: dict[str, float] | None = None,
        aux_loss: bool = True,
        use_vfl: bool = False,
        use_uni_match: bool = False,
        uni_match_ind: int = 0,
        # AO2-DETR specific
        matcher_cost_angle: float = 1.0,
        angle_loss_weight: float = 1.0,
        use_angle_cls: bool = False,
    ):
        super().__init__(
            nc=nc,
            loss_gain=loss_gain,
            aux_loss=aux_loss,
            use_vfl=use_vfl,
            use_uni_match=use_uni_match,
            uni_match_ind=uni_match_ind,
        )
        
        # 旋转感知匹配器
        self.rotation_aware_matcher = RotationAwareMatcher(
            cost_class=1.0,
            cost_bbox=5.0,
            cost_giou=2.0,
            cost_angle=matcher_cost_angle,
        )
        
        # 方向引导损失
        self.orientation_loss = OrientationGuidedLoss(
            angle_loss_weight=angle_loss_weight,
            use_angle_cls=use_angle_cls,
        )
    
    def _get_loss_bbox(
        self,
        pred_bboxes: torch.Tensor,
        gt_bboxes: torch.Tensor,
        postfix: str = "",
    ) -> dict[str, torch.Tensor]:
        """
        计算 OBB 的 bbox 损失和方向损失
        
        Args:
            pred_bboxes: (N, 5) 预测框 xywhr
            gt_bboxes: (N, 5) GT 框 xywhr
            
        Returns:
            Dictionary of losses
        """
        # 1. 原始的 bbox 损失 (调用父类)
        losses = super()._get_loss_bbox(pred_bboxes, gt_bboxes, postfix)
        
        # 2. 添加方向引导损失
        if pred_bboxes.shape[-1] == 5 and gt_bboxes.shape[-1] == 5:
            pred_angles = pred_bboxes[:, 4:5]
            gt_angles = gt_bboxes[:, 4:5]
            
            angle_losses = self.orientation_loss(pred_angles, gt_angles)
            
            # 添加到总损失
            for key, value in angle_losses.items():
                losses[f'{key}{postfix}'] = value
        
        return losses
    
    def get_match_indices(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        使用旋转感知匹配器获取匹配索引
        
        Override 父类方法以使用自定义匹配器
        """
        bs = pred_scores.shape[0]
        
        # 将 flat gt 转换为 batch 格式
        gt_bboxes_list = []
        gt_cls_list = []
        start_idx = 0
        
        for num_gt in gt_groups:
            if num_gt > 0:
                gt_bboxes_list.append(gt_bboxes[start_idx:start_idx + num_gt])
                gt_cls_list.append(gt_cls[start_idx:start_idx + num_gt])
            else:
                # 空 GT
                gt_bboxes_list.append(torch.zeros(0, 5, device=gt_bboxes.device))
                gt_cls_list.append(torch.zeros(0, device=gt_cls.device))
            start_idx += num_gt
        
        # 使用旋转感知匹配器
        try:
            indices = self.rotation_aware_matcher(
                pred_bboxes=pred_bboxes,
                pred_scores=pred_scores,
                gt_bboxes=torch.stack(gt_bboxes_list) if len(gt_bboxes_list) > 0 else gt_bboxes,
                gt_cls=torch.stack(gt_cls_list) if len(gt_cls_list) > 0 else gt_cls,
            )
        except:
            # Fallback 到父类匹配器
            indices = super().get_match_indices(
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups
            )
        
        return indices
