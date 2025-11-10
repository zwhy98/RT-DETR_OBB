"""
OBB (Oriented Bounding Box) utility functions for RT-DETR.

This module implements the core OBB operations following AO2-DETR paper conventions:
- Angle convention: θ ∈ [0, π/2), with long side as height
- 5-param format: (cx, cy, w, h, θ) in radians
- 4-vertex format: (x1, y1, x2, y2, x3, y3, x4, y4)
- Rotated IoU computation using Shapely polygons

References:
    AO2-DETR: Arbitrary-Oriented Object Detection Transformer
    https://arxiv.org/abs/2205.12785
"""

from __future__ import annotations

import math
import numpy as np
import torch

try:
    from shapely.geometry import Polygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


def normalize_angle(theta: float | torch.Tensor | np.ndarray) -> float | torch.Tensor | np.ndarray:
    """
    Normalize angle to [0, π/2) range following AO2-DETR convention.
    
    Args:
        theta: Angle in radians (any range)
    
    Returns:
        Normalized angle in [0, π/2)
    
    Examples:
        >>> normalize_angle(torch.tensor([3.5, -0.5, 1.8]))
        tensor([0.3584, 1.0708, 0.2292])
    """
    if isinstance(theta, torch.Tensor):
        return torch.remainder(theta, math.pi / 2)
    elif isinstance(theta, np.ndarray):
        return np.remainder(theta, math.pi / 2)
    else:
        return theta % (math.pi / 2)


def xywhr_to_xyxyxyxy(boxes: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """
    Convert 5-param OBB format (cx, cy, w, h, θ) to 4-vertex format.
    
    Implements AO2-DETR equation (1)-(3):
    - Rotation matrix R(θ)
    - Four corners relative to center
    - Absolute vertex coordinates
    
    Args:
        boxes: Shape (..., 5) with [cx, cy, w, h, theta]
               theta in radians, convention: θ ∈ [0, π/2)
    
    Returns:
        vertices: Shape (..., 8) with [x1, y1, x2, y2, x3, y3, x4, y4]
                  Vertices ordered clockwise from top-left
    
    Examples:
        >>> box = torch.tensor([[100, 100, 50, 30, 0.5]])
        >>> vertices = xywhr_to_xyxyxyxy(box)
        >>> vertices.shape
        torch.Size([1, 8])
    """
    is_numpy = isinstance(boxes, np.ndarray)
    if is_numpy:
        boxes = torch.from_numpy(boxes)
    
    original_shape = boxes.shape
    boxes = boxes.reshape(-1, 5)
    
    cx, cy, w, h, theta = boxes.unbind(dim=-1)
    
    # Rotation matrix
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    
    # Half dimensions
    w_half = w / 2
    h_half = h / 2
    
    # Four corners in local coordinate (before rotation)
    # Order: top-left, top-right, bottom-right, bottom-left
    corners_x = torch.stack([-w_half, w_half, w_half, -w_half], dim=-1)  # (N, 4)
    corners_y = torch.stack([-h_half, -h_half, h_half, h_half], dim=-1)  # (N, 4)
    
    # Apply rotation
    # R = [[cos, -sin], [sin, cos]]
    rotated_x = corners_x * cos_t.unsqueeze(-1) - corners_y * sin_t.unsqueeze(-1)
    rotated_y = corners_x * sin_t.unsqueeze(-1) + corners_y * cos_t.unsqueeze(-1)
    
    # Translate to absolute coordinates
    x1, x2, x3, x4 = (rotated_x + cx.unsqueeze(-1)).unbind(dim=-1)
    y1, y2, y3, y4 = (rotated_y + cy.unsqueeze(-1)).unbind(dim=-1)
    
    # Stack to (N, 8)
    vertices = torch.stack([x1, y1, x2, y2, x3, y3, x4, y4], dim=-1)
    vertices = vertices.reshape(original_shape[:-1] + (8,))
    
    return vertices.numpy() if is_numpy else vertices


def xyxyxyxy_to_xywhr(vertices: torch.Tensor | np.ndarray, 
                       long_side_as_h: bool = True) -> torch.Tensor | np.ndarray:
    """
    Convert 4-vertex format to 5-param OBB format (cx, cy, w, h, θ).
    
    Following AO2-DETR convention:
    - Compute center as mean of 4 vertices
    - Compute width and height from edge lengths
    - Enforce θ ∈ [0, π/2) with long side as height
    
    Args:
        vertices: Shape (..., 8) with [x1, y1, x2, y2, x3, y3, x4, y4]
        long_side_as_h: If True, ensure h >= w and adjust θ accordingly
    
    Returns:
        boxes: Shape (..., 5) with [cx, cy, w, h, theta]
    
    Examples:
        >>> verts = torch.tensor([[90, 85, 110, 85, 110, 115, 90, 115]])
        >>> box = xyxyxyxy_to_xywhr(verts)
        >>> box
        tensor([[100., 100.,  20.,  30., 0.]])
    """
    is_numpy = isinstance(vertices, np.ndarray)
    if is_numpy:
        vertices = torch.from_numpy(vertices)
    
    original_shape = vertices.shape
    vertices = vertices.reshape(-1, 8)
    
    x1, y1, x2, y2, x3, y3, x4, y4 = vertices.unbind(dim=-1)
    
    # Center point
    cx = (x1 + x2 + x3 + x4) / 4
    cy = (y1 + y2 + y3 + y4) / 4
    
    # Edge vectors (assuming clockwise: top, right, bottom, left)
    edge1_x, edge1_y = x2 - x1, y2 - y1  # top edge
    edge2_x, edge2_y = x3 - x2, y3 - y2  # right edge
    
    # Edge lengths
    len1 = torch.sqrt(edge1_x**2 + edge1_y**2)
    len2 = torch.sqrt(edge2_x**2 + edge2_y**2)
    
    # Initial width and height
    w = len1
    h = len2
    
    # Angle from edge1 (top edge)
    theta = torch.atan2(edge1_y, edge1_x)
    
    # Normalize to [0, π/2) and swap w/h if needed
    if long_side_as_h:
        # If width > height, rotate by 90° and swap
        swap_mask = w > h
        w_new = torch.where(swap_mask, h, w)
        h_new = torch.where(swap_mask, w, h)
        theta_new = torch.where(swap_mask, theta + math.pi/2, theta)
        w, h, theta = w_new, h_new, theta_new
    
    # Normalize angle to [0, π/2)
    theta = normalize_angle(theta)
    
    boxes = torch.stack([cx, cy, w, h, theta], dim=-1)
    boxes = boxes.reshape(original_shape[:-1] + (5,))
    
    return boxes.numpy() if is_numpy else boxes


def rotated_iou(boxes1: torch.Tensor | np.ndarray, 
                boxes2: torch.Tensor | np.ndarray,
                eps: float = 1e-7) -> torch.Tensor | np.ndarray:
    """
    Compute Rotated IoU between two sets of OBBs.
    
    Uses either Shapely (if available) or a PyTorch-based polygon intersection method.
    Implements AO2-DETR's rotated IoU for matching and loss.
    
    Args:
        boxes1: Shape (N, 5) with [cx, cy, w, h, theta]
        boxes2: Shape (M, 5) with [cx, cy, w, h, theta]
        eps: Small value to avoid division by zero
    
    Returns:
        iou: Shape (N, M) with IoU values in [0, 1]
    
    Examples:
        >>> box1 = torch.tensor([[100, 100, 50, 30, 0.5]])
        >>> box2 = torch.tensor([[100, 100, 50, 30, 0.5], [200, 200, 40, 40, 0]])
        >>> iou = rotated_iou(box1, box2)
        >>> iou[0, 0]  # Self IoU should be ~1.0
        tensor(1.0000)
    """
    is_numpy_1 = isinstance(boxes1, np.ndarray)
    is_numpy_2 = isinstance(boxes2, np.ndarray)
    return_numpy = is_numpy_1 or is_numpy_2
    
    if is_numpy_1:
        boxes1 = torch.from_numpy(boxes1)
    if is_numpy_2:
        boxes2 = torch.from_numpy(boxes2)
    
    N = boxes1.shape[0]
    M = boxes2.shape[0]
    
    if HAS_SHAPELY:
        # Use Shapely for accurate computation
        iou_matrix = _rotated_iou_shapely(boxes1, boxes2, eps)
    else:
        # Use approximate PyTorch implementation
        iou_matrix = _rotated_iou_torch(boxes1, boxes2, eps)
    
    return iou_matrix.numpy() if return_numpy else iou_matrix


def _rotated_iou_shapely(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute Rotated IoU using Shapely (accurate but slower)."""
    # Convert to vertices
    verts1 = xywhr_to_xyxyxyxy(boxes1)  # (N, 8)
    verts2 = xywhr_to_xyxyxyxy(boxes2)  # (M, 8)
    
    N = verts1.shape[0]
    M = verts2.shape[0]
    
    iou_matrix = torch.zeros(N, M, dtype=boxes1.dtype, device=boxes1.device)
    
    # Convert to numpy for Shapely
    verts1_np = verts1.cpu().numpy()
    verts2_np = verts2.cpu().numpy()
    
    for i in range(N):
        coords1 = verts1_np[i].reshape(4, 2)
        poly1 = Polygon(coords1)
        
        if not poly1.is_valid:
            poly1 = poly1.buffer(0)
        
        for j in range(M):
            coords2 = verts2_np[j].reshape(4, 2)
            poly2 = Polygon(coords2)
            
            if not poly2.is_valid:
                poly2 = poly2.buffer(0)
            
            try:
                intersection = poly1.intersection(poly2).area
                union = poly1.union(poly2).area
                iou_matrix[i, j] = intersection / (union + eps)
            except Exception:
                iou_matrix[i, j] = 0.0
    
    return iou_matrix


def _rotated_iou_torch(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute approximate Rotated IoU using PyTorch (faster but less accurate).
    
    Uses a simplified method: compute axis-aligned bounding box IoU as approximation.
    This is faster but less accurate than true rotated IoU.
    """
    # Convert to vertices
    verts1 = xywhr_to_xyxyxyxy(boxes1)  # (N, 8)
    verts2 = xywhr_to_xyxyxyxy(boxes2)  # (M, 8)
    
    N = verts1.shape[0]
    M = verts2.shape[0]
    
    # Extract x and y coordinates
    x1 = verts1[:, [0, 2, 4, 6]]  # (N, 4)
    y1 = verts1[:, [1, 3, 5, 7]]  # (N, 4)
    x2 = verts2[:, [0, 2, 4, 6]]  # (M, 4)
    y2 = verts2[:, [1, 3, 5, 7]]  # (M, 4)
    
    # Get AABB (axis-aligned bounding boxes)
    x1_min, x1_max = x1.min(dim=1)[0], x1.max(dim=1)[0]  # (N,)
    y1_min, y1_max = y1.min(dim=1)[0], y1.max(dim=1)[0]  # (N,)
    x2_min, x2_max = x2.min(dim=1)[0], x2.max(dim=1)[0]  # (M,)
    y2_min, y2_max = y2.min(dim=1)[0], y2.max(dim=1)[0]  # (M,)
    
    # Compute pairwise AABB IoU as approximation
    x1_min = x1_min.unsqueeze(1)  # (N, 1)
    x1_max = x1_max.unsqueeze(1)  # (N, 1)
    y1_min = y1_min.unsqueeze(1)  # (N, 1)
    y1_max = y1_max.unsqueeze(1)  # (N, 1)
    
    x2_min = x2_min.unsqueeze(0)  # (1, M)
    x2_max = x2_max.unsqueeze(0)  # (1, M)
    y2_min = y2_min.unsqueeze(0)  # (1, M)
    y2_max = y2_max.unsqueeze(0)  # (1, M)
    
    # Intersection
    inter_w = (torch.minimum(x1_max, x2_max) - torch.maximum(x1_min, x2_min)).clamp(min=0)
    inter_h = (torch.minimum(y1_max, y2_max) - torch.maximum(y1_min, y2_min)).clamp(min=0)
    inter_area = inter_w * inter_h  # (N, M)
    
    # Union
    area1 = (x1_max - x1_min) * (y1_max - y1_min)  # (N, 1)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)  # (1, M)
    union_area = area1 + area2 - inter_area  # (N, M)
    
    iou_matrix = inter_area / (union_area + eps)
    
    return iou_matrix


def angle_diff(theta1: torch.Tensor, theta2: torch.Tensor, 
               wrap_aware: bool = True) -> torch.Tensor:
    """
    Compute angle difference with optional wrap-around handling.
    
    For angle regression loss, use wrap-aware difference:
    min(|Δθ|, π - |Δθ|)
    
    Args:
        theta1: Predicted angles
        theta2: Target angles
        wrap_aware: If True, use minimum angular distance
    
    Returns:
        Angle difference in radians
    
    Examples:
        >>> pred = torch.tensor([0.1, 1.5])
        >>> target = torch.tensor([0.2, 0.1])
        >>> angle_diff(pred, target, wrap_aware=True)
        tensor([0.1000, 0.3708])
    """
    diff = torch.abs(theta1 - theta2)
    if wrap_aware:
        diff = torch.minimum(diff, math.pi / 2 - diff)
    return diff


def check_obb_roundtrip(boxes_5param: torch.Tensor, 
                        tolerance: float = 1e-3) -> dict:
    """
    Validate round-trip conversion: 5-param → 4-vertex → 5-param.
    
    Acceptance criteria (from requirements):
    - Area error < 0.1%
    - Center point error < 1e-3 pixels
    
    Args:
        boxes_5param: Shape (N, 5) with [cx, cy, w, h, theta]
        tolerance: Maximum allowed center point error
    
    Returns:
        dict with validation results:
            - 'passed': bool
            - 'center_error': max center point error
            - 'area_error_pct': max area error percentage
            - 'angle_error': max angle error
    
    Examples:
        >>> boxes = torch.tensor([[100, 100, 50, 30, 0.5]])
        >>> result = check_obb_roundtrip(boxes)
        >>> result['passed']
        True
    """
    # Forward: 5-param → vertices
    vertices = xywhr_to_xyxyxyxy(boxes_5param)
    
    # Backward: vertices → 5-param
    boxes_recovered = xyxyxyxy_to_xywhr(vertices, long_side_as_h=True)
    
    # Check center points
    center_error = torch.sqrt(
        (boxes_5param[:, 0] - boxes_recovered[:, 0])**2 + 
        (boxes_5param[:, 1] - boxes_recovered[:, 1])**2
    ).max().item()
    
    # Check areas
    area_orig = boxes_5param[:, 2] * boxes_5param[:, 3]
    area_recovered = boxes_recovered[:, 2] * boxes_recovered[:, 3]
    area_error_pct = (torch.abs(area_orig - area_recovered) / area_orig * 100).max().item()
    
    # Check angles (with wrap-around)
    angle_error = angle_diff(boxes_5param[:, 4], boxes_recovered[:, 4]).max().item()
    
    passed = (center_error < tolerance) and (area_error_pct < 0.1)
    
    return {
        'passed': passed,
        'center_error': center_error,
        'area_error_pct': area_error_pct,
        'angle_error': angle_error,
    }


if __name__ == "__main__":
    # Unit tests
    print("Running OBB utility tests...")
    
    # Test 1: Round-trip conversion
    test_boxes = torch.tensor([
        [100, 100, 50, 30, 0.5],
        [200, 150, 80, 60, 0.0],
        [300, 300, 40, 40, math.pi/4],
    ])
    result = check_obb_roundtrip(test_boxes)
    print(f"Round-trip test: {'✅ PASSED' if result['passed'] else '❌ FAILED'}")
    print(f"  Center error: {result['center_error']:.6f} px")
    print(f"  Area error: {result['area_error_pct']:.6f}%")
    print(f"  Angle error: {result['angle_error']:.6f} rad")
    
    # Test 2: Self IoU
    box1 = torch.tensor([[100, 100, 50, 30, 0.5]])
    iou = rotated_iou(box1, box1)
    print(f"\nSelf IoU test: {'✅ PASSED' if iou[0, 0] > 0.99 else '❌ FAILED'}")
    print(f"  IoU: {iou[0, 0]:.6f}")
    
    # Test 3: Distant boxes IoU
    box2 = torch.tensor([[500, 500, 50, 30, 0.5]])
    iou_dist = rotated_iou(box1, box2)
    print(f"\nDistant IoU test: {'✅ PASSED' if iou_dist[0, 0] < 0.01 else '❌ FAILED'}")
    print(f"  IoU: {iou_dist[0, 0]:.6f}")
    
    print("\n✅ All tests completed!")
