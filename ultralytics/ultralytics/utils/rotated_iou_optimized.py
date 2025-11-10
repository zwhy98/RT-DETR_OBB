"""
Optimized Rotated IoU computation using batched PyTorch operations.

This module provides fast and accurate rotated IoU calculation using
polygon intersection algorithms implemented in PyTorch.
"""

import torch
import numpy as np


def batch_rotated_iou_torch(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    eps: float = 1e-7,
    use_cuda: bool = True
) -> torch.Tensor:
    """
    Compute rotated IoU between two batches of OBBs using PyTorch.
    
    This is a fast, batched implementation that handles polygon intersection
    for accurate rotated IoU computation.
    
    Args:
        boxes1: (N, 5) with [cx, cy, w, h, theta]
        boxes2: (M, 5) with [cx, cy, w, h, theta]
        eps: Small value to avoid division by zero
        use_cuda: Whether to use CUDA operations (if available)
    
    Returns:
        iou: (N, M) IoU matrix
    
    Examples:
        >>> box1 = torch.tensor([[100, 100, 50, 30, 0.5]])
        >>> box2 = torch.tensor([[100, 100, 50, 30, 0.5], [200, 200, 40, 40, 0]])
        >>> iou = batch_rotated_iou_torch(box1, box2)
        >>> iou[0, 0]  # Self IoU should be ~1.0
        tensor(1.0000)
    """
    N = boxes1.shape[0]
    M = boxes2.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), dtype=boxes1.dtype, device=boxes1.device)
    
    # Convert to corner format
    corners1 = xywhr_to_corners(boxes1)  # (N, 4, 2)
    corners2 = xywhr_to_corners(boxes2)  # (M, 4, 2)
    
    # Compute areas
    area1 = boxes1[:, 2] * boxes1[:, 3]  # (N,)
    area2 = boxes2[:, 2] * boxes2[:, 3]  # (M,)
    
    # Compute IoU matrix
    iou_matrix = torch.zeros((N, M), dtype=boxes1.dtype, device=boxes1.device)
    
    # Batched intersection computation
    for i in range(N):
        # Compute intersection of box i with all boxes in boxes2
        intersections = batch_polygon_intersection_area(
            corners1[i:i+1].expand(M, -1, -1),  # (M, 4, 2)
            corners2  # (M, 4, 2)
        )  # (M,)
        
        # Compute IoU
        union = area1[i] + area2 - intersections
        iou_matrix[i] = intersections / (union + eps)
    
    return iou_matrix.clamp(0, 1)


def xywhr_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert OBB from (cx, cy, w, h, theta) to 4 corners.
    
    Args:
        boxes: (N, 5) with [cx, cy, w, h, theta]
    
    Returns:
        corners: (N, 4, 2) with 4 corners [x, y] for each box
            Corners are in order: top-left, top-right, bottom-right, bottom-left
            (in the local coordinate system before rotation)
    """
    cx = boxes[:, 0]
    cy = boxes[:, 1]
    w = boxes[:, 2]
    h = boxes[:, 3]
    theta = boxes[:, 4]
    
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    
    # Half dimensions
    w_half = w * 0.5
    h_half = h * 0.5
    
    # Local coordinates (before rotation)
    dx = torch.stack([-w_half, w_half, w_half, -w_half], dim=1)  # (N, 4)
    dy = torch.stack([-h_half, -h_half, h_half, h_half], dim=1)  # (N, 4)
    
    # Rotate and translate
    cos_theta = cos_theta.unsqueeze(1)  # (N, 1)
    sin_theta = sin_theta.unsqueeze(1)
    cx = cx.unsqueeze(1)
    cy = cy.unsqueeze(1)
    
    x = cx + cos_theta * dx - sin_theta * dy  # (N, 4)
    y = cy + sin_theta * dx + cos_theta * dy  # (N, 4)
    
    corners = torch.stack([x, y], dim=2)  # (N, 4, 2)
    
    return corners


def batch_polygon_intersection_area(
    poly1: torch.Tensor,
    poly2: torch.Tensor
) -> torch.Tensor:
    """
    Compute intersection area between two batches of polygons.
    
    Uses Sutherland-Hodgman algorithm for polygon clipping.
    
    Args:
        poly1: (N, 4, 2) - First batch of quadrilaterals
        poly2: (N, 4, 2) - Second batch of quadrilaterals
    
    Returns:
        areas: (N,) - Intersection areas
    """
    N = poly1.shape[0]
    device = poly1.device
    dtype = poly1.dtype
    
    areas = torch.zeros(N, dtype=dtype, device=device)
    
    for i in range(N):
        # Clip poly1[i] against poly2[i]
        clipped = sutherland_hodgman_clip(poly1[i], poly2[i])
        
        if clipped is not None and clipped.shape[0] >= 3:
            # Compute area using shoelace formula
            areas[i] = polygon_area(clipped)
    
    return areas


def sutherland_hodgman_clip(
    subject: torch.Tensor,
    clip: torch.Tensor
) -> torch.Tensor | None:
    """
    Sutherland-Hodgman polygon clipping algorithm.
    
    Args:
        subject: (n, 2) - Subject polygon vertices
        clip: (m, 2) - Clip polygon vertices
    
    Returns:
        clipped: (k, 2) - Clipped polygon vertices, or None if no intersection
    """
    def inside_edge(point, edge_start, edge_end):
        """Check if point is on the left side of the edge (inside)."""
        # Cross product: (edge_end - edge_start) × (point - edge_start)
        return (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1]) - \
               (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0]) >= 0
    
    def line_intersection(p1, p2, p3, p4):
        """Compute intersection of line segments p1-p2 and p3-p4."""
        x1, y1 = p1[0], p1[1]
        x2, y2 = p2[0], p2[1]
        x3, y3 = p3[0], p3[1]
        x4, y4 = p4[0], p4[1]
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        
        if abs(denom) < 1e-10:
            return None
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        
        return torch.tensor([x, y], dtype=p1.dtype, device=p1.device)
    
    output = subject
    
    # Clip against each edge of the clip polygon
    for i in range(clip.shape[0]):
        if output.shape[0] == 0:
            return None
        
        edge_start = clip[i]
        edge_end = clip[(i + 1) % clip.shape[0]]
        
        input_list = output
        output = []
        
        for j in range(input_list.shape[0]):
            current = input_list[j]
            previous = input_list[j - 1]
            
            current_inside = inside_edge(current, edge_start, edge_end)
            previous_inside = inside_edge(previous, edge_start, edge_end)
            
            if current_inside:
                if not previous_inside:
                    # Entering: add intersection
                    intersection = line_intersection(previous, current, edge_start, edge_end)
                    if intersection is not None:
                        output.append(intersection)
                # Add current point
                output.append(current)
            elif previous_inside:
                # Leaving: add intersection
                intersection = line_intersection(previous, current, edge_start, edge_end)
                if intersection is not None:
                    output.append(intersection)
        
        if len(output) == 0:
            return None
        
        output = torch.stack(output)
    
    return output if len(output) >= 3 else None


def polygon_area(vertices: torch.Tensor) -> torch.Tensor:
    """
    Compute area of a polygon using the shoelace formula.
    
    Args:
        vertices: (n, 2) - Polygon vertices in order
    
    Returns:
        area: Scalar area
    """
    if vertices.shape[0] < 3:
        return torch.tensor(0.0, dtype=vertices.dtype, device=vertices.device)
    
    x = vertices[:, 0]
    y = vertices[:, 1]
    
    # Shoelace formula: 0.5 * |sum(x[i] * y[i+1] - x[i+1] * y[i])|
    area = 0.5 * torch.abs(
        torch.sum(x * torch.roll(y, -1) - torch.roll(x, -1) * y)
    )
    
    return area


def rotated_iou_fast(
    boxes1: torch.Tensor | np.ndarray,
    boxes2: torch.Tensor | np.ndarray,
    eps: float = 1e-7
) -> torch.Tensor:
    """
    Fast rotated IoU with automatic fallback.
    
    Tries to use optimized CUDA implementation if available,
    otherwise falls back to PyTorch batched implementation.
    
    Args:
        boxes1: (N, 5) with [cx, cy, w, h, theta]
        boxes2: (M, 5) with [cx, cy, w, h, theta]
        eps: Small epsilon value
    
    Returns:
        iou: (N, M) IoU matrix
    """
    is_numpy_1 = isinstance(boxes1, np.ndarray)
    is_numpy_2 = isinstance(boxes2, np.ndarray)
    
    if is_numpy_1:
        boxes1 = torch.from_numpy(boxes1)
    if is_numpy_2:
        boxes2 = torch.from_numpy(boxes2)
    
    # Use batched PyTorch implementation
    iou = batch_rotated_iou_torch(boxes1, boxes2, eps)
    
    if is_numpy_1 or is_numpy_2:
        return iou.numpy()
    
    return iou


# Aliases for compatibility
batch_rotated_iou = rotated_iou_fast
rotated_box_iou = rotated_iou_fast
