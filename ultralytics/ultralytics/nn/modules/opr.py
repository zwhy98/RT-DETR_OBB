"""
Oriented Proposal Refinement (OPR) module for RT-DETR OBB.

This module refines encoder features by sampling aligned features along oriented bounding boxes,
using large kernel convolutions and bilinear interpolation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_
import math


class OrientedProposalRefinement(nn.Module):
    """
    Oriented Proposal Refinement (OPR) module.
    
    Performs feature alignment by sampling features along oriented bounding box grids
    using bilinear interpolation. Uses three-branch large kernel convolutions
    (1×1, 5×1+1×5, 7×1+1×7) for feature enhancement.
    
    Args:
        in_channels (int): Input feature channels
        hidden_dim (int): Hidden dimension
        grid_size (int): Sampling grid size (e.g., 7 for 7×7 grid)
        num_levels (int): Number of feature pyramid levels
    
    Examples:
        >>> opr = OrientedProposalRefinement(256, 256, grid_size=7)
        >>> feats = [torch.randn(2, 256, 64, 64)]
        >>> proposals = torch.randn(2, 300, 5)  # (bs, num_queries, 5)
        >>> refined_feats = opr(feats, proposals, [(64, 64)])
        >>> refined_feats[0].shape
        torch.Size([2, 256, 64, 64])
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        grid_size: int = 7,
        num_levels: int = 3,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_levels = num_levels
        
        # Three-branch large kernel convolutions
        # Branch 1: 1×1 conv (identity-like)
        self.conv_1x1 = nn.Conv2d(in_channels, hidden_dim, 1)
        
        # Branch 2: 5×1 + 1×5 (decomposed 5×5)
        self.conv_5x1 = nn.Conv2d(in_channels, hidden_dim, (5, 1), padding=(2, 0))
        self.conv_1x5 = nn.Conv2d(hidden_dim, hidden_dim, (1, 5), padding=(0, 2))
        
        # Branch 3: 7×1 + 1×7 (decomposed 7×7)
        self.conv_7x1 = nn.Conv2d(in_channels, hidden_dim, (7, 1), padding=(3, 0))
        self.conv_1x7 = nn.Conv2d(hidden_dim, hidden_dim, (1, 7), padding=(0, 3))
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, 1),
        )
        
        # Feature alignment MLP (processes sampled features)
        self.align_mlp = nn.Sequential(
            nn.Linear(in_channels * grid_size * grid_size, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels),
        )
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0.0)
    
    def forward(
        self,
        feats: list[torch.Tensor],
        proposals: torch.Tensor,
        feat_shapes: list[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """
        Refine features using oriented proposal alignment.
        
        Args:
            feats: List of feature maps (bs, C, H, W) for each level
            proposals: Oriented proposals (bs, num_queries, 5) - (cx, cy, w, h, θ)
                in normalized coordinates [0, 1]
            feat_shapes: List of (H, W) for each feature level
        
        Returns:
            refined_feats: List of refined feature maps with same shapes as input
        """
        refined_feats = []
        
        for level_idx, (feat, (H, W)) in enumerate(zip(feats[:self.num_levels], feat_shapes[:self.num_levels])):
            # Apply three-branch large kernel convolutions
            branch1 = self.conv_1x1(feat)
            
            branch2 = self.conv_5x1(feat)
            branch2 = self.conv_1x5(branch2)
            
            branch3 = self.conv_7x1(feat)
            branch3 = self.conv_1x7(branch3)
            
            # Concatenate and fuse
            multi_scale = torch.cat([branch1, branch2, branch3], dim=1)
            fused = self.fusion(multi_scale)
            
            # Sample features along OBB grids
            # This provides rotated context for each proposal
            aligned_features = self._sample_obb_features(feat, proposals, (H, W))
            
            # Write back aligned features (residual connection)
            # For simplicity, we add a global context from aligned features
            # In practice, this could be more sophisticated (e.g., deformable writing)
            if aligned_features is not None:
                # Pool aligned features to match spatial dimensions
                # aligned_features: (bs, num_queries, C)
                # We need to distribute this back to the feature map
                # Simple approach: broadcast and add
                bs, C, fH, fW = fused.shape
                global_context = aligned_features.mean(dim=1, keepdim=True)  # (bs, 1, C)
                global_context = global_context.permute(0, 2, 1)  # (bs, C, 1)
                global_context = global_context.reshape(bs, C, 1, 1).expand(bs, C, fH, fW)
                fused = fused + global_context
            
            refined_feats.append(fused)
        
        # Append remaining levels unchanged
        if len(feats) > self.num_levels:
            refined_feats.extend(feats[self.num_levels:])
        
        return refined_feats
    
    def _sample_obb_features(
        self,
        feat: torch.Tensor,
        proposals: torch.Tensor,
        feat_shape: tuple[int, int],
    ) -> torch.Tensor | None:
        """
        Sample features along oriented bounding box grids using bilinear interpolation.
        
        Args:
            feat: Feature map (bs, C, H, W)
            proposals: OBB proposals (bs, num_queries, 5) - (cx, cy, w, h, θ)
            feat_shape: (H, W) of the feature map
        
        Returns:
            sampled_features: (bs, num_queries, C) or None if sampling fails
        """
        bs, C, H, W = feat.shape
        num_queries = proposals.shape[1]
        device = feat.device
        dtype = feat.dtype
        
        # Extract proposal parameters
        cx = proposals[..., 0]  # (bs, num_queries)
        cy = proposals[..., 1]
        w = proposals[..., 2]
        h = proposals[..., 3]
        theta = proposals[..., 4]
        
        # Generate sampling grid in local OBB coordinates
        # Grid: [-1, 1] × [-1, 1] with grid_size × grid_size points
        grid_1d = torch.linspace(-1, 1, self.grid_size, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(grid_1d, grid_1d, indexing='ij')
        grid_local = torch.stack([grid_x, grid_y], dim=-1)  # (grid_size, grid_size, 2)
        grid_local = grid_local.reshape(-1, 2)  # (grid_size^2, 2)
        
        # Transform to global coordinates for each proposal
        # Rotation matrix: R = [[cos, -sin], [sin, cos]]
        cos_theta = torch.cos(theta)  # (bs, num_queries)
        sin_theta = torch.sin(theta)
        
        # Broadcast for all grid points
        # grid_local: (grid_size^2, 2)
        # Need: (bs, num_queries, grid_size^2, 2)
        grid_local = grid_local.unsqueeze(0).unsqueeze(0)  # (1, 1, grid_size^2, 2)
        grid_local = grid_local.expand(bs, num_queries, -1, -1)  # (bs, num_queries, grid_size^2, 2)
        
        # Scale by box dimensions
        w_scaled = w.unsqueeze(-1) * 0.5  # (bs, num_queries, 1)
        h_scaled = h.unsqueeze(-1) * 0.5
        
        grid_x_local = grid_local[..., 0]  # (bs, num_queries, grid_size^2)
        grid_y_local = grid_local[..., 1]
        
        # Apply rotation and translation
        grid_x_global = (cos_theta.unsqueeze(-1) * grid_x_local * w_scaled - 
                         sin_theta.unsqueeze(-1) * grid_y_local * h_scaled + 
                         cx.unsqueeze(-1))
        grid_y_global = (sin_theta.unsqueeze(-1) * grid_x_local * w_scaled + 
                         cos_theta.unsqueeze(-1) * grid_y_local * h_scaled + 
                         cy.unsqueeze(-1))
        
        # Convert to feature map coordinates
        # Normalized coords [0, 1] -> pixel coords [0, H-1] or [0, W-1]
        grid_x_pixels = grid_x_global * (W - 1)
        grid_y_pixels = grid_y_global * (H - 1)
        
        # Stack for grid_sample: (bs, num_queries, grid_size^2, 2)
        # grid_sample expects (bs, H_out, W_out, 2) with values in [-1, 1]
        # We need to convert back to normalized coordinates for grid_sample
        grid_x_norm = 2.0 * grid_x_global - 1.0  # [0,1] -> [-1,1]
        grid_y_norm = 2.0 * grid_y_global - 1.0
        
        sampling_grid = torch.stack([grid_x_norm, grid_y_norm], dim=-1)
        # (bs, num_queries, grid_size^2, 2)
        
        # Reshape for grid_sample: (bs, num_queries * grid_size^2, 1, 2)
        sampling_grid = sampling_grid.reshape(bs, num_queries * self.grid_size * self.grid_size, 1, 2)
        
        # Sample features using bilinear interpolation
        # feat: (bs, C, H, W)
        # sampling_grid: (bs, H_out, W_out, 2) - we use (bs, N, 1, 2)
        sampled = F.grid_sample(
            feat,
            sampling_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )  # (bs, C, num_queries * grid_size^2, 1)
        
        # Reshape: (bs, C, num_queries, grid_size^2)
        sampled = sampled.squeeze(-1).reshape(bs, C, num_queries, self.grid_size * self.grid_size)
        
        # Permute to (bs, num_queries, grid_size^2, C)
        sampled = sampled.permute(0, 2, 3, 1)
        
        # Flatten spatial dimensions and apply MLP
        sampled_flat = sampled.reshape(bs, num_queries, -1)  # (bs, num_queries, grid_size^2 * C)
        
        # Apply alignment MLP
        aligned = self.align_mlp(sampled_flat)  # (bs, num_queries, C)
        
        return aligned


class OrientedProposalRefinementSimple(nn.Module):
    """
    Simplified OPR that only applies large kernel convolutions without alignment.
    
    Useful as a baseline or when alignment overhead is not desired.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        num_levels: int = 3,
    ):
        super().__init__()
        self.num_levels = num_levels
        
        # Three-branch large kernel
        self.conv_1x1 = nn.Conv2d(in_channels, hidden_dim, 1)
        
        self.conv_5x1 = nn.Conv2d(in_channels, hidden_dim, (5, 1), padding=(2, 0))
        self.conv_1x5 = nn.Conv2d(hidden_dim, hidden_dim, (1, 5), padding=(0, 2))
        
        self.conv_7x1 = nn.Conv2d(in_channels, hidden_dim, (7, 1), padding=(3, 0))
        self.conv_1x7 = nn.Conv2d(hidden_dim, hidden_dim, (1, 7), padding=(0, 3))
        
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, 1),
        )
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0.0)
    
    def forward(
        self,
        feats: list[torch.Tensor],
        proposals: torch.Tensor | None = None,
        feat_shapes: list[tuple[int, int]] | None = None,
    ) -> list[torch.Tensor]:
        """
        Refine features using only large kernel convolutions.
        
        Args:
            feats: List of feature maps
            proposals: Not used in this simple version
            feat_shapes: Not used in this simple version
        
        Returns:
            refined_feats: List of refined feature maps
        """
        refined_feats = []
        
        for feat in feats[:self.num_levels]:
            branch1 = self.conv_1x1(feat)
            
            branch2 = self.conv_5x1(feat)
            branch2 = self.conv_1x5(branch2)
            
            branch3 = self.conv_7x1(feat)
            branch3 = self.conv_1x7(branch3)
            
            multi_scale = torch.cat([branch1, branch2, branch3], dim=1)
            fused = self.fusion(multi_scale)
            
            refined_feats.append(fused)
        
        if len(feats) > self.num_levels:
            refined_feats.extend(feats[self.num_levels:])
        
        return refined_feats
