"""
Oriented Proposal Generation (OPG) module for RT-DETR OBB.

This module generates high-quality oriented bounding box proposals from encoder features.
Implements the OPG mechanism described in the RT-DETR OBB specification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_


class OrientedProposalGenerator(nn.Module):
    """
    Oriented Proposal Generation (OPG) module.
    
    Generates initial oriented bounding box proposals from encoder feature maps,
    predicting residuals (Δx, Δy, Δw, Δh, Δθ) for each feature point and selecting
    top-k proposals based on confidence scores.
    
    Args:
        in_channels (int): Input feature channels
        hidden_dim (int): Hidden dimension for MLP
        num_proposals (int): Number of proposals to generate (e.g., 300)
        num_levels (int): Number of feature pyramid levels
        base_scale (float): Base scale for initial proposal size
    
    Examples:
        >>> opg = OrientedProposalGenerator(256, 256, 300, num_levels=3)
        >>> encoder_feats = [torch.randn(2, 256, 64, 64), torch.randn(2, 256, 32, 32)]
        >>> proposals, scores = opg(encoder_feats)
        >>> proposals.shape
        torch.Size([2, 300, 5])  # (bs, num_proposals, 5) - (cx, cy, w, h, θ)
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        num_proposals: int = 300,
        num_levels: int = 3,
        base_scale: float = 0.1,
    ):
        super().__init__()
        self.num_proposals = num_proposals
        self.num_levels = num_levels
        self.base_scale = base_scale
        
        # Residual prediction network (shared across all levels)
        # Predicts (Δx, Δy, Δw, Δh, Δθ) for each feature point
        self.residual_predictor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 5, 1),  # 5 residual parameters
        )
        
        # Confidence score predictor
        self.score_predictor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, 1),  # 1 confidence score
        )
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters with small values."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0.0)
        
        # Initialize last layer of residual predictor with small values
        constant_(self.residual_predictor[-1].weight, 0.0)
        constant_(self.residual_predictor[-1].bias, 0.0)
    
    def forward(self, encoder_feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate oriented proposals from encoder features.
        
        Args:
            encoder_feats: List of feature maps from different levels
                Each tensor has shape (bs, C, H, W)
        
        Returns:
            proposals: Top-k proposals with shape (bs, num_proposals, 5)
                Format: (cx, cy, w, h, θ) in normalized coordinates [0, 1]
            scores: Confidence scores with shape (bs, num_proposals)
        """
        bs = encoder_feats[0].shape[0]
        device = encoder_feats[0].device
        dtype = encoder_feats[0].dtype
        
        all_proposals = []
        all_scores = []
        
        # Process each feature level
        for level_idx, feat in enumerate(encoder_feats[:self.num_levels]):
            _, _, H, W = feat.shape
            
            # Predict residuals: (bs, 5, H, W)
            residuals = self.residual_predictor(feat)
            delta_x = residuals[:, 0]  # (bs, H, W)
            delta_y = residuals[:, 1]
            delta_w = residuals[:, 2]
            delta_h = residuals[:, 3]
            delta_theta = residuals[:, 4]
            
            # Predict confidence scores: (bs, 1, H, W)
            scores = self.score_predictor(feat).squeeze(1)  # (bs, H, W)
            
            # Generate initial proposals for this level
            # Grid coordinates in normalized space [0, 1]
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, 1, H, device=device, dtype=dtype),
                torch.linspace(0, 1, W, device=device, dtype=dtype),
                indexing='ij'
            )
            
            # Initial proposal parameters
            # p_i = (p_ix, p_iy, 2^(l-1)*s, 2^(l-1)*s, 0)
            scale = (2 ** level_idx) * self.base_scale
            p_ix = grid_x  # (H, W)
            p_iy = grid_y  # (H, W)
            p_iw = torch.full_like(grid_x, scale)
            p_ih = torch.full_like(grid_y, scale)
            p_itheta = torch.zeros_like(grid_x)
            
            # Apply residuals
            # x = σ(σ⁻¹(p_ix) + Δx)
            # Using tanh for smooth transformation
            cx = torch.sigmoid(torch.logit(p_ix.clamp(0.01, 0.99)) + delta_x)
            cy = torch.sigmoid(torch.logit(p_iy.clamp(0.01, 0.99)) + delta_y)
            
            # w = p_iw * exp(Δw), h = p_ih * exp(Δh)
            w = p_iw * torch.exp(delta_w.clamp(-2, 2))  # Clamp for stability
            h = p_ih * torch.exp(delta_h.clamp(-2, 2))
            
            # θ = p_iθ + Δθ, map to [-π/4, π/4] using tanh
            theta = torch.tanh(delta_theta) * (torch.pi / 4)
            
            # Reshape to (bs, H*W, 5)
            cx = cx.reshape(bs, -1)
            cy = cy.reshape(bs, -1)
            w = w.reshape(bs, -1)
            h = h.reshape(bs, -1)
            theta = theta.reshape(bs, -1)
            scores_flat = scores.reshape(bs, -1)
            
            proposals = torch.stack([cx, cy, w, h, theta], dim=-1)  # (bs, H*W, 5)
            
            all_proposals.append(proposals)
            all_scores.append(scores_flat)
        
        # Concatenate proposals from all levels
        all_proposals = torch.cat(all_proposals, dim=1)  # (bs, total_points, 5)
        all_scores = torch.cat(all_scores, dim=1)  # (bs, total_points)
        
        # Apply sigmoid to scores
        all_scores = torch.sigmoid(all_scores)
        
        # Select top-k proposals
        if all_proposals.shape[1] > self.num_proposals:
            # Get top-k indices
            topk_scores, topk_idx = torch.topk(
                all_scores, self.num_proposals, dim=1
            )  # (bs, num_proposals)
            
            # Gather top-k proposals
            topk_proposals = torch.gather(
                all_proposals,
                dim=1,
                index=topk_idx.unsqueeze(-1).expand(-1, -1, 5)
            )  # (bs, num_proposals, 5)
        else:
            topk_proposals = all_proposals
            topk_scores = all_scores
        
        return topk_proposals, topk_scores


class OrientedProposalGeneratorV2(nn.Module):
    """
    Alternative OPG implementation using MLP instead of Conv.
    
    This version processes flattened feature points with MLPs,
    similar to the original DETR encoder output handling.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        hidden_dim: int = 256,
        num_proposals: int = 300,
        num_levels: int = 3,
        base_scale: float = 0.1,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_proposals = num_proposals
        self.num_levels = num_levels
        self.base_scale = base_scale
        
        # MLP for residual prediction
        layers = []
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_channels if i == 0 else hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            ])
        layers.append(nn.Linear(hidden_dim, 5))
        self.residual_mlp = nn.Sequential(*layers)
        
        # MLP for score prediction
        score_layers = []
        for i in range(num_layers - 1):
            score_layers.extend([
                nn.Linear(in_channels if i == 0 else hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            ])
        score_layers.append(nn.Linear(hidden_dim, 1))
        self.score_mlp = nn.Sequential(*score_layers)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    constant_(m.bias, 0.0)
        
        # Small initialization for last layers
        constant_(self.residual_mlp[-1].weight, 0.0)
        constant_(self.residual_mlp[-1].bias, 0.0)
        constant_(self.score_mlp[-1].weight, 0.0)
        constant_(self.score_mlp[-1].bias, 0.0)
    
    def forward(
        self, 
        encoder_memory: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate proposals from flattened encoder memory.
        
        Args:
            encoder_memory: Flattened encoder output (bs, L, C)
                where L = sum(H_i * W_i) across all levels
            spatial_shapes: Shape of each level (num_levels, 2) as (H, W)
        
        Returns:
            proposals: (bs, num_proposals, 5)
            scores: (bs, num_proposals)
        """
        bs, L, C = encoder_memory.shape
        device = encoder_memory.device
        dtype = encoder_memory.dtype
        
        # Predict residuals and scores
        residuals = self.residual_mlp(encoder_memory)  # (bs, L, 5)
        scores = self.score_mlp(encoder_memory).squeeze(-1)  # (bs, L)
        scores = torch.sigmoid(scores)
        
        # Generate initial proposal positions
        proposals_list = []
        start_idx = 0
        
        for level_idx in range(min(self.num_levels, spatial_shapes.shape[0])):
            H, W = spatial_shapes[level_idx].tolist()
            num_points = H * W
            
            # Get residuals for this level
            level_residuals = residuals[:, start_idx:start_idx+num_points]  # (bs, H*W, 5)
            
            # Generate grid
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, 1, H, device=device, dtype=dtype),
                torch.linspace(0, 1, W, device=device, dtype=dtype),
                indexing='ij'
            )
            grid_x = grid_x.reshape(-1).unsqueeze(0).expand(bs, -1)  # (bs, H*W)
            grid_y = grid_y.reshape(-1).unsqueeze(0).expand(bs, -1)  # (bs, H*W)
            
            # Initial proposals
            scale = (2 ** level_idx) * self.base_scale
            
            # Apply residuals (same logic as V1)
            delta_x, delta_y, delta_w, delta_h, delta_theta = level_residuals.unbind(-1)
            
            cx = torch.sigmoid(torch.logit(grid_x.clamp(0.01, 0.99)) + delta_x)
            cy = torch.sigmoid(torch.logit(grid_y.clamp(0.01, 0.99)) + delta_y)
            w = scale * torch.exp(delta_w.clamp(-2, 2))
            h = scale * torch.exp(delta_h.clamp(-2, 2))
            theta = torch.tanh(delta_theta) * (torch.pi / 4)
            
            level_proposals = torch.stack([cx, cy, w, h, theta], dim=-1)
            proposals_list.append(level_proposals)
            
            start_idx += num_points
        
        # Concatenate all proposals
        all_proposals = torch.cat(proposals_list, dim=1)  # (bs, L, 5)
        
        # Select top-k
        if L > self.num_proposals:
            topk_scores, topk_idx = torch.topk(scores, self.num_proposals, dim=1)
            topk_proposals = torch.gather(
                all_proposals,
                dim=1,
                index=topk_idx.unsqueeze(-1).expand(-1, -1, 5)
            )
        else:
            topk_proposals = all_proposals
            topk_scores = scores
        
        return topk_proposals, topk_scores
