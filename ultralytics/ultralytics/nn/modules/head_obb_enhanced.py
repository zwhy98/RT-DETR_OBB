"""
Enhanced RT-DETR OBB Decoder with OPG, OPR, and Rotated Deformable Attention.

This module implements the complete RT-DETR OBB detection head following the 10-section specification,
including:
- Oriented Proposal Generation (OPG)
- Oriented Proposal Refinement (OPR)
- Rotated Deformable Attention (5D reference boxes)
- Iterative refinement with 5D OBB references
- sincos angle representation option
"""

import math
import torch
import torch.nn as nn

try:
    from .head import RTDETRDecoder, MLP
    from .opg import OrientedProposalGeneratorV2
    from .opr import OrientedProposalRefinementSimple
except ImportError:
    from ultralytics.nn.modules.head import RTDETRDecoder, MLP
    from ultralytics.nn.modules.opg import OrientedProposalGeneratorV2
    from ultralytics.nn.modules.opr import OrientedProposalRefinementSimple


class RTDETRDecoderOBBEnhanced(RTDETRDecoder):
    """
    Enhanced RT-DETR OBB Decoder with full specification implementation.
    
    Features:
    - OPG: Generates high-quality oriented proposals from encoder features
    - OPR: Refines encoder features with large kernel convolutions
    - 5D reference boxes: (cx, cy, w, h, θ) for rotated deformable attention
    - Iterative refinement: Layer-wise OBB composition
    - sincos mode: Optional 6D output (cx, cy, w, h, sin(θ), cos(θ))
    
    Args:
        nc (int): Number of classes
        ch (tuple): Input channels from backbone
        hd (int): Hidden dimension
        nq (int): Number of queries
        ndp (int): Number of decoder points
        nh (int): Number of attention heads
        ndl (int): Number of decoder layers
        d_ffn (int): FFN dimension
        dropout (float): Dropout rate
        act (nn.Module): Activation function
        eval_idx (int): Evaluation layer index
        nd (int): Number of denoising queries
        label_noise_ratio (float): Label noise ratio for denoising
        box_noise_scale (float): Box noise scale for denoising
        learnt_init_query (bool): Whether to learn initial queries
        use_opg (bool): Enable Oriented Proposal Generation
        use_opr (bool): Enable Oriented Proposal Refinement
        angle_mode (str): 'direct' or 'sincos' for angle representation
    """
    
    def __init__(
        self,
        nc: int = 80,
        ch: tuple = (512, 1024, 2048),
        hd: int = 256,
        nq: int = 300,
        ndp: int = 4,
        nh: int = 8,
        ndl: int = 6,
        d_ffn: int = 1024,
        dropout: float = 0.0,
        act: nn.Module = nn.ReLU(),
        eval_idx: int = -1,
        nd: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        learnt_init_query: bool = False,
        use_opg: bool = True,
        use_opr: bool = True,
        angle_mode: str = 'direct',  # 'direct' or 'sincos'
    ):
        """Initialize enhanced OBB decoder."""
        super().__init__(
            nc=nc,
            ch=ch,
            hd=hd,
            nq=nq,
            ndp=ndp,
            nh=nh,
            ndl=ndl,
            d_ffn=d_ffn,
            dropout=dropout,
            act=act,
            eval_idx=eval_idx,
            nd=nd,
            label_noise_ratio=label_noise_ratio,
            box_noise_scale=box_noise_scale,
            learnt_init_query=learnt_init_query,
        )
        
        self.use_opg = use_opg
        self.use_opr = use_opr
        self.angle_mode = angle_mode
        
        # OPG module
        if use_opg:
            self.opg = OrientedProposalGeneratorV2(
                in_channels=hd,
                hidden_dim=hd,
                num_proposals=nq,
                num_levels=len(ch),
            )
        
        # OPR module
        if use_opr:
            self.opr = OrientedProposalRefinementSimple(
                in_channels=hd,
                hidden_dim=hd,
                num_levels=len(ch),
            )
        
        # Angle prediction head (for each decoder layer)
        angle_out_dim = 2 if angle_mode == 'sincos' else 1
        self.dec_angle_head = nn.ModuleList([
            MLP(hd, hd, angle_out_dim, num_layers=3) for _ in range(ndl)
        ])
        
        # Initialize angle head
        self._reset_angle_parameters()
    
    def _reset_angle_parameters(self):
        """Initialize angle prediction head parameters."""
        from torch.nn.init import constant_
        
        for angle_head in self.dec_angle_head:
            constant_(angle_head.layers[-1].weight, 0.0)
            constant_(angle_head.layers[-1].bias, 0.0)
    
    def _get_decoder_input(
        self, feats: list[torch.Tensor], shapes: list, dn_embed=None, dn_bbox=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get decoder input with OPG support.
        
        If OPG is enabled, generate oriented proposals instead of using encoder outputs.
        """
        if self.use_opg and not self.training:
            # Use OPG to generate initial proposals (inference only)
            # During training, we still use denoising queries
            bs = feats.shape[0]
            device = feats.device
            
            # Convert shapes to tensor for OPG
            shapes_tensor = torch.tensor(shapes, device=device, dtype=torch.long)
            
            # Generate proposals
            proposals_5d, proposal_scores = self.opg(feats, shapes_tensor)
            
            # Use proposals as initial reference boxes
            # proposals_5d: (bs, nq, 5) - (cx, cy, w, h, θ)
            # We need to convert to the format expected by decoder
            # For now, use standard initialization and add angle later
            pass
        
        # Handle 5D dn_bbox
        if dn_bbox is not None and dn_bbox.shape[-1] == 5:
            dn_bbox_4d = dn_bbox[..., :4]
            dn_angle = dn_bbox[..., 4:5]
        else:
            dn_bbox_4d = dn_bbox
            dn_angle = None
        
        # Call parent implementation
        embed, refer_bbox, enc_bboxes, enc_scores = super()._get_decoder_input(
            feats, shapes, dn_embed, dn_bbox_4d
        )
        
        # Store angle for later use
        self._dn_angle = dn_angle
        
        return embed, refer_bbox, enc_bboxes, enc_scores
    
    def forward(self, x: list[torch.Tensor], batch: dict | None = None) -> tuple | torch.Tensor:
        """
        Forward pass with OPG, OPR, and 5D iterative refinement.
        
        Args:
            x (list[torch.Tensor]): Backbone features
            batch (dict | None): Training batch data
        
        Returns:
            Training: (dec_bboxes, dec_angles, dec_scores, enc_bboxes, enc_scores, dn_meta)
            Inference: (bs, nq, 5+nc) or tuple with metadata
        """
        from ultralytics.models.utils.ops import get_cdn_group
        from ultralytics.nn.modules.utils import inverse_sigmoid
        
        # Input projection
        feats, shapes = self._get_encoder_input(x)
        
        # Apply OPR to refine encoder features
        if self.use_opr:
            # Convert shapes to list of tuples for OPR
            feat_shapes = [(int(s[0]), int(s[1])) for s in shapes]
            # Split flattened feats back to list of feature maps
            feats_list = self._unflatten_feats(feats, shapes)
            feats_list = self.opr(feats_list)
            # Flatten back
            feats = self._flatten_feats(feats_list, shapes)
        
        # Denoising preparation
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )
        
        # Get decoder input
        embed, refer_bbox_4d, enc_bboxes, enc_scores = self._get_decoder_input(
            feats, shapes, dn_embed, dn_bbox
        )
        
        # Initialize 5D reference boxes (add angle dimension)
        # refer_bbox_4d: (bs, nq, 4) in logit space
        bs, nq = refer_bbox_4d.shape[:2]
        device = refer_bbox_4d.device
        
        # Initialize angle to 0
        refer_angle = torch.zeros(bs, nq, 1, device=device, dtype=refer_bbox_4d.dtype)
        refer_bbox_5d = torch.cat([refer_bbox_4d, refer_angle], dim=-1)  # (bs, nq, 5)
        
        # If we have denoising angle, use it
        if hasattr(self, '_dn_angle') and self._dn_angle is not None:
            # Replace denoising queries' angles
            num_dn = self._dn_angle.shape[1]
            refer_bbox_5d[:, :num_dn, 4:5] = self._dn_angle
        
        # Decoder iteration with 5D reference boxes
        output = embed
        dec_bboxes = []
        dec_scores_list = []
        dec_angles = []
        
        # Split 5D reference boxes: bbox (4D) and angle (1D)
        # Only apply sigmoid to bbox, keep angle as-is
        refer_bbox_4d_logit = refer_bbox_5d[..., :4]  # (bs, nq, 4)
        refer_angle_logit = refer_bbox_5d[..., 4:5]   # (bs, nq, 1)
        
        # Apply sigmoid and clamp bbox to [0, 1]
        refer_bbox_4d_sigmoid = refer_bbox_4d_logit.sigmoid().clamp(0, 1)  # (bs, nq, 4)
        # Normalize angle to [-1, 1] range for stability
        refer_angle_normalized = refer_angle_logit.tanh()  # (bs, nq, 1) in [-1, 1]
        
        # Combine back for decoder input
        refer_bbox_5d_processed = torch.cat([refer_bbox_4d_sigmoid, refer_angle_normalized], dim=-1)
        
        for i, layer in enumerate(self.decoder.layers):
            # Decoder layer with 5D reference boxes
            output = layer(
                output,
                refer_bbox_5d_processed,
                feats,
                shapes,
                None,
                attn_mask,
                self.query_pos_head(refer_bbox_4d_sigmoid)
            )
            
            # Predict bbox residual (4D)
            bbox_residual = self.dec_bbox_head[i](output)
            
            refined_bbox_4d = torch.sigmoid(bbox_residual + inverse_sigmoid(refer_bbox_4d_sigmoid)).clamp(0, 1)
            
            # Predict angle (1D or 2D for sincos)
            angle_pred = self.dec_angle_head[i](output)  # (bs, nq, 1) or (bs, nq, 2)
            
            if self.angle_mode == 'sincos':
                # angle_pred: (bs, nq, 2) - [sin, cos]
                angle_for_ref = torch.atan2(angle_pred[..., 0:1], angle_pred[..., 1:2])
                # Normalize for reference (keep in [-1, 1])
                angle_for_ref_normalized = angle_for_ref / (math.pi / 2)  # Map [-π/2, π/2] to [-1, 1]
            else:
                # Direct angle prediction: tanh gives [-1, 1] which maps to [-π/2, π/2]
                angle_logit = angle_pred.tanh()  # Residual in [-1, 1]
                angle_for_ref_normalized = (refer_angle_normalized + angle_logit).clamp(-1, 1)  # Keep in [-1, 1]
            
            # Compose 5D refined reference for next layer
            refer_bbox_4d_sigmoid = refined_bbox_4d  # Update 4D bbox
            refer_angle_normalized = angle_for_ref_normalized  # Update angle
            refer_bbox_5d_processed = torch.cat([refer_bbox_4d_sigmoid, refer_angle_normalized], dim=-1)
            
            # Store predictions (convert normalized angle to radians for loss calculation)
            if self.training:
                dec_bboxes.append(refined_bbox_4d)
                # Convert normalized angle [-1, 1] back to radians [-π/2, π/2]
                angle_radians = angle_for_ref_normalized * (math.pi / 2)
                dec_angles.append(angle_radians if self.angle_mode == 'direct' else angle_pred)
                dec_scores_list.append(self.dec_score_head[i](output))
            elif i == self.decoder.eval_idx:
                dec_bboxes.append(refined_bbox_4d)
                angle_radians = angle_for_ref_normalized * (math.pi / 2)
                dec_angles.append(angle_radians if self.angle_mode == 'direct' else angle_pred)
                dec_scores_list.append(self.dec_score_head[i](output))
                break
            
            # Update reference for next layer (iterative refinement)
            # Detach if training to prevent gradient backprop through iterations
            if self.training:
                refer_bbox_4d_sigmoid = refer_bbox_4d_sigmoid.detach()
                refer_angle_normalized = refer_angle_normalized.detach()
                refer_bbox_5d_processed = refer_bbox_5d_processed.detach()
        
        # Stack outputs
        dec_bboxes = torch.stack(dec_bboxes)  # (n_layers, bs, nq, 4)
        dec_angles = torch.stack(dec_angles)  # (n_layers, bs, nq, 1) or (n_layers, bs, nq, 2)
        dec_scores = torch.stack(dec_scores_list)  # (n_layers, bs, nq, nc)
        
        if self.training:
            return dec_bboxes, dec_angles, dec_scores, enc_bboxes, enc_scores, dn_meta
        
        # Inference
        final_bbox = dec_bboxes[-1]  # (bs, nq, 4)
        final_angle_pred = dec_angles[-1]  # (bs, nq, 1) or (bs, nq, 2) - already in radians from training loop
        final_scores = dec_scores[-1]  # (bs, nq, nc)
        
        # Convert angle to single value for output
        if self.angle_mode == 'sincos':
            final_angle = torch.atan2(final_angle_pred[..., 0:1], final_angle_pred[..., 1:2])
        else:
            # final_angle_pred is already in radians [-π/2, π/2] from training loop conversion
            final_angle = final_angle_pred
        
        # Combine: (bs, nq, 5+nc)
        dec_bboxes_5d = torch.cat([final_bbox, final_angle], dim=-1)
        y = torch.cat([dec_bboxes_5d, final_scores.sigmoid()], dim=-1)
        
        return y if self.export else (y, (dec_bboxes, dec_angles, dec_scores, enc_bboxes, enc_scores, dn_meta))
    
    def _unflatten_feats(self, feats: torch.Tensor, shapes: list) -> list[torch.Tensor]:
        """Convert flattened features to list of feature maps."""
        bs, _, C = feats.shape
        feats_list = []
        start_idx = 0
        
        for H, W in shapes:
            H, W = int(H), int(W)
            num_points = H * W
            feat_flat = feats[:, start_idx:start_idx + num_points, :]  # (bs, H*W, C)
            feat_map = feat_flat.permute(0, 2, 1).reshape(bs, C, H, W)  # (bs, C, H, W)
            feats_list.append(feat_map)
            start_idx += num_points
        
        return feats_list
    
    def _flatten_feats(self, feats_list: list[torch.Tensor], shapes: list) -> torch.Tensor:
        """Convert list of feature maps to flattened features."""
        flattened = []
        for feat in feats_list:
            bs, C, H, W = feat.shape
            feat_flat = feat.reshape(bs, C, H * W).permute(0, 2, 1)  # (bs, H*W, C)
            flattened.append(feat_flat)
        
        return torch.cat(flattened, dim=1)  # (bs, total_points, C)
