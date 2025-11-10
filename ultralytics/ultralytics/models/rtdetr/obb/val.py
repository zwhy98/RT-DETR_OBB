import torch

from ultralytics.models.yolo.obb.val import OBBValidator


class RTDETROBBValidator(OBBValidator):
    """
    RT-DETR OBB Validator for rotated object detection validation.

    This validator extends OBBValidator to handle RT-DETR specific output format where
    angle information is embedded in the main prediction tensor rather than as a separate 'extra' field.

    Attributes:
        args (dict): Configuration arguments for the validator.
        metrics (OBBMetrics): Metrics object for evaluating OBB model performance.
        is_dota (bool): Flag indicating whether the validation dataset is in DOTA format.

    Methods:
        postprocess: Process RT-DETR OBB predictions with angle information.

    Examples:
        >>> from ultralytics.models.rtdetr.obb import RTDETROBBValidator
        >>> args = dict(model="rtdetr-l-obb.pt", data="dota8.yaml")
        >>> validator = RTDETROBBValidator(args=args)
        >>> validator()
    """

    def postprocess(
        self, preds: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        """
        Apply Non-maximum suppression to RT-DETR OBB prediction outputs.

        This method processes RT-DETR OBB model predictions which have shape (batch, num_queries, 5+nc)
        where the first 5 dimensions are [x, y, w, h, angle] and remaining are class scores.

        Args:
            preds (torch.Tensor | list | tuple): Raw predictions from RT-DETR OBB model.
                If tensor, shape should be (batch_size, num_queries, 5 + num_classes)
                where 5 = [x, y, w, h, angle] in normalized coordinates.

        Returns:
            (list[dict[str, torch.Tensor]]): List of dictionaries for each image, each containing:
                - 'bboxes': Tensor of shape (N, 5) with [x, y, w, h, angle] in pixel coordinates
                - 'conf': Tensor of shape (N,) with confidence scores
                - 'cls': Tensor of shape (N,) with class indices
        """
        if not isinstance(preds, (list, tuple)):  # list for PyTorch inference but list[0] Tensor for export
            preds = [preds, None]
        
        bboxes_angle, scores = preds[0].split((5, preds[0].shape[-1] - 5), dim=-1)
        
        # Get image shape from the last batch (stored during validation)
        if not hasattr(self, '_imgsz'):
            self._imgsz = (640, 640)
        
        img_shape = self._imgsz if isinstance(self._imgsz, tuple) else (640, 640)

        outputs: list[dict[str, torch.Tensor]] = []
        allowed_classes = None
        if self.args.classes is not None:
            allowed_classes = torch.as_tensor(self.args.classes, device=bboxes_angle.device)

        for i in range(bboxes_angle.shape[0]):
            bbox_angle = bboxes_angle[i]
            score = scores[i]

            conf, cls = score.max(-1)
            keep = conf > self.args.conf
            if allowed_classes is not None:
                keep &= (cls.unsqueeze(-1) == allowed_classes).any(-1)

            if keep.any():
                selected = bbox_angle[keep]
                
                # Get ratio and pad for this batch
                if hasattr(self, '_ratio_pad') and isinstance(self._ratio_pad, (list, tuple)) and i < len(self._ratio_pad):
                    ratio, pad = self._ratio_pad[i]
                else:
                    # Default: no scaling
                    ratio = 1.0
                    pad = (0, 0)
                
                # Parse ratio
                if isinstance(ratio, torch.Tensor):
                    ratio = ratio.squeeze()
                    if ratio.numel() == 2:
                        gain_y, gain_x = ratio[0].item(), ratio[1].item()
                    else:
                        gain_y = gain_x = ratio.item()
                elif isinstance(ratio, (tuple, list)):
                    if len(ratio) == 2:
                        gain_y, gain_x = ratio[0], ratio[1]
                    else:
                        gain_y = gain_x = ratio[0] if isinstance(ratio, (tuple, list)) else ratio
                else:
                    gain_y = gain_x = float(ratio)

                # Parse pad
                if isinstance(pad, torch.Tensor):
                    pad = pad.squeeze()
                    if pad.numel() == 2:
                        pad_w, pad_h = pad[0].item(), pad[1].item()
                    else:
                        pad_w = pad_h = pad.item()
                elif isinstance(pad, (tuple, list)):
                    if len(pad) == 2:
                        pad_w, pad_h = float(pad[0]), float(pad[1])
                    else:
                        pad_w = pad_h = float(pad[0]) if pad else 0.0
                else:
                    pad_w = pad_h = float(pad)

                cx = selected[:, 0] * img_shape[1]
                cy = selected[:, 1] * img_shape[0]
                w = selected[:, 2] * img_shape[1]
                h = selected[:, 3] * img_shape[0]

                cx = (cx - pad_w) / gain_x
                cy = (cy - pad_h) / gain_y
                w = w / gain_x
                h = h / gain_y

                scaled_xywh = torch.stack([cx, cy, w, h], dim=-1)
                obb = torch.cat([scaled_xywh, selected[:, 4:5]], dim=-1)
                assert obb.shape[-1] == 5, f"Unexpected OBB shape {obb.shape}"

                conf_sel = conf[keep]
                cls_sel = cls[keep].long()
                pred = {
                    "bboxes": obb,
                    "conf": conf_sel,
                    "cls": cls_sel,
                }
            else:
                pred = {
                    "bboxes": bbox_angle.new_zeros((0, 5)),
                    "conf": bbox_angle.new_zeros((0,)),
                    "cls": bbox_angle.new_zeros((0,)),
                }

            outputs.append(pred)

        return outputs

    def __call__(self, trainer=None, model=None, *args, **kwargs):
        """
        Override __call__ to capture batch information before postprocess.
        """
        # Store the custom postprocess method
        custom_postprocess = self.postprocess
        
        # Create a wrapper that captures batch info
        def postprocess_wrapper(preds):
            # Capture batch info from self._batch if available
            if hasattr(self, '_batch'):
                self._imgsz = self._batch["img"].shape[2:]
                self._ratio_pad = self._batch.get("ratio_pad", [(1.0, (0, 0))] * preds[0].shape[0])
            # Call OUR postprocess (the one defined above in this class)
            return custom_postprocess(preds)
        
        # Replace postprocess with wrapper
        self.postprocess = postprocess_wrapper
        
        try:
            # Call the parent __call__
            result = super().__call__(trainer, model, *args, **kwargs)
        finally:
            # Restore original postprocess
            self.postprocess = custom_postprocess
        
        return result
