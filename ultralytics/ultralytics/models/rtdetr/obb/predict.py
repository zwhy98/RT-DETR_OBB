import torch

from ultralytics.data.augment import LetterBox
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import ops


class RTDETROBBPredictor(BasePredictor):
    """
    RT-DETR OBB (Oriented Bounding Box) Predictor extending the BasePredictor class.

    This predictor handles oriented bounding box detection using RT-DETR architecture,
    processing model outputs with angle information for rotated object detection.

    Attributes:
        imgsz (int): Image size for inference (must be square and scale-filled).
        args (dict): Argument overrides for the predictor.
        model (torch.nn.Module): The loaded RT-DETR OBB model.
        batch (list): Current batch of processed inputs.

    Methods:
        postprocess: Postprocess raw model predictions to generate OBB results.
        pre_transform: Pre-transform input images before feeding them into the model.

    Examples:
        >>> from ultralytics.models.rtdetr.obb import RTDETROBBPredictor
        >>> args = dict(model="rtdetr-l-obb.pt", source="image.jpg")
        >>> predictor = RTDETROBBPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def postprocess(self, preds, img, orig_imgs):
        """
        Postprocess RT-DETR OBB predictions to generate oriented bounding boxes.

        The method extracts bounding boxes, angles, and scores from model output, applies
        confidence filtering, and scales boxes to original image dimensions.

        Args:
            preds (list | tuple): List of [predictions, extra] from the model.
                predictions shape: [batch, 300, 5+nc] where 5 = [x, y, w, h, angle]
            img (torch.Tensor): Processed input images with shape (N, 3, H, W).
            orig_imgs (list | torch.Tensor): Original, unprocessed images.

        Returns:
            results (list[Results]): A list of Results objects containing oriented bounding boxes,
                confidence scores, and class labels.
        """
        if not isinstance(preds, (list, tuple)):  # list for PyTorch inference but list[0] Tensor for export
            preds = [preds, None]

        nd = preds[0].shape[-1]  # number of dimensions (5 + nc)
        # Split into [x, y, w, h, angle] and [class_scores]
        bboxes_with_angle = preds[0][..., :5]  # [batch, 300, 5]
        scores = preds[0][..., 5:]  # [batch, 300, nc]

        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        allowed_classes = None
        if self.args.classes is not None:
            allowed_classes = torch.as_tensor(self.args.classes, device=scores.device)

        for bbox_angle, score, orig_img, img_path in zip(bboxes_with_angle, scores, orig_imgs, self.batch[0]):
            # bbox_angle: [300, 5] = [x, y, w, h, angle]
            # score: [300, nc]

            bbox = bbox_angle[:, :4]  # [300, 4] = [x, y, w, h]
            angle = bbox_angle[:, 4:5]  # [300, 1]

            max_score, cls = score.max(-1)  # [300]
            keep = max_score > self.args.conf  # [300]

            if allowed_classes is not None:
                keep &= (cls.unsqueeze(-1) == allowed_classes).any(-1)

            pred = torch.cat([bbox, angle, max_score.unsqueeze(-1), cls.to(bbox.dtype).unsqueeze(-1)], dim=-1)[keep]
            if pred.numel():
                order = pred[:, 5].argsort(descending=True)
                pred = pred[order][: self.args.max_det]
                scaled_xywh = ops.scale_boxes(img.shape[2:], pred[:, :4].clone(), orig_img.shape, xywh=True)
                rboxes = torch.cat([scaled_xywh, pred[:, 4:5]], dim=-1)
                obb = torch.cat([rboxes, pred[:, 5:]], dim=-1)
            else:
                obb = pred.new_zeros((0, 7))

            results.append(Results(orig_img, path=img_path, names=self.model.names, obb=obb))

        return results

    def pre_transform(self, im):
        """
        Pre-transform input images before feeding them into the model for inference.

        The input images are letterboxed to ensure a square aspect ratio and scale-filled.
        The size must be square (640) and scale_filled.

        Args:
            im (list[np.ndarray] | torch.Tensor): Input images of shape (N, 3, H, W) for tensor,
                [(H, W, 3) x N] for list.

        Returns:
            (list): List of pre-transformed images ready for model inference.
        """
        letterbox = LetterBox(self.imgsz, auto=False, scale_fill=True)
        return [letterbox(image=x) for x in im]
