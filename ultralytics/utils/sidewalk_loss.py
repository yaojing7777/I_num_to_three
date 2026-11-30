# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Sidewalk detection losses: NWD box regression and EMASlide classification weighting.

Enable them on any DetectionModel with::

    from ultralytics.utils.sidewalk_loss import enable_sidewalk_loss
    enable_sidewalk_loss(model.model, use_nwd=True, use_slide=True)

Note: `_SidewalkDetectionLoss.get_assigned_targets_and_loss` mirrors
`v8DetectionLoss` of ultralytics 8.4.220; re-check it after upgrading the package.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .loss import BboxLoss, v8DetectionLoss
from .metrics import bbox_iou
from .tal import bbox2dist, make_anchors

__all__ = ("nwd_similarity", "slide_weight", "BboxLossNWD", "SidewalkDetectionLoss", "enable_sidewalk_loss")


def nwd_similarity(box1: torch.Tensor, box2: torch.Tensor, c: float | torch.Tensor = 12.7) -> torch.Tensor:
    """Normalized Wasserstein similarity of two xyxy boxes in (0, 1]; 1 is identical."""
    cx1, cy1 = (box1[..., 0] + box1[..., 2]) / 2, (box1[..., 1] + box1[..., 3]) / 2
    cx2, cy2 = (box2[..., 0] + box2[..., 2]) / 2, (box2[..., 1] + box2[..., 3]) / 2
    w1, h1 = box1[..., 2] - box1[..., 0], box1[..., 3] - box1[..., 1]
    w2, h2 = box2[..., 2] - box2[..., 0], box2[..., 3] - box2[..., 1]
    d2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4
    return torch.exp(-torch.sqrt(d2.clamp(min=1e-7)) / c)


def slide_weight(x: torch.Tensor, mu: float) -> torch.Tensor:
    """Piecewise weight of the Slide loss (Eq. 10): highest near the decision boundary."""
    w = torch.ones_like(x)
    mid = (x > mu - 0.1) & (x < mu)
    w[mid] = math.exp(1 - mu)
    hi = x >= mu
    w[hi] = torch.exp(1 - x[hi])
    return w


class BboxLossNWD(BboxLoss):
    """CIoU mixed with NWD; the DFL term is identical to upstream.

    The NWD normalization constant C adapts to the batch: it is the mean target edge length,
    so it does not depend on a fixed pixel scale.
    """

    def __init__(self, reg_max: int = 16, iou_ratio: float = 0.5):
        """Initialize with the CIoU/NWD mixing ratio."""
        super().__init__(reg_max)
        self.iou_ratio = iou_ratio

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        """Return (box loss, dfl loss)."""
        fg_mask = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_mask].sum(-1, keepdim=True)

        pb, tb = pred_bboxes[fg_mask], target_bboxes[fg_mask]
        iou = bbox_iou(pb, tb, xywh=False, CIoU=True)
        if pb.numel():
            scale = torch.cat([tb[:, 2:3] - tb[:, 0:1], tb[:, 3:4] - tb[:, 1:2]], 1).mean().clamp(min=1.0)
            nwd = nwd_similarity(pb, tb, c=scale)
        else:
            nwd = torch.zeros_like(iou)
        loss_iou = ((1.0 - (self.iou_ratio * iou + (1.0 - self.iou_ratio) * nwd)) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl


class SidewalkDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with optional NWD box regression and EMASlide classification weighting."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None,
                 use_nwd: bool = False, nwd_ratio: float = 0.5, use_slide: bool = True,
                 mu0: float = 0.5, mu_momentum: float = 0.9):
        """Initialize the loss; mu tracks the running mean IoU used by the Slide weight."""
        super().__init__(model, tal_topk, tal_topk2)
        self.use_nwd = use_nwd
        self.use_slide = use_slide
        self.mu = mu0
        self.mu_m = mu_momentum
        if use_nwd:
            self.bbox_loss = BboxLossNWD(self.reg_max, iou_ratio=nwd_ratio).to(self.device)

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        """Compute box/cls/dfl losses with the sidewalk weighting applied to the classification term."""
        loss = torch.zeros(3, device=self.device)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt, **assign_kwargs,
        )
        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce = self.bce(pred_scores, target_scores.to(dtype))
        if self.use_slide:
            with torch.no_grad():
                fgm = fg_mask.bool()
                if fgm.any():
                    s = stride_tensor.expand(-1, pred_bboxes.shape[1], -1)[fgm]
                    iou = bbox_iou(pred_bboxes[fgm] * s, target_bboxes[fgm], xywh=False, CIoU=False).clamp(0, 1)
                    self.mu = self.mu_m * self.mu + (1 - self.mu_m) * float(iou.mean())
                    w = torch.ones_like(bce[..., 0])
                    w[fgm] = slide_weight(iou.detach(), self.mu)
                    bce = bce * w.unsqueeze(-1)
        if self.class_weights is not None:
            bce = bce * self.class_weights
        loss[1] = bce.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
            target_scores, target_scores_sum, fg_mask, imgsz, stride_tensor,
        )
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


def enable_sidewalk_loss(det_model, use_nwd: bool = False, use_slide: bool = True, nwd_ratio: float = 0.5):
    """Bind SidewalkDetectionLoss as the criterion of a DetectionModel (in place)."""

    def _init_criterion(self):
        return SidewalkDetectionLoss(self, use_nwd=use_nwd, use_slide=use_slide, nwd_ratio=nwd_ratio)

    det_model.init_criterion = _init_criterion.__get__(det_model, type(det_model))
    return det_model
