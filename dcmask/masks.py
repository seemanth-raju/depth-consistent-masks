"""Depth-consistent object masks (DC-Mask).

Box-weighted depth losses up-weight every pixel inside a 2D object box, but a box also contains background and
occluding objects. DC-Mask keeps the extra weight only on box pixels whose ground-truth depth is consistent with the
box's median depth. It uses only the boxes and depth ground truth already needed for training.

Typical use inside a data loader or training step:

    w = weight_map(depth_gt, boxes, alpha=5.0, band="mad")          # (H, W) float weights
    loss = weighted_l1(pred, depth_gt, w, valid=(depth_gt > 0))      # normalised weighted L1

This file reproduces the masks used in the paper's experiments (see experiments/train_da_kitti.py and
experiments/train_da_vk.py); it is a standalone, documented version for reuse.
"""
from typing import Iterable, Optional

import torch

__all__ = ["band_width", "object_mask", "weight_map", "weighted_l1"]


def band_width(d: torch.Tensor, median: float, band: str = "mad", k: float = 2.5,
               tau: float = 0.15, d_min: float = 1.5) -> float:
    """Half-width of the depth-consistency band for one box.

    d:      1-D tensor of the box's valid ground-truth depths (metres).
    band:   "mad"   -> k * 1.4826 * median(|d - median|)  (default, no metric parameters)
            "fixed" -> max(d_min, tau * median)            (relative tolerance with an absolute floor)
    """
    if band == "mad":
        return k * (1.4826 * float((d - median).abs().median()) + 1e-6)
    if band == "fixed":
        return max(d_min, tau * median)
    raise ValueError(f"unknown band {band!r}; use 'mad' or 'fixed'")


def object_mask(depth: torch.Tensor, boxes: Iterable, band: str = "mad", min_points: int = 4,
                **band_kw) -> torch.Tensor:
    """Boolean (H, W) map of depth-consistent object pixels.

    depth:  (H, W) ground-truth depth, 0 where invalid (e.g. no LiDAR return).
    boxes:  iterable of (x1, y1, x2, y2) in pixel coordinates of `depth`.
    band:   "mad" (default), "fixed", or "box" (every box pixel, i.e. plain box weighting).

    For each box, pixels with valid depth within the band around the box's median depth are object pixels. A pixel
    counts if it is consistent with any box, so an occluder inside another object's box is kept through its own box.
    Boxes with fewer than `min_points` valid pixels contribute nothing (except with band="box").
    """
    H, W = depth.shape
    om = torch.zeros(H, W, dtype=torch.bool, device=depth.device)
    for x1, y1, x2, y2 in boxes:
        ys, ye = max(int(y1), 0), min(int(y2) + 1, H)
        xs, xe = max(int(x1), 0), min(int(x2) + 1, W)
        if ye <= ys or xe <= xs:
            continue
        if band == "box":
            om[ys:ye, xs:xe] = True
            continue
        d = depth[ys:ye, xs:xe]
        v = d > 0
        if int(v.sum()) < min_points:
            continue
        med = float(d[v].median())
        eps = band_width(d[v], med, band, **band_kw)
        om[ys:ye, xs:xe] |= v & ((d - med).abs() <= eps)
    return om


def weight_map(depth: torch.Tensor, boxes: Iterable, alpha: float = 5.0, beta: float = 1.0,
               band: str = "mad", **kw) -> torch.Tensor:
    """Per-pixel loss weights: alpha on depth-consistent object pixels, beta on the remaining box pixels,
    1 elsewhere. beta = alpha reproduces box weighting exactly; beta = 1 is DC-Mask (paper default)."""
    boxes = list(boxes)
    om = object_mask(depth, boxes, band=band, **kw)
    w = torch.ones_like(depth, dtype=torch.float32)
    if beta != 1.0:
        inbox = object_mask(depth, boxes, band="box") & ~om
        w = w + (beta - 1.0) * inbox.float()
    return w + (alpha - 1.0) * om.float()


def weighted_l1(pred: torch.Tensor, gt: torch.Tensor, weights: torch.Tensor,
                valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Normalised weighted L1: sum(w * |pred - gt|) / sum(w) over valid pixels (any shape, broadcast-compatible)."""
    if valid is None:
        valid = gt > 0
    w = weights.expand_as(gt)[valid]
    return ((pred - gt).abs()[valid] * w).sum() / w.sum().clamp(min=1e-6)
