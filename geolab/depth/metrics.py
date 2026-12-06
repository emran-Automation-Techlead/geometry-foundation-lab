"""
Standard monocular depth evaluation metrics (the same set used in the KITTI
Eigen-split protocol from Zhou et al. / Godard et al.), including the
conventional *median scaling* step: self-supervised monocular depth is only
determined up to an unknown global scale (translation magnitude is never
observed), so by convention predictions are rescaled per-frame to match the
median of the ground-truth depth before computing error, isolating the
metrics to the network's *shape* reconstruction quality rather than an
arbitrary learned scale.
"""
from __future__ import annotations

import numpy as np


def median_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ratio = np.median(gt[mask]) / np.median(pred[mask])
    return pred * ratio


def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, use_median_scaling: bool = True):
    pred = pred.copy()
    if use_median_scaling and mask.sum() > 0:
        pred = median_scale(pred, gt, mask)

    pred = pred[mask]
    gt = gt[mask]
    pred = np.clip(pred, 1e-3, None)

    thresh = np.maximum(gt / pred, pred / gt)
    delta1 = float(np.mean(thresh < 1.25))
    delta2 = float(np.mean(thresh < 1.25**2))
    delta3 = float(np.mean(thresh < 1.25**3))

    abs_rel = float(np.mean(np.abs(gt - pred) / gt))
    sq_rel = float(np.mean(((gt - pred) ** 2) / gt))
    rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))
    rmse_log = float(np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2)))

    return {
        "AbsRel": abs_rel,
        "SqRel": sq_rel,
        "RMSE": rmse,
        "RMSElog": rmse_log,
        "delta<1.25": delta1,
        "delta<1.25^2": delta2,
        "delta<1.25^3": delta3,
    }
