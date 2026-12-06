"""
Classical Lucas-Kanade (KLT) pyramidal point tracking, evaluated against
exact (noiseless) ground-truth 2D projections of the synthetic landmarks.

This is the "3D tracking" leg of the benchmark: given points initialized at
frame 0, track them forward through the whole sequence and measure how
tracking error and survival rate degrade over time -- directly analogous to
point-tracking benchmarks like TAP-Vid (endpoint error + "percent within
delta pixels" accuracy curves).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..synth.dataset import SyntheticSequence


@dataclass
class TrackingResult:
    tracked_uv: np.ndarray     # (F, M, 2) KLT-tracked pixel positions
    klt_status: np.ndarray     # (F, M) bool, OpenCV's own tracking-success flag
    gt_uv: np.ndarray          # (F, M, 2) true noiseless projected landmark positions
    gt_visible: np.ndarray     # (F, M) bool, True while the landmark is truly in view
    endpoint_error: np.ndarray  # (F, M) pixel L2 error where gt_visible & klt_status


def _to_gray_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def track_landmarks(seq: SyntheticSequence) -> TrackingResult:
    F_ = seq.traj.n_frames
    M = seq.landmark_xyz.shape[0]

    grays = [cv2.cvtColor(_to_gray_u8(seq.images[f]), cv2.COLOR_RGB2GRAY) for f in range(F_)]

    gt_uv = np.zeros((F_, M, 2), dtype=np.float32)
    gt_visible = np.zeros((F_, M), dtype=bool)
    for f in range(F_):
        uv, _, valid = seq.traj.project(f, seq.landmark_xyz)
        gt_uv[f] = uv
        gt_visible[f] = valid

    init_valid = gt_visible[0]
    pts = gt_uv[0][init_valid].reshape(-1, 1, 2).astype(np.float32)
    active_idx = np.where(init_valid)[0]  # maps row in `pts` -> landmark index

    tracked_uv = np.full((F_, M, 2), np.nan, dtype=np.float32)
    klt_status = np.zeros((F_, M), dtype=bool)
    tracked_uv[0][active_idx] = pts.reshape(-1, 2)
    klt_status[0][active_idx] = True

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    prev_gray = grays[0]
    cur_pts = pts
    cur_idx = active_idx
    for f in range(1, F_):
        if cur_pts.shape[0] == 0:
            break
        next_pts, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, grays[f], cur_pts, None, **lk_params)
        status = status.reshape(-1).astype(bool)
        tracked_uv[f][cur_idx] = next_pts.reshape(-1, 2)
        klt_status[f][cur_idx] = status

        # Drop points OpenCV itself reports as lost; keep the rest for next hop.
        keep = status
        cur_pts = next_pts[keep].reshape(-1, 1, 2)
        cur_idx = cur_idx[keep]
        prev_gray = grays[f]

    diff = tracked_uv - gt_uv
    endpoint_error = np.linalg.norm(diff, axis=-1)
    endpoint_error = np.where(gt_visible & klt_status, endpoint_error, np.nan)

    return TrackingResult(
        tracked_uv=tracked_uv,
        klt_status=klt_status,
        gt_uv=gt_uv,
        gt_visible=gt_visible,
        endpoint_error=endpoint_error,
    )


def summarize_tracking(result: TrackingResult, thresholds_px=(1.0, 2.0, 4.0)):
    """Per-frame-offset-from-init summary: mean endpoint error, survival rate,
    and delta-accuracy curves, matching common point-tracking benchmark
    reporting conventions."""
    F_, M = result.endpoint_error.shape
    n_init = int(result.gt_visible[0].sum())

    rows = []
    for f in range(F_):
        err_f = result.endpoint_error[f]
        valid = ~np.isnan(err_f)
        survived = int(result.klt_status[f].sum())
        row = {
            "frame": f,
            "n_valid": int(valid.sum()),
            "survival_rate": survived / max(n_init, 1),
            "mean_epe_px": float(np.nanmean(err_f)) if valid.any() else float("nan"),
            "median_epe_px": float(np.nanmedian(err_f)) if valid.any() else float("nan"),
        }
        for th in thresholds_px:
            row[f"pct_within_{th:g}px"] = float(np.mean(err_f[valid] < th)) if valid.any() else float("nan")
        rows.append(row)
    return rows
