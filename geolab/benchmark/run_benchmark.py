"""
Scaling / ablation studies tying the SfM, depth, and tracking modules
together -- the "plan experiments and scaling studies to understand what
really drives performance" piece of the pipeline.

Produces:
  - sfm_keyframe_ablation: ATE/RPE/landmark-error vs. keyframe parallax
    threshold (the small-baseline-degeneracy vs. drift trade-off).
  - sfm_noise_sensitivity: the same metrics vs. keypoint localization noise.
  - depth_training_scaling: depth accuracy vs. training iterations/compute.
  - tracking_over_time: KLT endpoint error / survival rate vs. frames since
    (re-)detection.

Each study returns plain-data (list-of-dict) results, easy to dump to CSV/
JSON and plot.
"""
from __future__ import annotations

import time

import numpy as np

from ..synth.dataset import build_synthetic_sequence
from ..sfm.pipeline import run_sequential_sfm, select_keyframes, run_sfm_over_frames, triangulate_all_landmarks
from ..depth.train import train_depth_model, evaluate_depth, TrainConfig
from ..tracking.klt import track_landmarks, summarize_tracking


def sfm_keyframe_ablation(seq, thresholds=(3.0, 6.0, 10.0, 16.0, 24.0)):
    rows = []
    for th in thresholds:
        kfs = select_keyframes(seq, min_disparity_px=th)
        res = run_sfm_over_frames(seq, kfs)
        land = triangulate_all_landmarks(seq, res)
        rows.append(
            {
                "min_disparity_px": th,
                "n_keyframes": len(kfs),
                "ate_rmse_m": res.ate_rmse,
                "rpe_rotation_deg": res.rpe_rotation_deg,
                "rpe_translation_m": res.rpe_translation,
                "landmark_rmse_m": land["point_rmse"],
                "landmark_median_m": land["point_median_error"],
            }
        )
    return rows


def sfm_noise_sensitivity(
    n_frames=30, image_size=96, seed=0, noise_levels=(0.1, 0.3, 0.6, 1.0, 1.5), min_disparity_px=6.0, n_trials=4
):
    """Each noise level is averaged over several independently-seeded scenes:
    a single synthetic scene can be luckier or unluckier (e.g. a keyframe
    landing in a near-degenerate configuration), so a single-trial curve is
    dominated by that per-scene noise rather than the noise-level trend we
    actually want to show."""
    rows = []
    for noise in noise_levels:
        trial_metrics = {"ate_rmse_m": [], "rpe_rotation_deg": [], "rpe_translation_m": [], "n_keyframes": []}
        for trial in range(n_trials):
            seq = build_synthetic_sequence(
                n_frames=n_frames,
                image_size=image_size,
                seed=seed * 1000 + trial,
                keypoint_noise_px=noise,
                miss_prob=0.03,
            )
            kfs = select_keyframes(seq, min_disparity_px=min_disparity_px)
            res = run_sfm_over_frames(seq, kfs)
            trial_metrics["ate_rmse_m"].append(res.ate_rmse)
            trial_metrics["rpe_rotation_deg"].append(res.rpe_rotation_deg)
            trial_metrics["rpe_translation_m"].append(res.rpe_translation)
            trial_metrics["n_keyframes"].append(len(kfs))
        rows.append(
            {
                "keypoint_noise_px": noise,
                "n_trials": n_trials,
                "n_keyframes": float(np.mean(trial_metrics["n_keyframes"])),
                "ate_rmse_m": float(np.mean(trial_metrics["ate_rmse_m"])),
                "ate_rmse_m_std": float(np.std(trial_metrics["ate_rmse_m"])),
                "rpe_rotation_deg": float(np.mean(trial_metrics["rpe_rotation_deg"])),
                "rpe_translation_m": float(np.mean(trial_metrics["rpe_translation_m"])),
            }
        )
    return rows


def depth_training_scaling(seq, iters_list=(150, 400, 800, 1200)):
    rows = []
    for n_iters in iters_list:
        cfg = TrainConfig(n_iters=n_iters, log_every=max(n_iters, 1))
        t0 = time.time()
        result = train_depth_model(seq, cfg)
        wall_s = time.time() - t0
        metrics, _ = evaluate_depth(seq, result, cfg)
        rows.append({"n_iters": n_iters, "train_seconds": wall_s, **metrics})
    return rows


def tracking_over_time(seq):
    result = track_landmarks(seq)
    return summarize_tracking(result)


def run_full_benchmark(seed: int = 0):
    print("[benchmark] building synthetic sequence...")
    seq = build_synthetic_sequence(n_frames=30, image_size=96, seed=seed, keypoint_noise_px=0.3, miss_prob=0.03)

    print("[benchmark] SfM keyframe-spacing ablation...")
    kf_ablation = sfm_keyframe_ablation(seq)

    print("[benchmark] SfM keypoint-noise sensitivity...")
    noise_sensitivity = sfm_noise_sensitivity(seed=seed)

    print("[benchmark] depth training compute scaling (this trains several small models)...")
    depth_scaling = depth_training_scaling(seq)

    print("[benchmark] point tracking drift over time...")
    tracking = tracking_over_time(seq)

    return {
        "sfm_keyframe_ablation": kf_ablation,
        "sfm_noise_sensitivity": noise_sensitivity,
        "depth_training_scaling": depth_scaling,
        "tracking_over_time": tracking,
    }
