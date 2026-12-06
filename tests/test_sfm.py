import numpy as np

from geolab.synth.dataset import build_synthetic_sequence
from geolab.sfm.pipeline import (
    estimate_pair,
    select_keyframes,
    run_sfm_over_frames,
    run_sequential_sfm,
    triangulate_all_landmarks,
)


def test_noiseless_pair_pose_is_near_exact():
    seq = build_synthetic_sequence(
        n_frames=10, image_size=48, seed=0, keypoint_noise_px=0.0, miss_prob=0.0
    )
    result = estimate_pair(seq, 0, 3)
    assert result.rotation_error_deg < 0.01
    assert result.translation_angle_error_deg < 0.01


def test_noiseless_keyframe_chain_recovers_trajectory_exactly():
    seq = build_synthetic_sequence(
        n_frames=15, image_size=48, seed=0, keypoint_noise_px=0.0, miss_prob=0.0
    )
    kfs = select_keyframes(seq, min_disparity_px=6.0)
    result = run_sfm_over_frames(seq, kfs)
    assert result.ate_rmse < 1e-3
    assert result.rpe_rotation_deg < 1e-2

    land = triangulate_all_landmarks(seq, result)
    assert land["point_median_error"] < 1e-2


def test_noisy_sfm_runs_and_returns_finite_metrics():
    seq = build_synthetic_sequence(
        n_frames=12, image_size=48, seed=0, keypoint_noise_px=0.3, miss_prob=0.03
    )
    naive = run_sequential_sfm(seq, step=1)
    assert np.isfinite(naive.ate_rmse)
    assert np.isfinite(naive.rpe_rotation_deg)
    assert len(naive.pairs) == 11
