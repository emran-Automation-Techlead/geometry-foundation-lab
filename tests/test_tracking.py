import numpy as np

from geolab.synth.dataset import build_synthetic_sequence
from geolab.tracking.klt import track_landmarks, summarize_tracking


def test_tracking_frame_zero_is_exact():
    seq = build_synthetic_sequence(n_frames=10, image_size=48, seed=0, keypoint_noise_px=0.3, miss_prob=0.03)
    result = track_landmarks(seq)
    rows = summarize_tracking(result)
    assert rows[0]["mean_epe_px"] == 0.0
    assert rows[0]["survival_rate"] == 1.0


def test_tracking_error_is_nondecreasing_in_general_trend():
    seq = build_synthetic_sequence(n_frames=15, image_size=48, seed=0, keypoint_noise_px=0.3, miss_prob=0.03)
    result = track_landmarks(seq)
    rows = summarize_tracking(result)
    first_half = np.nanmean([r["mean_epe_px"] for r in rows[1:7]])
    second_half = np.nanmean([r["mean_epe_px"] for r in rows[8:14]])
    assert second_half >= first_half
