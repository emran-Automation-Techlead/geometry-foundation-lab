import numpy as np

from geolab.synth.dataset import build_synthetic_sequence


def test_synthetic_sequence_shapes():
    seq = build_synthetic_sequence(n_frames=6, image_size=48, n_landmarks=40, seed=1)
    assert seq.images.shape == (6, 48, 48, 3)
    assert seq.depths.shape == (6, 48, 48)
    assert seq.masks.shape == (6, 48, 48)
    assert seq.track_uv.shape == (6, 40, 2)
    assert seq.track_valid.shape == (6, 40)
    assert seq.landmark_xyz.shape == (40, 3)
    assert np.isfinite(seq.images).all()
    assert seq.masks.mean() > 0.1  # scene should actually be visible, not all sky


def test_camera_trajectory_relative_pose_consistency():
    seq = build_synthetic_sequence(n_frames=5, image_size=32, seed=2)
    traj = seq.traj
    R_rel, t_rel = traj.relative_pose(0, 2)
    # Reconstruct frame-2 camera-space coords of a world point and check
    # consistency between the direct projection and the relative-pose chain.
    X_world = np.array([1.0, -0.5, 0.7])
    X0 = traj.world_to_cam(0, X_world)
    X2_direct = traj.world_to_cam(2, X_world)
    X2_via_rel = R_rel @ X0 + t_rel
    assert np.allclose(X2_direct, X2_via_rel, atol=1e-8)
