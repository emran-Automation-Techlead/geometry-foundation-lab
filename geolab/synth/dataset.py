"""
Builds a reproducible synthetic multi-view sequence and the derived
artifacts every downstream module consumes: rendered frames, GT depth,
GT camera poses/intrinsics, and noisy sparse keypoint tracks (standing in
for a real detector+matcher front-end).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import Scene, CameraTrajectory, build_scene, build_trajectory
from .render import render_sequence, add_pixel_noise


@dataclass
class SyntheticSequence:
    scene: Scene
    traj: CameraTrajectory
    images: np.ndarray        # (F, H, W, 3) float32
    depths: np.ndarray        # (F, H, W) float32 (GT metric depth)
    masks: np.ndarray         # (F, H, W) bool
    track_uv: np.ndarray      # (F, M, 2) float32, noisy pixel coords of each landmark
    track_valid: np.ndarray   # (F, M) bool, visibility (in front + in bounds + not "missed")
    landmark_xyz: np.ndarray  # (M, 3) float32 GT world-space landmark positions


def build_synthetic_sequence(
    n_frames: int = 40,
    image_size: int = 96,
    n_landmarks: int = 160,
    keypoint_noise_px: float = 0.6,
    miss_prob: float = 0.03,
    seed: int = 0,
) -> SyntheticSequence:
    scene = build_scene(n_ground=45000, n_landmarks=n_landmarks, seed=seed)
    traj = build_trajectory(
        n_frames=n_frames, width=image_size, height_px=image_size, seed=seed
    )
    images, depths, masks = render_sequence(scene, traj, splat_radius=2, antialias=True, ss=3)

    rng = np.random.default_rng(seed + 7)
    landmarks = scene.points[scene.landmark_idx]
    M = landmarks.shape[0]
    track_uv = np.zeros((traj.n_frames, M, 2), dtype=np.float32)
    track_valid = np.zeros((traj.n_frames, M), dtype=bool)
    for f in range(traj.n_frames):
        uv, _, valid = traj.project(f, landmarks)
        uv_noisy = add_pixel_noise(uv, keypoint_noise_px, rng)
        miss = rng.uniform(size=M) < miss_prob
        track_uv[f] = uv_noisy
        track_valid[f] = valid & (~miss)

    return SyntheticSequence(
        scene=scene,
        traj=traj,
        images=images,
        depths=depths,
        masks=masks,
        track_uv=track_uv,
        track_valid=track_valid,
        landmark_xyz=landmarks.astype(np.float32),
    )


def save_sequence(seq: SyntheticSequence, path: str) -> None:
    np.savez_compressed(
        path,
        images=seq.images,
        depths=seq.depths,
        masks=seq.masks,
        track_uv=seq.track_uv,
        track_valid=seq.track_valid,
        landmark_xyz=seq.landmark_xyz,
        K=seq.traj.K,
        R=seq.traj.R,
        C=seq.traj.C,
        width=seq.traj.width,
        height=seq.traj.height,
    )
