"""
A deliberately simple vectorized point-cloud rasterizer.

This is NOT a physically based renderer -- it is a "poor man's z-buffer":
project every scene point into the image, splat it into a small pixel
neighborhood, and keep the nearest sample per pixel. That is enough to
produce multi-view-consistent RGB images + exact ground-truth depth maps,
which is exactly what we need to train and evaluate geometry models
(photometric consistency requires appearance to be a function of the
underlying 3D point, which it is here by construction).
"""
from __future__ import annotations

import numpy as np

from .scene import Scene, CameraTrajectory

SKY_COLOR = np.array([0.55, 0.75, 0.95], dtype=np.float32)
BACKGROUND_DEPTH = 40.0

# 3x3 splat offsets so a sparse point cloud still produces a dense-ish image.
_SPLAT_OFFSETS = np.array(
    [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int64
)


def render_frame(scene: Scene, traj: CameraTrajectory, frame: int, splat_radius: int = 1):
    """Render one frame.

    Returns:
        image: (H, W, 3) float32 in [0, 1]
        depth: (H, W) float32, BACKGROUND_DEPTH where nothing was hit
        mask:  (H, W) bool, True where a scene point landed
    """
    W, H = traj.width, traj.height
    uv, z, valid = traj.project(frame, scene.points)
    uv = uv[valid]
    z = z[valid]
    colors = scene.colors[valid]
    if uv.shape[0] == 0:
        img = np.tile(SKY_COLOR, (H, W, 1))
        depth = np.full((H, W), BACKGROUND_DEPTH, dtype=np.float32)
        return img, depth, np.zeros((H, W), dtype=bool)

    u0 = np.round(uv[:, 0]).astype(np.int64)
    v0 = np.round(uv[:, 1]).astype(np.int64)

    if splat_radius > 0:
        offsets = _SPLAT_OFFSETS
        u_all = (u0[:, None] + offsets[None, :, 0]).reshape(-1)
        v_all = (v0[:, None] + offsets[None, :, 1]).reshape(-1)
        z_all = np.repeat(z, offsets.shape[0])
        c_all = np.repeat(colors, offsets.shape[0], axis=0)
    else:
        u_all, v_all, z_all, c_all = u0, v0, z, colors

    in_bounds = (u_all >= 0) & (u_all < W) & (v_all >= 0) & (v_all < H)
    u_all, v_all, z_all, c_all = u_all[in_bounds], v_all[in_bounds], z_all[in_bounds], c_all[in_bounds]
    flat = v_all * W + u_all

    depth_flat = np.full(W * H, BACKGROUND_DEPTH, dtype=np.float64)
    np.minimum.at(depth_flat, flat, z_all)

    # Sort far -> near so that, for pixels hit by multiple points, the last
    # (vectorized) assignment below belongs to the nearest point.
    order = np.argsort(-z_all, kind="stable")
    flat_sorted = flat[order]
    color_sorted = c_all[order]
    color_flat = np.tile(SKY_COLOR, (W * H, 1)).astype(np.float64)
    color_flat[flat_sorted] = color_sorted

    mask_flat = depth_flat < (BACKGROUND_DEPTH - 1e-6)

    image = color_flat.reshape(H, W, 3).astype(np.float32)
    depth = depth_flat.reshape(H, W).astype(np.float32)
    mask = mask_flat.reshape(H, W)
    return image, depth, mask


def render_frame_antialiased(scene: Scene, traj: CameraTrajectory, frame: int, ss: int = 3, splat_radius: int = 2):
    """Render at `ss`x resolution then box-downsample (cv2.INTER_AREA).

    Our rasterizer is a sparse point splatter, which at native resolution
    looks blocky/aliased with small holes between splats (see the renderer's
    docstring). That's harmless for exact-depth evaluation, but it is
    genuinely adversarial for brightness-constancy-based algorithms like
    Lucas-Kanade optical flow (repetitive checker aliasing + speckled holes
    confuse its local gradient assumption). Supersampling + area-averaging
    gives photometric methods (KLT, and the photometric-loss depth training)
    a much more realistic, smooth image while GT depth/mask -- which we want
    pixel-exact, not blurred across object edges -- are still computed at
    native resolution.
    """
    import cv2  # local import: only this antialiasing path needs OpenCV's resize

    hi_traj = CameraTrajectory(
        K=traj.K * np.array([[ss, 1, ss], [1, ss, ss], [1, 1, 1]]),
        R=traj.R,
        C=traj.C,
        width=traj.width * ss,
        height=traj.height * ss,
    )
    img_hi, _, _ = render_frame(scene, hi_traj, frame, splat_radius=splat_radius * ss)
    img_aa = cv2.resize(img_hi, (traj.width, traj.height), interpolation=cv2.INTER_AREA)

    _, depth, mask = render_frame(scene, traj, frame, splat_radius=splat_radius)
    return img_aa.astype(np.float32), depth, mask


def render_sequence(scene: Scene, traj: CameraTrajectory, splat_radius: int = 1, antialias: bool = False, ss: int = 3):
    images, depths, masks = [], [], []
    for f in range(traj.n_frames):
        if antialias:
            img, depth, mask = render_frame_antialiased(scene, traj, f, ss=ss, splat_radius=splat_radius)
        else:
            img, depth, mask = render_frame(scene, traj, f, splat_radius=splat_radius)
        images.append(img)
        depths.append(depth)
        masks.append(mask)
    return np.stack(images), np.stack(depths), np.stack(masks)


def add_pixel_noise(uv: np.ndarray, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate keypoint-detector / matcher localization noise."""
    if sigma_px <= 0:
        return uv
    return uv + rng.normal(0, sigma_px, uv.shape)
