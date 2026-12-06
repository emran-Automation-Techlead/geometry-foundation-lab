"""
Procedural synthetic 3D scene + camera trajectory generator.

Everything here is generated on the fly from closed-form math -- no external
datasets or downloads are required. This gives us known-perfect ground truth
(camera poses, 3D point positions, per-pixel depth, 2D-3D correspondences)
to benchmark geometry algorithms against.

Scene contents:
  - A textured ground plane (checkerboard-ish procedural color)
  - A handful of spheres with procedurally shaded surfaces
  - A sparse set of "landmark" points (subset of the above) used as the
    feature correspondences a real SfM front-end (SIFT/SuperPoint + matcher)
    would have produced.

Camera trajectory:
  - A camera moves along a smooth arc (partial orbit + altitude wobble)
    around the scene, always looking roughly at the scene center. This
    mimics a vehicle/robot driving past a scene, which is the geometry
    regime Wayve's Spatial AI team actually operates in (fleet cameras,
    egocentric video).
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class Scene:
    points: np.ndarray       # (N, 3) float32 world-space xyz
    colors: np.ndarray       # (N, 3) float32 in [0, 1]
    landmark_idx: np.ndarray  # (M,) int indices into points/colors marking sparse landmarks


@dataclass
class CameraTrajectory:
    K: np.ndarray            # (3, 3) shared intrinsics
    R: np.ndarray            # (F, 3, 3) world->camera rotation per frame
    C: np.ndarray            # (F, 3) camera center (world coords) per frame
    width: int
    height: int

    @property
    def n_frames(self) -> int:
        return self.R.shape[0]

    def world_to_cam(self, frame: int, X: np.ndarray) -> np.ndarray:
        """X: (..., 3) world points -> camera-frame coords."""
        return (X - self.C[frame]) @ self.R[frame].T

    def project(self, frame: int, X: np.ndarray):
        """Project world points into pixel coords for a given frame.

        Returns (uv (...,2), depth (...,), valid mask (...,))
        """
        Xc = self.world_to_cam(frame, X)
        z = Xc[..., 2]
        valid = z > 1e-4
        z_safe = np.where(valid, z, 1.0)
        x = self.K[0, 0] * Xc[..., 0] / z_safe + self.K[0, 2]
        y = self.K[1, 1] * Xc[..., 1] / z_safe + self.K[1, 2]
        in_bounds = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        valid = valid & in_bounds
        uv = np.stack([x, y], axis=-1)
        return uv, z, valid

    def relative_pose(self, frame_a: int, frame_b: int):
        """GT relative pose taking points in cam `a` to cam `b`:  X_b = R_rel @ X_a + t_rel.

        Derivation: X_a = R_a (X_w - C_a)  =>  X_w = R_a^T X_a + C_a
                    X_b = R_b (X_w - C_b) = R_b R_a^T X_a + R_b (C_a - C_b)
        """
        R_rel = self.R[frame_b] @ self.R[frame_a].T
        t_rel = self.R[frame_b] @ (self.C[frame_a] - self.C[frame_b])
        return R_rel, t_rel


def _checker_color(xy: np.ndarray, scale: float = 1.0) -> np.ndarray:
    cell = np.floor(xy / scale).astype(np.int64)
    parity = (cell[..., 0] + cell[..., 1]) % 2
    base = np.where(parity[..., None] == 0, 0.75, 0.25)
    base = np.repeat(base, 3, axis=-1).astype(np.float64)
    return base


def build_scene(
    n_ground: int = 9000,
    n_spheres: int = 3,
    points_per_sphere: int = 2200,
    ground_half_extent: float = 9.0,
    n_landmarks: int = 160,
    n_poles: int = 10,
    points_per_pole: int = 140,
    seed: int = 0,
) -> Scene:
    rng = np.random.default_rng(seed)

    # ---- Ground plane: dense point sampling with a checkerboard texture ----
    gx = rng.uniform(-ground_half_extent, ground_half_extent, n_ground)
    gy = rng.uniform(-ground_half_extent, ground_half_extent, n_ground)
    gz = np.zeros_like(gx)
    ground_pts = np.stack([gx, gy, gz], axis=-1)
    ground_colors = _checker_color(np.stack([gx, gy], axis=-1), scale=1.2)
    # subtle per-point texture noise so the ground isn't perfectly flat-shaded
    ground_colors = np.clip(ground_colors + rng.normal(0, 0.03, ground_colors.shape), 0, 1)

    # ---- A few spheres scattered around the scene, each with a solid-ish
    #      procedurally shaded surface (simple directional shading) ----
    sphere_pts = []
    sphere_colors = []
    centers = []
    base_hues = rng.uniform(0, 1, (n_spheres, 3))
    light_dir = np.array([0.4, -0.4, 0.8])
    light_dir = light_dir / np.linalg.norm(light_dir)
    for i in range(n_spheres):
        cx, cy = rng.uniform(-ground_half_extent * 0.6, ground_half_extent * 0.6, 2)
        radius = rng.uniform(0.6, 1.3)
        cz = radius
        centers.append((cx, cy, cz, radius))
        u = rng.uniform(0, 2 * np.pi, points_per_sphere)
        v = rng.uniform(-1, 1, points_per_sphere)
        theta = np.arccos(v)
        normals = np.stack(
            [np.sin(theta) * np.cos(u), np.sin(theta) * np.sin(u), np.cos(theta)], axis=-1
        )
        pts = normals * radius + np.array([cx, cy, cz])
        shade = np.clip(normals @ light_dir, 0.05, 1.0)[:, None]
        colors = base_hues[i][None, :] * (0.35 + 0.65 * shade)
        sphere_pts.append(pts)
        sphere_colors.append(colors)

    # ---- Thin vertical "poles" (roadside-marker style) scattered at varied
    #      radii from the scene center -- including close to the camera's
    #      orbit path. Two-view pose estimation is only well-conditioned when
    #      the correspondence set spans a wide range of depths/parallax
    #      (near-field points shift a lot between views, far-field points
    #      barely move); a scene made only of a distant ground plane + a
    #      cluster of centered spheres has a narrow depth spread and is poorly
    #      conditioned even though it is technically non-planar. Real
    #      detector/matcher front ends get this diversity "for free" from
    #      nearby curbs, poles and parked cars, which is what these stand in
    #      for. ----
    pole_pts, pole_colors = [], []
    pole_hues = rng.uniform(0, 1, (n_poles, 3))
    for i in range(n_poles):
        angle = rng.uniform(0, 2 * np.pi)
        pr = rng.uniform(1.5, 6.5)
        px, py = pr * np.cos(angle), pr * np.sin(angle)
        h = rng.uniform(1.0, 2.2)
        zs = rng.uniform(0, h, points_per_pole)
        jitter = rng.normal(0, 0.03, (points_per_pole, 2))
        pts = np.stack(
            [np.full(points_per_pole, px) + jitter[:, 0], np.full(points_per_pole, py) + jitter[:, 1], zs],
            axis=-1,
        )
        shade = np.clip(0.4 + 0.6 * (zs / h), 0.3, 1.0)[:, None]
        colors = pole_hues[i][None, :] * shade
        pole_pts.append(pts)
        pole_colors.append(colors)

    points = np.concatenate([ground_pts] + sphere_pts + pole_pts, axis=0).astype(np.float32)
    colors = np.clip(
        np.concatenate([ground_colors] + sphere_colors + pole_colors, axis=0), 0, 1
    ).astype(np.float32)

    # ---- Sparse landmark subset (simulates a SIFT/SuperPoint keypoint set
    #      that a real front-end would detect+match across frames).
    #
    # IMPORTANT: sampling landmarks uniformly over *all* points would heavily
    # over-represent the ground plane (it holds the vast majority of points),
    # producing a near-planar, narrow-depth-range correspondence set.
    # Estimating an essential matrix from (near-)coplanar points, or from
    # points that all sit at similar depth/parallax, is a classic degenerate
    # configuration for the 5-/8-point algorithm (poorly constrained /
    # ambiguous rotation-translation decomposition). We therefore draw
    # landmarks mostly from the non-planar, depth-varied sphere + pole
    # surfaces, with a minority from the ground -- the same reason real SfM
    # front-ends actively seek keypoints spread across depth, not just on the
    # dominant road/ground plane. ----
    non_ground_start = ground_pts.shape[0]
    n_non_ground_total = points.shape[0] - non_ground_start
    n_from_non_ground = min(n_non_ground_total, int(round(n_landmarks * 0.75)))
    n_from_ground = n_landmarks - n_from_non_ground
    non_ground_landmarks = rng.choice(
        np.arange(non_ground_start, points.shape[0]), size=n_from_non_ground, replace=False
    )
    ground_landmarks = rng.choice(ground_pts.shape[0], size=n_from_ground, replace=False)
    landmark_idx = np.concatenate([non_ground_landmarks, ground_landmarks])
    rng.shuffle(landmark_idx)

    return Scene(points=points, colors=colors, landmark_idx=landmark_idx)


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)):
    """Return world->camera rotation R for a camera at `eye` looking at `target`.

    Camera convention: +z forward (into the scene), +x right, +y down
    (OpenCV/image convention), world up axis is +z.
    """
    up = np.asarray(up, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_down = np.cross(forward, right)  # points "down" in image sense
    R = np.stack([right, true_down, forward], axis=0)  # rows = camera axes in world coords
    return R


def build_trajectory(
    n_frames: int = 30,
    radius: float = 7.0,
    height: float = 1.6,
    arc_degrees: float = 95.0,
    width: int = 64,
    height_px: int = 64,
    fov_deg: float = 60.0,
    look_at_point=(0.0, 0.0, 0.5),
    seed: int = 0,
) -> CameraTrajectory:
    rng = np.random.default_rng(seed + 1)
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2)
    K = np.array(
        [[f, 0, width / 2.0], [0, f, height_px / 2.0], [0, 0, 1.0]], dtype=np.float64
    )

    angles = np.deg2rad(np.linspace(-arc_degrees / 2, arc_degrees / 2, n_frames))
    wobble = rng.normal(0, 0.05, n_frames).cumsum() * 0.0  # deterministic-ish, kept small
    Rs = np.zeros((n_frames, 3, 3))
    Cs = np.zeros((n_frames, 3))
    target = np.asarray(look_at_point, dtype=np.float64)
    for i, a in enumerate(angles):
        eye = np.array(
            [radius * np.cos(a), radius * np.sin(a), height + 0.15 * np.sin(2 * a) + wobble[i]]
        )
        Rs[i] = look_at(eye, target)
        Cs[i] = eye

    return CameraTrajectory(K=K, R=Rs, C=Cs, width=width, height=height_px)
