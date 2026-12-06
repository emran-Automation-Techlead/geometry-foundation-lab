"""
Classical multi-view geometry pipeline: essential-matrix pose estimation,
triangulation, trajectory chaining (with baseline-based scale recovery),
and evaluation against ground truth.

Feature correspondences are taken from the synthetic sequence's noisy
landmark tracks (geolab.synth.dataset) -- i.e. we assume a detector+matcher
front-end already ran and focus the implementation on the SfM back end,
which is the part with real geometric content.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..synth.dataset import SyntheticSequence


@dataclass
class PairwiseResult:
    frame_a: int
    frame_b: int
    R_est: np.ndarray            # (3,3) estimated relative rotation (unit-norm translation)
    t_est_unit: np.ndarray        # (3,)  estimated relative translation direction
    n_inliers: int
    n_matches: int
    rotation_error_deg: float
    translation_angle_error_deg: float
    points3d: np.ndarray          # (K,3) triangulated points, scaled to metric using GT baseline
    reprojection_rmse_px: float


@dataclass
class TrajectoryResult:
    pairs: list = field(default_factory=list)
    est_centers: np.ndarray = None   # (F,3) chained, baseline-scaled camera centers
    gt_centers: np.ndarray = None    # (F,3)
    ate_rmse: float = 0.0            # Absolute Trajectory Error (after chaining from frame 0)
    rpe_rotation_deg: float = 0.0    # mean Relative Pose Error (rotation)
    rpe_translation: float = 0.0     # mean Relative Pose Error (translation, metric since baseline-scaled)


def _rotation_angle_deg(R: np.ndarray) -> float:
    tr = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def estimate_pair(
    seq: SyntheticSequence, frame_a: int, frame_b: int, ransac_thresh_px: float = 1.5
) -> PairwiseResult:
    K = seq.traj.K
    valid = seq.track_valid[frame_a] & seq.track_valid[frame_b]
    pts_a = seq.track_uv[frame_a][valid]
    pts_b = seq.track_uv[frame_b][valid]
    n_matches = pts_a.shape[0]

    E, inlier_mask = cv2.findEssentialMat(
        pts_a, pts_b, K, method=cv2.RANSAC, prob=0.999, threshold=ransac_thresh_px
    )
    inlier_mask = inlier_mask.ravel().astype(bool)
    n_inliers, R_est, t_est, pose_mask = cv2.recoverPose(
        E, pts_a[inlier_mask], pts_b[inlier_mask], K
    )
    t_est = t_est.ravel()
    t_est = t_est / (np.linalg.norm(t_est) + 1e-12)

    R_gt, t_gt = seq.traj.relative_pose(frame_a, frame_b)
    baseline = np.linalg.norm(t_gt)
    t_gt_dir = t_gt / (baseline + 1e-12)

    R_err = _rotation_angle_deg(R_est.T @ R_gt)
    cos_t = np.clip(np.dot(t_est, t_gt_dir), -1.0, 1.0)
    t_err = float(np.degrees(np.arccos(abs(cos_t))))  # sign/direction ambiguity-robust

    # Triangulate inlier correspondences, then rescale by the known GT baseline
    # (monocular two-view geometry only recovers translation up to scale --
    # this mirrors how a real system would use a wheel-odometry / IMU baseline
    # or a known object size to fix metric scale).
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R_est, t_est.reshape(3, 1)])
    pa_in = pts_a[inlier_mask][pose_mask.ravel().astype(bool)]
    pb_in = pts_b[inlier_mask][pose_mask.ravel().astype(bool)]
    if pa_in.shape[0] >= 2:
        pts4d = cv2.triangulatePoints(P1, P2, pa_in.T, pb_in.T)
        pts3d_unit = (pts4d[:3] / pts4d[3]).T
        pts3d = pts3d_unit * baseline

        # reprojection error (in the unit-scale frame, scale-invariant)
        proj1 = (P1 @ np.hstack([pts3d_unit, np.ones((pts3d_unit.shape[0], 1))]).T).T
        proj1 = proj1[:, :2] / proj1[:, 2:3]
        err = np.linalg.norm(proj1 - pa_in, axis=1)
        reproj_rmse = float(np.sqrt(np.mean(err**2))) if err.size else float("nan")
    else:
        pts3d = np.zeros((0, 3))
        reproj_rmse = float("nan")

    return PairwiseResult(
        frame_a=frame_a,
        frame_b=frame_b,
        R_est=R_est,
        t_est_unit=t_est,
        n_inliers=int(inlier_mask.sum()),
        n_matches=n_matches,
        rotation_error_deg=R_err,
        translation_angle_error_deg=t_err,
        points3d=pts3d,
        reprojection_rmse_px=reproj_rmse,
    )


def mean_disparity_px(seq: SyntheticSequence, frame_a: int, frame_b: int) -> float:
    """Median pixel displacement of co-visible tracked landmarks between two
    frames -- a parallax proxy computable *without* any pose estimate, used
    for keyframe selection (the same idea ORB-SLAM-style front-ends use to
    avoid feeding near-zero-baseline pairs into two-view geometry)."""
    valid = seq.track_valid[frame_a] & seq.track_valid[frame_b]
    if valid.sum() < 8:
        return 0.0
    disp = np.linalg.norm(seq.track_uv[frame_b][valid] - seq.track_uv[frame_a][valid], axis=1)
    return float(np.median(disp))


def select_keyframes(seq: SyntheticSequence, min_disparity_px: float = 6.0) -> list:
    """Greedily pick frames so consecutive keyframes have enough parallax for
    well-conditioned two-view geometry (classic small-baseline-avoidance
    strategy used by real VO/SLAM front-ends)."""
    kfs = [0]
    for f in range(1, seq.traj.n_frames):
        if mean_disparity_px(seq, kfs[-1], f) >= min_disparity_px:
            kfs.append(f)
    if kfs[-1] != seq.traj.n_frames - 1:
        kfs.append(seq.traj.n_frames - 1)
    return kfs


def run_sfm_over_frames(seq: SyntheticSequence, frame_ids: list) -> TrajectoryResult:
    """Chain relative poses over an explicit, possibly non-contiguous, list of
    frame indices (e.g. selected keyframes) into a full trajectory.

    Scale for each pair is fixed using the GT inter-frame baseline (a stand-in
    for a known-baseline / IMU-fused metric scale source), so the resulting
    chained trajectory is directly comparable to GT in meters. This isolates
    the evaluation to *rotation/direction* estimation quality -- the part
    monocular two-view geometry actually determines.
    """
    pairs = [estimate_pair(seq, frame_ids[i], frame_ids[i + 1]) for i in range(len(frame_ids) - 1)]

    est_centers = np.zeros((len(frame_ids), 3))
    gt_centers = seq.traj.C[frame_ids]
    # The first pose is the one piece of *absolute* information the whole
    # chain is anchored to (every monocular SfM/VO system needs some external
    # reference, e.g. the first pose set to identity, or a GPS/map prior); we
    # use the GT absolute rotation of the first frame so the chain lives in
    # the same world frame as `gt_centers`, rather than an arbitrary one.
    R_chain = seq.traj.R[frame_ids[0]].copy()
    est_centers[0] = seq.traj.C[frame_ids[0]].copy()
    for i, res in enumerate(pairs):
        R_gt_b, t_gt_b = seq.traj.relative_pose(res.frame_a, res.frame_b)
        baseline = np.linalg.norm(t_gt_b)
        t_metric = res.t_est_unit * baseline
        # Relative-pose convention: X_b = R_rel @ X_a + t_rel = R_b_world(X_w - C_b)
        # Since t_rel = R_b_world @ (C_a - C_b)  =>  C_b = C_a - R_b_world^T @ t_rel.
        # We use the *chained* (estimated) rotation rather than GT, so drift
        # accumulates frame-over-frame exactly like a real VO/SfM system.
        R_b_chain = res.R_est @ R_chain
        C_b_chain = est_centers[i] - R_b_chain.T @ t_metric
        est_centers[i + 1] = C_b_chain
        R_chain = R_b_chain

    ate = float(np.sqrt(np.mean(np.sum((est_centers - gt_centers) ** 2, axis=1))))
    rpe_rot = float(np.mean([p.rotation_error_deg for p in pairs]))
    rpe_t = float(
        np.mean(
            [
                np.linalg.norm(
                    p.t_est_unit * np.linalg.norm(seq.traj.relative_pose(p.frame_a, p.frame_b)[1])
                    - seq.traj.relative_pose(p.frame_a, p.frame_b)[1]
                )
                for p in pairs
            ]
        )
    )

    return TrajectoryResult(
        pairs=pairs,
        est_centers=est_centers,
        gt_centers=gt_centers,
        ate_rmse=ate,
        rpe_rotation_deg=rpe_rot,
        rpe_translation=rpe_t,
    )


def run_sequential_sfm(seq: SyntheticSequence, step: int = 1) -> TrajectoryResult:
    """Convenience wrapper: chain fixed-stride consecutive frames (no keyframe
    selection) -- useful as the "naive" baseline in the keyframing ablation."""
    frame_ids = list(range(0, seq.traj.n_frames, step))
    if frame_ids[-1] != seq.traj.n_frames - 1:
        frame_ids.append(seq.traj.n_frames - 1)
    return run_sfm_over_frames(seq, frame_ids)


def triangulate_all_landmarks(seq: SyntheticSequence, traj_result: TrajectoryResult):
    """Triangulate every landmark using the *estimated* (SfM) poses and compare
    to GT landmark positions -- a sparse-reconstruction accuracy metric."""
    K = seq.traj.K
    # Build absolute estimated world->cam poses by re-deriving from chained centers.
    # We reuse the per-pair R_est chained the same way as run_sfm_over_frames,
    # anchored to the GT rotation of the chain's first frame (see note there).
    first_frame = traj_result.pairs[0].frame_a
    R_abs = [seq.traj.R[first_frame].copy()]
    for p in traj_result.pairs:
        R_abs.append(p.R_est @ R_abs[-1])
    R_abs = np.stack(R_abs)
    C_abs = traj_result.est_centers

    all_points = []
    errors = []
    for i, p in enumerate(traj_result.pairs):
        # NOTE: `i`/`i+1` are positions in the (possibly non-contiguous, e.g.
        # keyframe) chain -- NOT raw frame indices -- and line up with
        # `R_abs`/`C_abs`, which are built in chain order. Track lookups below
        # use the raw frame indices `fa`/`fb` instead.
        fa, fb = p.frame_a, p.frame_b
        valid = seq.track_valid[fa] & seq.track_valid[fb]
        if valid.sum() < 2:
            continue
        Pa = K @ np.hstack([R_abs[i], -R_abs[i] @ C_abs[i].reshape(3, 1)])
        Pb = K @ np.hstack([R_abs[i + 1], -R_abs[i + 1] @ C_abs[i + 1].reshape(3, 1)])
        pts4d = cv2.triangulatePoints(
            Pa, Pb, seq.track_uv[fa][valid].T, seq.track_uv[fb][valid].T
        )
        pts3d = (pts4d[:3] / pts4d[3]).T
        gt = seq.landmark_xyz[valid]
        err = np.linalg.norm(pts3d - gt, axis=1)
        all_points.append(pts3d)
        errors.append(err)

    if all_points:
        all_points = np.concatenate(all_points, axis=0)
        errors = np.concatenate(errors, axis=0)
        # Robust summary (median) since a handful of near-degenerate pairs can
        # blow up triangulation when the baseline is tiny.
        rmse = float(np.sqrt(np.mean(np.clip(errors, 0, 50) ** 2)))
        median_err = float(np.median(errors))
    else:
        rmse, median_err = float("nan"), float("nan")

    return {"points3d": all_points, "point_rmse": rmse, "point_median_error": median_err}
