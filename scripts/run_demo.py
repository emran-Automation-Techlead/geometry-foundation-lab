#!/usr/bin/env python3
"""
End-to-end demo: build the synthetic multi-view sequence, run classical SfM,
train the self-supervised depth model, run KLT point tracking, export the
reconstruction as a "3D as code" scene program, run the scaling-study
benchmark, and save every metric/plot/artifact under outputs/.

Usage:
    python scripts/run_demo.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geolab.synth.dataset import build_synthetic_sequence
from geolab.sfm.pipeline import (
    run_sequential_sfm,
    select_keyframes,
    run_sfm_over_frames,
    triangulate_all_landmarks,
)
from geolab.depth.train import train_depth_model, evaluate_depth, TrainConfig
from geolab.depth.model import disp_to_depth
from geolab.tracking.klt import track_landmarks, summarize_tracking
from geolab.scene_as_code.export import build_scene_graph, scene_graph_to_blender_script
from geolab.benchmark.run_benchmark import (
    sfm_keyframe_ablation,
    sfm_noise_sensitivity,
    depth_training_scaling,
    tracking_over_time,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
RESULTS_DIR = os.path.join(OUT, "results")
FRAMES_DIR = os.path.join(OUT, "frames")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

SEED = 0
N_FRAMES = 30
IMAGE_SIZE = 96
KEYPOINT_NOISE_PX = 0.3
MISS_PROB = 0.03
MIN_DISPARITY_PX = 6.0
DEPTH_ITERS = 1200


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    t_start = time.time()
    all_results = {}

    # ------------------------------------------------------------------
    section("1/6  Building synthetic multi-view sequence")
    # ------------------------------------------------------------------
    t0 = time.time()
    seq = build_synthetic_sequence(
        n_frames=N_FRAMES,
        image_size=IMAGE_SIZE,
        seed=SEED,
        keypoint_noise_px=KEYPOINT_NOISE_PX,
        miss_prob=MISS_PROB,
    )
    print(f"  {N_FRAMES} frames @ {IMAGE_SIZE}x{IMAGE_SIZE}, {seq.landmark_xyz.shape[0]} landmarks"
          f"  ({time.time()-t0:.2f}s)")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for i, f in enumerate(np.linspace(0, N_FRAMES - 1, 4).astype(int)):
        axes[i].imshow(seq.images[f])
        axes[i].set_title(f"frame {f}")
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FRAMES_DIR, "sample_frames.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    section("2/6  Classical multi-view geometry (SfM)")
    # ------------------------------------------------------------------
    naive = run_sequential_sfm(seq, step=1)
    kfs = select_keyframes(seq, min_disparity_px=MIN_DISPARITY_PX)
    kf_result = run_sfm_over_frames(seq, kfs)
    landmarks = triangulate_all_landmarks(seq, kf_result)

    print(f"  naive frame-to-frame chaining : ATE={naive.ate_rmse:.3f} m, "
          f"mean RPE(rot)={naive.rpe_rotation_deg:.2f} deg, mean RPE(t)={naive.rpe_translation:.3f} m")
    print(f"  keyframe-selected chaining ({len(kfs)} kfs): ATE={kf_result.ate_rmse:.3f} m, "
          f"mean RPE(rot)={kf_result.rpe_rotation_deg:.2f} deg, mean RPE(t)={kf_result.rpe_translation:.3f} m")
    print(f"  sparse landmark reconstruction: RMSE={landmarks['point_rmse']:.3f} m, "
          f"median={landmarks['point_median_error']:.3f} m")

    all_results["sfm"] = {
        "naive": {"ate_rmse_m": naive.ate_rmse, "rpe_rotation_deg": naive.rpe_rotation_deg, "rpe_translation_m": naive.rpe_translation},
        "keyframe_based": {
            "n_keyframes": len(kfs),
            "ate_rmse_m": kf_result.ate_rmse,
            "rpe_rotation_deg": kf_result.rpe_rotation_deg,
            "rpe_translation_m": kf_result.rpe_translation,
            "landmark_rmse_m": landmarks["point_rmse"],
            "landmark_median_m": landmarks["point_median_error"],
        },
    }

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(kf_result.gt_centers[:, 0], kf_result.gt_centers[:, 1], "o-", label="ground truth", color="tab:blue")
    ax.plot(kf_result.est_centers[:, 0], kf_result.est_centers[:, 1], "s--", label="SfM estimate", color="tab:orange")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("Camera trajectory (top-down)")
    ax.legend(); ax.axis("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "sfm_trajectory.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    section("3/6  Self-supervised monocular depth")
    # ------------------------------------------------------------------
    cfg = TrainConfig(n_iters=DEPTH_ITERS, log_every=DEPTH_ITERS // 4)
    t0 = time.time()
    depth_result = train_depth_model(seq, cfg)
    depth_metrics, depth_pred = evaluate_depth(seq, depth_result, cfg)
    print(f"  trained {DEPTH_ITERS} iters in {time.time()-t0:.1f}s")
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in depth_metrics.items()))
    all_results["depth"] = depth_metrics

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    show_frames = np.linspace(0, N_FRAMES - 1, 4).astype(int)
    for i, f in enumerate(show_frames):
        axes[0, i].imshow(seq.images[f]); axes[0, i].set_title(f"frame {f} RGB"); axes[0, i].axis("off")
        gt_show = np.where(seq.masks[f], seq.depths[f], np.nan)
        axes[1, i].imshow(gt_show, cmap="turbo", vmin=0, vmax=12); axes[1, i].set_title("GT depth"); axes[1, i].axis("off")
        pred_show = np.where(seq.masks[f], depth_pred[f], np.nan)
        ratio = np.nanmedian(gt_show) / np.nanmedian(pred_show)
        axes[2, i].imshow(pred_show * ratio, cmap="turbo", vmin=0, vmax=12); axes[2, i].set_title("predicted depth (median-scaled)"); axes[2, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "depth_qualitative.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    section("4/6  Classical point tracking (KLT)")
    # ------------------------------------------------------------------
    track_result = track_landmarks(seq)
    track_rows = summarize_tracking(track_result)
    final = track_rows[-1]
    print(f"  survival rate after {N_FRAMES-1} frames: {final['survival_rate']*100:.1f}%, "
          f"median endpoint error: {final['median_epe_px']:.1f}px")
    all_results["tracking_final_frame"] = final

    frames_axis = [r["frame"] for r in track_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(frames_axis, [r["median_epe_px"] for r in track_rows])
    axes[0].set_xlabel("frame (since init)"); axes[0].set_ylabel("median endpoint error (px)")
    axes[0].set_title("KLT tracking drift over time")
    axes[1].plot(frames_axis, [r["survival_rate"] for r in track_rows])
    axes[1].set_xlabel("frame (since init)"); axes[1].set_ylabel("survival rate")
    axes[1].set_title("KLT survival rate over time")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "tracking_drift.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    section("5/6  Scene-as-code export")
    # ------------------------------------------------------------------
    graph = build_scene_graph(kf_result, landmarks["points3d"], kfs)
    with open(os.path.join(RESULTS_DIR, "scene_graph.json"), "w") as f:
        json.dump(graph, f, indent=2)
    blender_script = scene_graph_to_blender_script(graph)
    with open(os.path.join(RESULTS_DIR, "scene.blender.py"), "w") as f:
        f.write(blender_script)
    print(f"  wrote scene_graph.json ({len(graph['nodes'])} nodes) and scene.blender.py")

    # ------------------------------------------------------------------
    section("6/6  Scaling-study benchmark")
    # ------------------------------------------------------------------
    print("  SfM keyframe-spacing ablation...")
    kf_ablation = sfm_keyframe_ablation(seq)
    print("  SfM keypoint-noise sensitivity...")
    noise_sensitivity = sfm_noise_sensitivity(seed=SEED)
    print("  depth training compute scaling...")
    depth_scaling = depth_training_scaling(seq, iters_list=(150, 400, 800, 1200))

    all_results["benchmark"] = {
        "sfm_keyframe_ablation": kf_ablation,
        "sfm_noise_sensitivity": noise_sensitivity,
        "depth_training_scaling": depth_scaling,
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ths = [r["min_disparity_px"] for r in kf_ablation]
    axes[0].plot(ths, [r["rpe_rotation_deg"] for r in kf_ablation], "o-", label="rotation (deg)")
    axes[0].plot(ths, [r["rpe_translation_m"] for r in kf_ablation], "s-", label="translation (m)")
    axes[0].set_xlabel("keyframe min parallax (px)"); axes[0].set_title("Per-pair error vs. keyframe spacing")
    axes[0].legend()

    noises = [r["keypoint_noise_px"] for r in noise_sensitivity]
    ate_means = [r["ate_rmse_m"] for r in noise_sensitivity]
    ate_stds = [r.get("ate_rmse_m_std", 0.0) for r in noise_sensitivity]
    axes[1].errorbar(noises, ate_means, yerr=ate_stds, fmt="o-", capsize=3)
    axes[1].set_xlabel("keypoint noise (px)"); axes[1].set_ylabel("ATE (m)")
    axes[1].set_title(f"Trajectory error vs. keypoint noise\n(mean +/- std over {noise_sensitivity[0].get('n_trials', 1)} seeds)")

    iters = [r["n_iters"] for r in depth_scaling]
    axes[2].plot(iters, [r["AbsRel"] for r in depth_scaling], "o-", label="AbsRel")
    axes[2].plot(iters, [1 - r["delta<1.25"] for r in depth_scaling], "s-", label="1-delta<1.25")
    axes[2].set_xlabel("training iterations"); axes[2].set_title("Depth error vs. training compute")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "scaling_studies.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nTotal runtime: {time.time()-t_start:.1f}s")
    print(f"All outputs saved under: {OUT}")


if __name__ == "__main__":
    main()
