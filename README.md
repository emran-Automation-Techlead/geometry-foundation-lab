# Geometry Foundation Lab

**[Live interactive demo on Hugging Face Spaces →](https://huggingface.co/spaces/EmranAIShaper/geometry-foundation-lab)**

A small, fully self-contained geometric-vision lab: classical multi-view
geometry (SfM), a self-supervised monocular depth model, classical point
tracking, and a "3D as code" scene exporter — all built around a procedural
synthetic multi-camera simulator so the whole thing runs end-to-end with
**zero external datasets or downloads**, in a couple of minutes on a CPU.

I built this as a working sketch of the kind of geometry stack described in
Wayve's Spatial AI Machine Learning Engineer role: camera pose, depth, 3D
reconstruction and point tracking, evaluated with real benchmarking rigor
(ATE/RPE, AbsRel/δ-accuracy, endpoint-error curves) and tied together with
experiments that show *what actually drives performance* rather than a
single cherry-picked demo.

```
python scripts/run_demo.py
```

runs the entire pipeline — data generation → SfM → self-supervised depth
training → point tracking → scene-as-code export → scaling-study benchmark —
and writes every plot/metric under `outputs/`.

## Why synthetic, and why that's the point

Real driving footage needs a dataset, a license, and a download the sandbox
this was built in can't reach. So instead of a toy image pair, this ships a
small procedural **3D simulator**: a textured ground plane, shaded spheres,
and roadside-marker-style poles, rendered from a moving camera via a
vectorized point-cloud rasterizer (`geolab/synth/`). That buys three things
a real-dataset demo can't:

- **Exact ground truth for everything** — camera poses, per-pixel depth,
  2D-3D correspondences — so every module below is scored against a number
  that is actually correct, not a proxy.
- **Controllable ablations** — noise level, baseline/keyframe spacing, point
  density, and training compute are all parameters I can sweep, which is
  what the scaling-study benchmark (§6) does.
- **A deliberately *not* cherry-picked difficulty level.** The scene hit
  several classic, well-documented two-view-geometry degeneracies during
  development (see [Design notes & honest limitations](#design-notes--honest-limitations)) — which the
  benchmark now explains rather than hides.

## What's inside

| Module | What it does | Maps to |
|---|---|---|
| `geolab/synth/` | Procedural 3D scene, camera trajectory, vectorized z-buffer rasterizer, antialiased rendering, noisy keypoint tracks | the simulated "sensor rig" everything else consumes |
| `geolab/sfm/` | Essential-matrix pose estimation, triangulation, keyframe selection by parallax, trajectory chaining, ATE/RPE evaluation | multi-view geometry, SfM/SLAM, evaluation methodology |
| `geolab/depth/` | Tiny DepthNet + PoseNet trained **only** from photometric (view-synthesis) consistency, à la SfMLearner/Monodepth2 | geometry foundation models, self-supervised learning on video |
| `geolab/tracking/` | Lucas-Kanade point tracking vs. exact GT projections, endpoint-error + survival-rate curves | 3D/point tracking benchmarks |
| `geolab/scene_as_code/` | Exports the reconstruction as a JSON scene graph + a Blender Python-API script | "3D as code" / agentic scene authoring |
| `geolab/benchmark/` | Scaling studies: keyframe spacing, keypoint noise, training compute | "plan experiments and scaling studies..." |

```
                 ┌─────────────────────┐
                 │ geolab.synth         │   procedural scene + camera path
                 │  scene / render /     │   → RGB frames, GT depth, GT poses,
                 │  dataset              │     noisy 2D keypoint tracks
                 └──────────┬───────────┘
                            │
          ┌─────────────────┼───────────────────┐
          ▼                 ▼                   ▼
 ┌─────────────────┐ ┌───────────────┐  ┌──────────────────┐
 │ geolab.sfm        │ │ geolab.depth   │  │ geolab.tracking    │
 │ essential matrix,  │ │ DepthNet +     │  │ Lucas-Kanade       │
 │ triangulation,     │ │ PoseNet,       │  │ optical flow vs.   │
 │ keyframe chaining  │ │ photometric    │  │ exact GT tracks    │
 │ ATE / RPE          │ │ self-supervision│ │ endpoint error /   │
 │                    │ │ AbsRel / δ-acc │  │ survival rate      │
 └─────────┬──────────┘ └───────────────┘  └────────────────────┘
           ▼
 ┌────────────────────┐        ┌───────────────────────────┐
 │ geolab.scene_as_code│        │ geolab.benchmark            │
 │ JSON scene graph +   │◀──────│ scaling studies across all  │
 │ Blender-API script   │        │ three modules above         │
 └────────────────────┘        └───────────────────────────┘
```

## Quickstart

```bash
pip install -r requirements.txt
python scripts/run_demo.py
```

Runtime is ~2-4 minutes on a laptop CPU (no GPU required — depth training
alone is ~1 minute for 1200 iterations). Outputs land in:

```
outputs/
  frames/sample_frames.png       # a look at the synthetic scene
  results/sfm_trajectory.png     # GT vs. estimated camera path
  results/depth_qualitative.png  # GT vs. predicted depth maps
  results/tracking_drift.png     # KLT error / survival over time
  results/scaling_studies.png    # the three ablations below
  results/scene_graph.json       # "3D as code" scene graph
  results/scene.blender.py       # same scene, as a Blender script
  results/metrics.json           # every number in this README
```

## Results

Numbers below are from a single `python scripts/run_demo.py` run (30 frames,
96x96, seed 0) — reproducible by re-running the script (synthetic data and
training are seeded).

### 1. Classical multi-view geometry (SfM)

Essential-matrix pose estimation (OpenCV `findEssentialMat` /
`recoverPose`), scale-fixed per pair with the known inter-frame baseline
(standing in for an IMU/wheel-odometry metric-scale source), chained into a
full trajectory with **drift accumulating exactly like a real VO/SLAM
system** (each new pose builds on the *estimated*, not ground-truth,
previous pose).

| Chaining strategy | ATE (m) | mean RPE rotation (deg) | mean RPE translation (m) |
|---|---|---|---|
| naive, every consecutive frame | 2.89 | 4.15 | 0.28 |
| keyframe-selected (10 keyframes, parallax ≥ 6px) | 2.05 | 4.93 | 0.50 |

Sparse landmark triangulation (from the keyframe-based poses): RMSE 16.4 m /
**median 2.6 m** on a scene with ~9 m extent (the RMSE is pulled up by a
handful of near-degenerate, low-parallax triangulations — the median is the
more representative number, and the benchmark's keyframe-spacing study
below quantifies exactly why).

![SfM trajectory](outputs/results/sfm_trajectory.png)

### 2. Self-supervised monocular depth

A ~500K-parameter DepthNet + PoseNet pair (`geolab/depth/model.py`), trained
**only** from photometric view-synthesis consistency between frame
triplets — no depth or pose ground truth touches training, following
SfMLearner / Monodepth2. Evaluated with the standard KITTI protocol
(median-scaling + AbsRel/SqRel/RMSE/δ-accuracy):

| AbsRel | SqRel | RMSE | RMSElog | δ&lt;1.25 | δ&lt;1.25² | δ&lt;1.25³ |
|---|---|---|---|---|---|---|
| 0.312 | 0.698 | 2.20 | 0.434 | 0.453 | 0.732 | 0.897 |

...from 1200 iterations (~1 minute, batch size 4) on just 30 frames of one
scene. The qualitative maps recover the right global structure (ground
depth gradient, sphere/pole boundaries) despite the tiny data budget:

![Depth qualitative](outputs/results/depth_qualitative.png)

### 3. Classical point tracking (KLT)

Lucas-Kanade pyramidal optical flow, initialized at frame 0 and propagated
forward with **no re-detection**, scored against exact (noiseless) GT 2D
projections — endpoint error and survival rate over time:

![Tracking drift](outputs/results/tracking_drift.png)

Error grows roughly linearly and survival rate decays as points leave the
frame or flow breaks down — the expected failure mode of naive forward
tracking, and the reason real systems periodically re-detect / run bundle
adjustment.

### 4. Scaling studies (`outputs/results/scaling_studies.png`)

![Scaling studies](outputs/results/scaling_studies.png)

- **Keyframe spacing vs. per-pair error:** rotation error grows with wider
  keyframe spacing (more noise-sensitive geometry at larger inter-frame
  change), while translation error stays low once spacing clears the
  small-baseline regime — a direct, measured trade-off rather than an
  assertion.
- **Keypoint noise vs. trajectory error** (mean ± std over 4 seeds per noise
  level): ATE increases close to monotonically with keypoint localization
  noise, as expected.
- **Depth accuracy vs. training compute:** AbsRel and δ-accuracy both
  improve smoothly with more iterations (150 → 1200) — confirms the
  self-supervised objective is actually learning, not memorizing noise.

### 5. "3D as code"

`outputs/results/scene_graph.json` is a plain-data scene description (camera
nodes with position/quaternion, a point-cloud node) suitable for diffing,
versioning, or agentic editing. `outputs/results/scene.blender.py` renders
the same graph as a standalone Blender Python-API script — `blender
--background --python scene.blender.py` rebuilds the reconstruction as real
Blender camera objects + a point-cloud mesh, i.e. the reconstruction as an
*editable program* rather than a frozen export.

## Design notes & honest limitations

A few things worth calling out explicitly, because getting them *wrong* was
as informative as getting them right during development:

- **Planar/narrow-depth-range degeneracy.** Early on, landmarks were sampled
  uniformly over all scene points, which are mostly on the ground plane —
  a textbook degenerate configuration for the 5-/8-point algorithm (coplanar
  or narrow-depth-range correspondence sets poorly constrain the
  rotation/translation decomposition). Fixed by biasing landmark sampling
  toward the non-planar, depth-varied sphere/pole surfaces
  (`geolab/synth/scene.py`) — the same reason real SfM front-ends seek
  keypoints spread across depth, not just on the dominant road plane.
- **Small-baseline translation ambiguity.** Adjacent-frame translation
  direction estimates are noisy because the camera's per-frame baseline is
  small relative to scene depth — a fundamental monocular two-view-geometry
  limitation, not a bug. `select_keyframes()` mitigates it with a
  parallax-based keyframe criterion (median keypoint disparity — the same
  idea ORB-SLAM-style front-ends use), and the keyframe-spacing ablation
  quantifies the resulting rotation/translation trade-off directly instead
  of asserting it.
- **Self-supervised depth is scale-ambiguous by construction** (translation
  magnitude is never observed) — evaluated with the standard median-scaling
  convention, not by pretending the scale is known.
- **This is a few-dozen-frame, CPU-only, ~1-minute training budget**, not a
  KITTI leaderboard submission. The depth/SfM numbers above should be read
  as "the pipeline is correct and learns the right thing," not "state of the
  art." The compute-scaling study shows accuracy still improving at the
  iteration budget tested — more data, longer training, a bigger backbone,
  and multi-scale supervision (the next things I'd add) would all help
  further.

## Repository layout

```
geolab/
  synth/        procedural scene, rasterizer, dataset builder
  sfm/          essential matrix, triangulation, keyframe chaining, ATE/RPE
  depth/        DepthNet, PoseNet, photometric losses, training loop, metrics
  tracking/     KLT point tracking + evaluation
  scene_as_code/JSON scene graph + Blender-script export
  benchmark/    scaling-study orchestration
scripts/
  run_demo.py   end-to-end entry point
tests/          smoke tests for the core modules
outputs/        generated frames, plots, metrics (produced by run_demo.py)
```

## Running the tests

```bash
python -m pytest tests/ -v
```

## License

MIT — see [LICENSE](LICENSE).
