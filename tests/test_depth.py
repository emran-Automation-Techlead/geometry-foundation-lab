import numpy as np

from geolab.synth.dataset import build_synthetic_sequence
from geolab.depth.train import train_depth_model, evaluate_depth, TrainConfig
from geolab.depth.metrics import depth_metrics


def test_depth_training_smoke_and_metrics_finite():
    seq = build_synthetic_sequence(n_frames=8, image_size=32, seed=0, keypoint_noise_px=0.3, miss_prob=0.03)
    cfg = TrainConfig(n_iters=10, log_every=10, batch_size=2)
    result = train_depth_model(seq, cfg)
    assert len(result.loss_history) == 10
    assert np.isfinite(result.loss_history[-1])

    metrics, depth_pred = evaluate_depth(seq, result, cfg)
    assert depth_pred.shape == (8, 32, 32)
    for v in metrics.values():
        assert np.isfinite(v)


def test_depth_metrics_perfect_prediction_is_zero_error():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 10, (16, 16)).astype(np.float32)
    mask = np.ones_like(gt, dtype=bool)
    metrics = depth_metrics(gt.copy(), gt, mask)
    assert metrics["AbsRel"] < 1e-5
    assert metrics["delta<1.25"] > 0.999
