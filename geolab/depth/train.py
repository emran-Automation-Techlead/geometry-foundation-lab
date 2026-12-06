"""
Self-supervised training loop tying DepthNet + PoseNet together with the
photometric-consistency losses. No depth or pose ground truth is used here
-- GT is only touched afterwards, in evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.optim as optim

from ..synth.dataset import SyntheticSequence
from .model import DepthNet, PoseNet, disp_to_depth
from .losses import photometric_loss, smoothness_loss, warp_source_to_target
from .metrics import depth_metrics


@dataclass
class TrainConfig:
    n_iters: int = 400
    lr: float = 1e-3
    smoothness_weight: float = 0.6
    min_depth: float = 1.0
    max_depth: float = 20.0
    seed: int = 0
    log_every: int = 50
    batch_size: int = 4


@dataclass
class TrainResult:
    depth_net: DepthNet
    pose_net: PoseNet
    loss_history: list = field(default_factory=list)


def _to_tensor_images(seq: SyntheticSequence) -> torch.Tensor:
    imgs = torch.from_numpy(seq.images).permute(0, 3, 1, 2).float()  # (F,3,H,W)
    return imgs


def train_depth_model(seq: SyntheticSequence, cfg: TrainConfig = TrainConfig()) -> TrainResult:
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu")

    images = _to_tensor_images(seq).to(device)
    F_, _, H, W = images.shape

    K = torch.from_numpy(seq.traj.K).float().unsqueeze(0).to(device)
    K_inv = torch.from_numpy(np.linalg.inv(seq.traj.K)).float().unsqueeze(0).to(device)

    depth_net = DepthNet().to(device)
    pose_net = PoseNet().to(device)
    params = list(depth_net.parameters()) + list(pose_net.parameters())
    optimizer = optim.Adam(params, lr=cfg.lr)
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(cfg.n_iters * 0.6), int(cfg.n_iters * 0.85)], gamma=0.3
    )

    # Valid training targets are frames with both a previous and next frame.
    valid_targets = list(range(1, F_ - 1))
    rng = np.random.default_rng(cfg.seed)

    loss_history = []
    for it in range(cfg.n_iters):
        ts = rng.choice(valid_targets, size=min(cfg.batch_size, len(valid_targets)), replace=False)
        img_t = torch.cat([images[t : t + 1] for t in ts], dim=0)
        img_prev = torch.cat([images[t - 1 : t] for t in ts], dim=0)
        img_next = torch.cat([images[t + 1 : t + 2] for t in ts], dim=0)
        B = img_t.shape[0]
        K_b = K.expand(B, -1, -1)
        K_inv_b = K_inv.expand(B, -1, -1)

        disp = depth_net(img_t)
        depth = disp_to_depth(disp, cfg.min_depth, cfg.max_depth)

        losses_per_source = []
        for src_img, sign in [(img_prev, -1), (img_next, +1)]:
            axis_angle, translation = pose_net(img_t, src_img)
            warped, valid = warp_source_to_target(src_img, depth, axis_angle, translation, K_b, K_inv_b)
            ploss = photometric_loss(warped, img_t)
            # Mask out pixels that warped outside the source frame / invalid depth.
            ploss = torch.where(valid, ploss, torch.full_like(ploss, 1e3))
            losses_per_source.append(ploss)

        stacked = torch.cat(losses_per_source, dim=1)  # (B,2,H,W)
        min_photo_loss = torch.amin(stacked, dim=1, keepdim=True)
        min_photo_loss = torch.clamp(min_photo_loss, max=10.0)
        photo = min_photo_loss.mean()
        smooth = smoothness_loss(disp, img_t)

        loss = photo + cfg.smoothness_weight * smooth
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        optimizer.step()
        scheduler.step()

        loss_history.append(float(loss.item()))
        if (it + 1) % cfg.log_every == 0 or it == 0:
            print(f"  [depth train] iter {it+1}/{cfg.n_iters}  loss={loss.item():.4f}  photo={photo.item():.4f}  smooth={smooth.item():.4f}")

    return TrainResult(depth_net=depth_net, pose_net=pose_net, loss_history=loss_history)


@torch.no_grad()
def evaluate_depth(seq: SyntheticSequence, result: TrainResult, cfg: TrainConfig = TrainConfig()):
    images = _to_tensor_images(seq)
    disp = result.depth_net(images)
    depth_pred = disp_to_depth(disp, cfg.min_depth, cfg.max_depth).squeeze(1).numpy()  # (F,H,W)

    gt_depth = seq.depths
    mask = seq.masks  # evaluate only on pixels that actually hit scene geometry

    per_frame = []
    for f in range(depth_pred.shape[0]):
        m = mask[f]
        if m.sum() < 50:
            continue
        per_frame.append(depth_metrics(depth_pred[f], gt_depth[f], m))

    agg = {k: float(np.mean([pf[k] for pf in per_frame])) for k in per_frame[0]}
    return agg, depth_pred
