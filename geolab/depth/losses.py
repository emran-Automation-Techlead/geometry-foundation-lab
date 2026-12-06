"""
Photometric (view-synthesis) self-supervision losses, following the
SfMLearner / Monodepth2 recipe:

  1. Inverse-warp the source frame into the target frame using the
     predicted target depth + predicted relative pose + known intrinsics.
  2. Compare the warped source frame to the real target frame with a
     combination of L1 and SSIM ("photometric reprojection error").
  3. Take the *minimum* reprojection error across multiple source frames
     (previous and next) per target pixel, which is a simple, effective
     way to down-weight pixels that are occluded in one of the two source
     views (Monodepth2's "min reprojection" trick).
  4. Add an edge-aware smoothness regularizer on the predicted disparity so
     flat, texture-less regions (like our checkerboard gaps) don't produce
     noisy depth.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import axis_angle_to_matrix


def backproject(depth: torch.Tensor, K_inv: torch.Tensor, pix_coords: torch.Tensor):
    """depth: (B,1,H,W); K_inv: (B,3,3); pix_coords: (B,3,H*W) homogeneous pixel coords.

    Returns camera-space 3D points (B,3,H,W).
    """
    B, _, H, W = depth.shape
    cam_rays = torch.bmm(K_inv, pix_coords)  # (B,3,H*W)
    cam_points = cam_rays * depth.view(B, 1, -1)
    return cam_points.view(B, 3, H, W)


def project(cam_points: torch.Tensor, K: torch.Tensor, R: torch.Tensor, t: torch.Tensor):
    """cam_points (B,3,H,W) in TARGET camera frame -> pixel coords in SOURCE
    camera frame, via X_src = R @ X_tgt + t, then pinhole projection with K.

    Returns normalized grid_sample coords (B,H,W,2) in [-1, 1], and a
    validity mask (B,1,H,W) for points that land in front of the camera.
    """
    B, _, H, W = cam_points.shape
    pts = cam_points.view(B, 3, -1)
    pts_src = torch.bmm(R, pts) + t.unsqueeze(-1)
    z = pts_src[:, 2:3, :].clamp(min=1e-3)
    pix = torch.bmm(K, pts_src / z)
    u = pix[:, 0, :].view(B, H, W)
    v = pix[:, 1, :].view(B, H, W)
    u_norm = 2 * u / (W - 1) - 1
    v_norm = 2 * v / (H - 1) - 1
    grid = torch.stack([u_norm, v_norm], dim=-1)
    valid = (pts_src[:, 2, :] > 1e-3).view(B, 1, H, W)
    return grid, valid


def make_pixel_grid(H: int, W: int, device, dtype):
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype), torch.arange(W, device=device, dtype=dtype), indexing="ij"
    )
    ones = torch.ones_like(xs)
    coords = torch.stack([xs, ys, ones], dim=0).view(3, -1)  # (3, H*W)
    return coords


def ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Simplified single-scale SSIM over 3x3 patches (Monodepth-style)."""
    C1, C2 = 0.01**2, 0.03**2
    pad = nn_avg_pad(x)
    mu_x = F.avg_pool2d(pad(x), 3, 1)
    mu_y = F.avg_pool2d(pad(y), 3, 1)
    sigma_x = F.avg_pool2d(pad(x * x), 3, 1) - mu_x**2
    sigma_y = F.avg_pool2d(pad(y * y), 3, 1) - mu_y**2
    sigma_xy = F.avg_pool2d(pad(x * y), 3, 1) - mu_x * mu_y

    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    ssim_val = ssim_n / ssim_d
    return torch.clamp((1 - ssim_val) / 2, 0, 1)


def nn_avg_pad(x):
    return torch.nn.ReflectionPad2d(1)


def photometric_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = torch.mean(torch.abs(pred - target), dim=1, keepdim=True)
    s = torch.mean(ssim(pred, target), dim=1, keepdim=True)
    return 0.85 * s + 0.15 * l1


def smoothness_loss(disp: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Edge-aware smoothness: penalize disparity gradients, down-weighted
    where the image itself has strong gradients (i.e. likely a real edge)."""
    mean_disp = disp.mean((2, 3), keepdim=True)
    norm_disp = disp / (mean_disp + 1e-7)

    grad_disp_x = torch.abs(norm_disp[:, :, :, :-1] - norm_disp[:, :, :, 1:])
    grad_disp_y = torch.abs(norm_disp[:, :, :-1, :] - norm_disp[:, :, 1:, :])

    grad_img_x = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True)
    grad_img_y = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True)

    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()


def warp_source_to_target(
    source_img: torch.Tensor,
    target_depth: torch.Tensor,
    axis_angle: torch.Tensor,
    translation: torch.Tensor,
    K: torch.Tensor,
    K_inv: torch.Tensor,
):
    """Inverse-warp `source_img` into the target view defined by `target_depth`
    and the relative pose (target -> source)."""
    B, _, H, W = target_depth.shape
    pix_coords = make_pixel_grid(H, W, target_depth.device, target_depth.dtype).unsqueeze(0).expand(B, -1, -1)
    cam_points = backproject(target_depth, K_inv, pix_coords)
    R = axis_angle_to_matrix(axis_angle)
    grid, valid = project(cam_points, K, R, translation)
    warped = F.grid_sample(source_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return warped, valid
