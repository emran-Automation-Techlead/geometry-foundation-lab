"""
Small DepthNet + PoseNet pair, in the SfMLearner / Monodepth2 self-supervised
tradition: a depth network predicts per-pixel disparity from a single image,
a pose network predicts the 6-DoF relative pose between a pair of frames, and
both are trained *only* from photometric (view-synthesis) consistency -- no
depth or pose ground truth is used for supervision, only for evaluation.

Kept intentionally small so a full training run finishes in well under a
minute on CPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(in_ch, out_ch, stride=2, k=3):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def upconv(in_ch, out_ch):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DepthNet(nn.Module):
    """Tiny U-Net style encoder-decoder -> single-channel disparity in (0,1)."""

    def __init__(self, base=16):
        super().__init__()
        self.enc1 = conv_bn_relu(3, base, stride=2)       # H/2
        self.enc2 = conv_bn_relu(base, base * 2, stride=2)  # H/4
        self.enc3 = conv_bn_relu(base * 2, base * 4, stride=2)  # H/8
        self.enc4 = conv_bn_relu(base * 4, base * 8, stride=2)  # H/16

        self.dec4 = upconv(base * 8, base * 4)
        self.dec3 = upconv(base * 4 * 2, base * 2)
        self.dec2 = upconv(base * 2 * 2, base)
        self.dec1 = upconv(base * 2, base)

        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d4 = self.dec4(e4)
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        disp = torch.sigmoid(self.out_conv(d1))
        # d1 is at H/1 already (4 upconvs undo 4 stride-2 convs)
        return disp


class PoseNet(nn.Module):
    """Predicts 6-DoF relative pose (axis-angle rotation + translation) from
    a concatenated pair of RGB frames."""

    def __init__(self, base=16):
        super().__init__()
        self.enc = nn.Sequential(
            conv_bn_relu(6, base, stride=2),
            conv_bn_relu(base, base * 2, stride=2),
            conv_bn_relu(base * 2, base * 4, stride=2),
            conv_bn_relu(base * 4, base * 8, stride=2),
            conv_bn_relu(base * 8, base * 8, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base * 8, 6)
        # Initialize near-zero so training starts close to "no motion" rather
        # than a random large pose that would destabilize early photometric loss.
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, img_a, img_b):
        x = torch.cat([img_a, img_b], dim=1)
        feat = self.enc(x)
        feat = self.pool(feat).flatten(1)
        out = self.fc(feat) * 0.1  # small init scale for stability
        axis_angle, translation = out[:, :3], out[:, 3:]
        return axis_angle, translation


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula, batched. axis_angle: (B,3) -> R: (B,3,3)."""
    theta = torch.norm(axis_angle, dim=1, keepdim=True).clamp(min=1e-8)
    axis = axis_angle / theta
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zeros, -z, y], dim=1),
            torch.stack([z, zeros, -x], dim=1),
            torch.stack([-y, x, zeros], dim=1),
        ],
        dim=1,
    )
    theta = theta.view(-1, 1, 1)
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0)
    R = eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * torch.bmm(K, K)
    return R


def disp_to_depth(disp: torch.Tensor, min_depth: float = 1.0, max_depth: float = 20.0):
    min_disp = 1.0 / max_depth
    max_disp = 1.0 / min_depth
    scaled_disp = min_disp + (max_disp - min_disp) * disp
    depth = 1.0 / scaled_disp
    return depth
