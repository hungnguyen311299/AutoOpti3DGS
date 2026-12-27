#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE_GAUSSIAN_SPLATTING.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F


def l1_loss(img1, img2):
    return (img1 - img2).abs().mean()


def ssim(img1, img2, window_size=11, sigma=1.5):
    """Mean SSIM of two C,H,W images."""
    c = img1.shape[0]
    x = torch.arange(window_size, dtype=img1.dtype, device=img1.device) - window_size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    window = torch.outer(g, g).expand(c, 1, -1, -1)
    blur = lambda img: F.conv2d(img[None], window, padding=window_size // 2, groups=c)

    mu1, mu2 = blur(img1), blur(img2)
    var1 = blur(img1 * img1) - mu1 ** 2
    var2 = blur(img2 * img2) - mu2 ** 2
    cov = blur(img1 * img2) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + C1) * (2 * cov + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (var1 + var2 + C2))).mean()
