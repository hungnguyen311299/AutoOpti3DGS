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


def psnr(img1, img2):
    return -10 * torch.log10(((img1 - img2) ** 2).mean())


def mean_blur(image, iteration):
    """Opti3DGS: mean filters of size 15, 9, 5 and 3 for 1,000 iterations each, then the original image."""
    for end, k in ((1000, 15), (2000, 9), (3000, 5), (4000, 3)):
        if iteration < end:
            return F.avg_pool2d(F.pad(image[None], (k // 2,) * 4, mode="reflect"), k, stride=1)[0]
    return image
