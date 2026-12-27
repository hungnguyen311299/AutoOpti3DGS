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

import math
from typing import NamedTuple

import numpy as np
import torch


class BasicPointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray


def getWorld2View2(R, t):
    Rt = np.eye(4)
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    return np.float32(Rt)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    P = torch.zeros(4, 4)
    P[0, 0] = 1 / math.tan(fovX / 2)
    P[1, 1] = 1 / math.tan(fovY / 2)
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))
