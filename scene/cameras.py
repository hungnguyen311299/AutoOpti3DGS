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

from utils.graphics_utils import getProjectionMatrix, getWorld2View2


class Camera:
    def __init__(self, R, T, FoVx, FoVy, image):
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.original_image = image.clamp(0.0, 1.0).cuda()
        self.image_height, self.image_width = image.shape[1:]
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=FoVx, fovY=FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform @ projection
        self.camera_center = self.world_view_transform.inverse()[3, :3]
