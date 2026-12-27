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

import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def render(camera, gaussians, drop_rate=0.0):
    """Render the scene on a black background. drop_rate > 0 applies DropGaussian (training only)."""
    # Zero tensor whose gradients are those of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(gaussians.get_xyz, requires_grad=True) + 0
    if torch.is_grad_enabled():
        screenspace_points.retain_grad()

    rasterizer = GaussianRasterizer(GaussianRasterizationSettings(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=math.tan(camera.FoVx * 0.5),
        tanfovy=math.tan(camera.FoVy * 0.5),
        bg=torch.zeros(3, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=camera.camera_center,
        prefiltered=False,
        debug=False,
    ))

    opacity = gaussians.get_opacity
    if drop_rate > 0:  # randomly remove Gaussians; the others get a higher opacity to compensate
        opacity = opacity * F.dropout(torch.ones_like(opacity), p=drop_rate)

    image, radii = rasterizer(
        means3D=gaussians.get_xyz,
        means2D=screenspace_points,
        shs=gaussians.get_features,
        colors_precomp=None,
        opacities=opacity,
        scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation,
        cov3D_precomp=None,
    )
    return {"render": image.clamp(0, 1), "viewspace_points": screenspace_points, "visibility_filter": radii > 0}
