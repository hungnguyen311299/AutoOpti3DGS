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

from PIL import Image

from scene.cameras import Camera
from utils.general_utils import PILtoTorch


def loadCam(info, downscale):
    image = Image.open(info.image_path)
    image = PILtoTorch(image, (round(image.width / downscale), round(image.height / downscale)))[:3]
    return Camera(info.R, info.T, info.FovX, info.FovY, image)
