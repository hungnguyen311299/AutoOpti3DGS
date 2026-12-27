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

import os
import random

from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import loadCam


class Scene:
    def __init__(self, args, gaussians: GaussianModel, load_iteration=None):
        self.model_path = args.model_path
        self.gaussians = gaussians
        info = readColmapSceneInfo(args.source_path, args.n_views)

        if load_iteration:  # evaluation
            self.test_cameras = [loadCam(c, args.resolution) for c in info.test_cameras]
            gaussians.load_ply(self.ply_path(load_iteration))
        else:               # training
            random.shuffle(info.train_cameras)
            self.train_cameras = [loadCam(c, args.resolution) for c in info.train_cameras]
            self.cameras_extent = info.radius
            gaussians.create_from_pcd(info.point_cloud, info.radius)

    def ply_path(self, iteration):
        return os.path.join(self.model_path, f"point_cloud/iteration_{iteration}/point_cloud.ply")

    def save(self, iteration):
        self.gaussians.save_ply(self.ply_path(iteration))
