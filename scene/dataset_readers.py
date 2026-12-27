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

import glob
import os
from typing import NamedTuple

import numpy as np
from plyfile import PlyData

from scene.colmap_loader import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary
from utils.graphics_utils import BasicPointCloud, focal2fov, getWorld2View2


class CameraInfo(NamedTuple):
    R: np.ndarray
    T: np.ndarray
    FovX: float
    FovY: float
    image_path: str


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    radius: float


def getSceneRadius(cameras):
    centers = np.stack([np.linalg.inv(getWorld2View2(c.R, c.T))[:3, 3] for c in cameras])
    return 1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max()


def readColmapCameras(path):
    extrinsics = read_extrinsics_binary(os.path.join(path, "sparse/0/images.bin"))
    intrinsics = read_intrinsics_binary(os.path.join(path, "sparse/0/cameras.bin"))
    images = [f for f in sorted(glob.glob(os.path.join(path, "images", "*"))) if f.endswith(("JPG", "jpg", "png"))]
    assert len(images) == len(extrinsics), f"{path}: {len(images)} images, {len(extrinsics)} camera poses"

    cameras = []
    for extr, image_path in zip(sorted(extrinsics.values(), key=lambda x: x.name), images):
        intr = intrinsics[extr.camera_id]
        if intr.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
            fx = fy = intr.params[0]
        elif intr.model == "PINHOLE":
            fx, fy = intr.params[:2]
        else:
            raise ValueError("Unsupported COLMAP camera model: " + intr.model)
        cameras.append(CameraInfo(R=np.transpose(qvec2rotmat(extr.qvec)), T=np.array(extr.tvec),
                                  FovX=focal2fov(fx, intr.width), FovY=focal2fov(fy, intr.height),
                                  image_path=image_path))
    return cameras


def fetchPly(path):
    v = PlyData.read(path)["vertex"]
    return BasicPointCloud(points=np.stack([v["x"], v["y"], v["z"]], 1),
                           colors=np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0)


def readColmapSceneInfo(path, n_views, llffhold=8):
    """Every 8th view is a test view; the n_views input views are spread evenly over the others."""
    cameras = readColmapCameras(path)
    test = cameras[::llffhold]
    train = [c for i, c in enumerate(cameras) if i % llffhold != 0]
    train = [train[round(i)] for i in np.linspace(0, len(train) - 1, n_views)]
    return SceneInfo(point_cloud=fetchPly(os.path.join(path, f"{n_views}_views/dense/fused.ply")),
                     train_cameras=train, test_cameras=test, radius=getSceneRadius(train))
