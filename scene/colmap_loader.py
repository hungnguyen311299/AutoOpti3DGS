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

import struct
from typing import NamedTuple

import numpy as np

# model id -> (name, number of parameters)
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
                 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
                 8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


class Intrinsics(NamedTuple):
    model: str
    width: int
    height: int
    params: tuple


class Extrinsics(NamedTuple):
    name: str
    qvec: tuple
    tvec: tuple
    camera_id: int


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y ** 2 - 2 * z ** 2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x ** 2 - 2 * z ** 2, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x ** 2 - 2 * y ** 2]])


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_intrinsics_binary(path):
    cameras = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            camera_id, model_id, width, height = _read(f, "iiQQ")
            model, num_params = CAMERA_MODELS[model_id]
            cameras[camera_id] = Intrinsics(model, width, height, _read(f, "d" * num_params))
    return cameras


def read_extrinsics_binary(path):
    images = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            values = _read(f, "idddddddi")
            name = b""
            while (char := f.read(1)) != b"\x00":
                name += char
            f.seek(24 * _read(f, "Q")[0], 1)  # skip the 2D keypoints
            images[values[0]] = Extrinsics(name.decode("utf-8"), values[1:5], values[5:8], values[8])
    return images
