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
import sys
from argparse import ArgumentParser, Namespace


class GroupParams:
    pass


class ParamGroup:
    """Turns the attributes of a subclass into command-line options (a leading _ adds a one-letter shorthand)."""

    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            names = ["--" + key.lstrip("_")]
            if key.startswith("_"):
                names.append("-" + key[1])
            default = None if fill_none else value
            if isinstance(value, bool):
                group.add_argument(*names, default=default, action="store_true")
            else:
                group.add_argument(*names, default=default, type=type(value))

    def extract(self, args):
        group = GroupParams()
        for key, value in vars(args).items():
            if key in vars(self) or "_" + key in vars(self):
                setattr(group, key, value)
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._resolution = 8  # images are downscaled by this factor
        self.n_views = 3      # number of input views
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.method = "ours"  # 3dgs, opti3dgs, autoopti3dgs or ours
        self.filter_lr = 0.001  # autoopti3dgs
        self.wavelet_levels = 2  # ours, also the next two
        self.wavelet_lr = 0.0001
        self.lambda_wavelet = 0.05
        self.drop_rate = 0.2  # DropGaussian: final dropout rate
        self.iterations = 10_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 10_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 500
        self.densify_grad_threshold = 0.0001
        self.densify_from_iter = 500
        self.densify_until_iter = 10_000
        self.opacity_reset_interval = 3000
        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    """Command-line options on top of the ones saved by train.py in <model_path>/cfg_args."""
    cmdline = parser.parse_args(sys.argv[1:])
    with open(os.path.join(cmdline.model_path, "cfg_args")) as f:
        merged = vars(eval(f.read(), {"Namespace": Namespace}))
    merged.update({k: v for k, v in vars(cmdline).items() if v is not None})
    return Namespace(**merged)
