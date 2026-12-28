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

import json
import os
import random
import time
from argparse import ArgumentParser, Namespace

import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import seed_everything
from utils.image_utils import mean_blur
from utils.loss_utils import l1_loss, ssim
from utils.matrix_wavelet import MatrixWavelet
from utils.wavelet import LearnableWavelet


def training(dataset, opt):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    learn_wavelet = opt.method in ("autoopti3dgs", "ours")
    if opt.method == "autoopti3dgs":
        wavelet = MatrixWavelet(*scene.train_cameras[0].original_image.shape[1:]).cuda()
        wavelet_optimizer = torch.optim.Adam(wavelet.parameters(), lr=opt.filter_lr, eps=1e-15)
    elif opt.method == "ours":
        wavelet = LearnableWavelet(opt.wavelet_levels).cuda()
        wavelet_optimizer = torch.optim.Adam(wavelet.parameters(), lr=opt.wavelet_lr, eps=1e-15)

    cameras = []
    progress = tqdm(range(1, opt.iterations + 1), desc="Training")
    start = time.time()
    for iteration in progress:
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not cameras:
            cameras = scene.train_cameras.copy()
        camera = cameras.pop(random.randrange(len(cameras)))

        # The training image is coarse at first, and its details return during training
        gt_image = camera.original_image
        if opt.method == "opti3dgs":
            gt_image = mean_blur(gt_image, iteration)
        elif learn_wavelet:
            gt_image = wavelet(gt_image)

        render_pkg = render(camera, gaussians, drop_rate=opt.drop_rate * iteration / opt.iterations)
        image = render_pkg["render"]
        loss = l1_loss(image, gt_image) + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        if opt.method == "autoopti3dgs":
            loss = loss + wavelet.loss(image, camera.original_image)
        elif opt.method == "ours":
            loss = loss + opt.lambda_wavelet * wavelet.loss()
        loss.backward()

        with torch.no_grad():
            if iteration < opt.densify_until_iter:
                gaussians.add_densification_stats(render_pkg["viewspace_points"], render_pkg["visibility_filter"])
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent)
                if iteration % opt.opacity_reset_interval == 0:
                    gaussians.reset_opacity()

            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if learn_wavelet:
                wavelet_optimizer.step()
                wavelet_optimizer.zero_grad(set_to_none=True)

            if iteration % 100 == 0:
                info = {"loss": f"{loss.item():.4f}", "gaussians": gaussians.get_xyz.shape[0]}
                if opt.method == "ours":
                    info["alpha"] = f"{wavelet.alpha.item():.3f}"
                progress.set_postfix(info)
            if iteration == min(9500, opt.iterations):  # the paper counts the Gaussians at iteration 9,500
                num_gaussians = gaussians.get_xyz.shape[0]

    torch.cuda.synchronize()
    stats = {"gaussians": num_gaussians, "seconds": time.time() - start}
    scene.save(opt.iterations)
    with open(os.path.join(dataset.model_path, "stats.json"), "w") as f:
        json.dump(stats, f)


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    args = parser.parse_args()
    if args.method not in ("3dgs", "opti3dgs", "autoopti3dgs", "ours"):
        parser.error("--method must be 3dgs, opti3dgs, autoopti3dgs or ours")

    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))
    seed_everything()
    training(lp.extract(args), op.extract(args))
