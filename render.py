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

"""Render the test views of a trained model and write their mean PSNR / SSIM / LPIPS to <model_path>/results.json.
Usage: python render.py -m <model_path>"""
import json
import os
from argparse import ArgumentParser

import lpips
import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, get_combined_args
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.image_utils import psnr
from utils.loss_utils import ssim


@torch.no_grad()
def evaluate(dataset, iteration):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).cuda()
    out = os.path.join(dataset.model_path, "test")
    os.makedirs(os.path.join(out, "renders"), exist_ok=True)
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)

    scores = {"PSNR": [], "SSIM": [], "LPIPS": []}
    for idx, camera in enumerate(tqdm(scene.test_cameras, desc="Evaluating")):
        image, gt = render(camera, gaussians)["render"], camera.original_image
        scores["PSNR"].append(psnr(image, gt).item())
        scores["SSIM"].append(ssim(image, gt).item())
        scores["LPIPS"].append(lpips_fn(image, gt).item())
        torchvision.utils.save_image(image, os.path.join(out, "renders", f"{idx:05d}.png"))
        torchvision.utils.save_image(gt, os.path.join(out, "gt", f"{idx:05d}.png"))

    results = {name: sum(values) / len(values) for name, values in scores.items()}
    with open(os.path.join(dataset.model_path, "stats.json")) as f:
        results.update(json.load(f))
    with open(os.path.join(dataset.model_path, "results.json"), "w") as f:
        json.dump(results, f, indent=True)
    print(results)


if __name__ == "__main__":
    parser = ArgumentParser(description="Test-view evaluation")
    model = ModelParams(parser, sentinel=True)
    args = get_combined_args(parser)
    evaluate(model.extract(args), args.iterations)
