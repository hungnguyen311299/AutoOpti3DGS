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

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from utils.general_utils import build_rotation, get_expon_lr_func, inverse_sigmoid

C0 = 0.28209479177387814  # zeroth-order spherical harmonic


class GaussianModel:
    # parameter group -> attribute
    PARAMS = {"xyz": "_xyz", "f_dc": "_features_dc", "f_rest": "_features_rest",
              "opacity": "_opacity", "scaling": "_scaling", "rotation": "_rotation"}

    def __init__(self, sh_degree):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return nn.functional.normalize(self._rotation)

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    def oneupSHdegree(self):
        self.active_sh_degree = min(self.active_sh_degree + 1, self.max_sh_degree)

    def _set_params(self, tensors):
        for name, attribute in self.PARAMS.items():
            setattr(self, attribute, tensors[name])

    def create_from_pcd(self, pcd, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        xyz = torch.tensor(np.asarray(pcd.points)).float().cuda()
        color = torch.tensor(np.asarray(pcd.colors)).float().cuda()
        n = xyz.shape[0]
        print("Number of points at initialisation:", n)

        dist2 = distCUDA2(xyz).clamp_min(1e-7)
        rotation = torch.zeros((n, 4), device="cuda")
        rotation[:, 0] = 1
        tensors = {
            "xyz": xyz,
            "f_dc": ((color - 0.5) / C0)[:, None],
            "f_rest": torch.zeros((n, (self.max_sh_degree + 1) ** 2 - 1, 3), device="cuda"),
            "opacity": inverse_sigmoid(torch.full((n, 1), 0.1, device="cuda")),
            "scaling": torch.log(torch.sqrt(dist2))[:, None].repeat(1, 3),
            "rotation": rotation,
        }
        self._set_params({k: nn.Parameter(v.contiguous()) for k, v in tensors.items()})

    def training_setup(self, opt):
        self.percent_dense = opt.percent_dense
        self._reset_densification_stats()
        lrs = {"xyz": opt.position_lr_init * self.spatial_lr_scale, "f_dc": opt.feature_lr,
               "f_rest": opt.feature_lr / 20.0, "opacity": opt.opacity_lr,
               "scaling": opt.scaling_lr, "rotation": opt.rotation_lr}
        self.optimizer = torch.optim.Adam([{"params": [getattr(self, attribute)], "lr": lrs[name], "name": name}
                                           for name, attribute in self.PARAMS.items()], lr=0.0, eps=1e-15)
        self.xyz_lr = get_expon_lr_func(opt.position_lr_init * self.spatial_lr_scale,
                                        opt.position_lr_final * self.spatial_lr_scale, opt.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        for group in self.optimizer.param_groups:
            if group["name"] == "xyz":
                group["lr"] = self.xyz_lr(iteration)

    # ---------------------------------------------------------------- PLY files

    def _ply_columns(self):
        rest = 3 * ((self.max_sh_degree + 1) ** 2 - 1)
        return {"xyz": ["x", "y", "z"], "normals": ["nx", "ny", "nz"],
                "f_dc": [f"f_dc_{i}" for i in range(3)], "f_rest": [f"f_rest_{i}" for i in range(rest)],
                "opacity": ["opacity"], "scaling": [f"scale_{i}" for i in range(3)],
                "rotation": [f"rot_{i}" for i in range(4)]}

    def save_ply(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        values = {name: getattr(self, attribute).detach() for name, attribute in self.PARAMS.items()}
        values["normals"] = torch.zeros_like(self._xyz)
        for name in ("f_dc", "f_rest"):  # stored channel by channel
            values[name] = values[name].transpose(1, 2).flatten(1)
        columns = self._ply_columns()
        data = torch.cat([values[name] for name in columns], 1).cpu().numpy()
        dtype = [(column, "f4") for names in columns.values() for column in names]
        vertices = np.ascontiguousarray(data).view(dtype)[:, 0]
        PlyData([PlyElement.describe(vertices, "vertex")]).write(path)

    def load_ply(self, path):
        vertices = PlyData.read(path)["vertex"]
        tensors = {}
        for name, columns in self._ply_columns().items():
            values = torch.tensor(np.stack([vertices[c] for c in columns], 1), dtype=torch.float, device="cuda")
            if name in ("f_dc", "f_rest"):
                values = values.view(len(values), 3, -1).transpose(1, 2).contiguous()
            tensors[name] = values
        self._set_params(tensors)
        self.active_sh_degree = self.max_sh_degree

    # ---------------------------------------------------------------- densification

    def _update_optimizer(self, name_to_tensor, update_state):
        """Replace every given parameter, and its Adam state with update_state(state tensor, name)."""
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in name_to_tensor:
                continue
            state = self.optimizer.state.pop(group["params"][0], None)
            group["params"][0] = nn.Parameter(name_to_tensor[name].detach())
            if state is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = update_state(state[key], name)
                self.optimizer.state[group["params"][0]] = state
            setattr(self, self.PARAMS[name], group["params"][0])

    def reset_opacity(self):
        opacity = inverse_sigmoid(self.get_opacity.clamp_max(0.01))
        self._update_optimizer({"opacity": opacity}, lambda state, _: torch.zeros_like(state))

    def _reset_densification_stats(self):
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")

    def add_densification_stats(self, viewspace_points, visible):
        self.xyz_gradient_accum[visible] += viewspace_points.grad[visible, :2].norm(dim=-1, keepdim=True)
        self.denom[visible] += 1

    def _append(self, new):
        self._update_optimizer({name: torch.cat((getattr(self, attribute), new[name]))
                                for name, attribute in self.PARAMS.items()},
                               lambda state, name: torch.cat((state, torch.zeros_like(new[name]))))

    def _keep(self, mask):
        self._update_optimizer({name: getattr(self, attribute)[mask] for name, attribute in self.PARAMS.items()},
                               lambda state, _: state[mask])

    def _select(self, mask, repeat=1):
        return {name: getattr(self, attribute)[mask].repeat(repeat, *[1] * (getattr(self, attribute).dim() - 1))
                for name, attribute in self.PARAMS.items()}

    def densify_and_prune(self, max_grad, min_opacity, extent):
        grads = (self.xyz_gradient_accum / self.denom).nan_to_num(0.0).squeeze(1)
        is_small = self.get_scaling.max(dim=1).values <= self.percent_dense * extent

        # Clone small Gaussians
        clone = (grads >= max_grad) & is_small
        self._append(self._select(clone))

        # Split large Gaussians in two
        split = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device="cuda")
        split[:len(grads)] = (grads >= max_grad) & ~is_small
        new = self._select(split, repeat=2)
        std = torch.exp(new["scaling"])
        offset = build_rotation(new["rotation"]) @ torch.normal(torch.zeros_like(std), std)[..., None]
        new["xyz"] = new["xyz"] + offset.squeeze(-1)
        new["scaling"] = torch.log(std / 1.6)
        self._append(new)
        self._keep(torch.cat((~split, split.new_ones(len(new["xyz"])))))

        # Remove nearly transparent Gaussians
        self._keep((self.get_opacity >= min_opacity).squeeze(1))
        self._reset_densification_stats()
        torch.cuda.empty_cache()
