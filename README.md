<p align="center">
<h1 align="center"><strong>Learnable Multi-level Discrete Wavelet Transforms for 3D Gaussian Splatting Frequency Modulation</strong></h1>
  <p align="center">
    <a href='https://hungnguyen311299.github.io/' target='_blank'>Hung Nguyen</a>
    ·
    <a href='https://www.linkedin.com/in/le-dinh-an/' target='_blank'>An Le</a>
    ·
    <a href='https://jacobsschool.ucsd.edu/people/profile/truong-q-nguyen' target='_blank'>Truong Nguyen</a>
    <br>
    Video Processing Lab, University of California San Diego
    <br>
    EUSIPCO 2026
  </p>
</p>
<p align="center">
  <a href='https://arxiv.org/abs/2602.14199'>
    <img src='https://img.shields.io/badge/arXiv-2602.14199-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a>
  <a href='https://arxiv.org/pdf/2602.14199'>
    <img src='https://img.shields.io/badge/Paper-PDF-yellow?style=flat&logo=arXiv&logoColor=yellow'></a>
  <a href='https://hungnguyen311299.github.io/projects/autoopti3dgsplus/'>
    <img src='https://img.shields.io/badge/Project-Page-green?style=flat&logo=Google%20chrome&logoColor=green'></a>
</p>

<p align="center">
<h1 align="center"><strong>From Coarse to Fine: Learnable Discrete Wavelet Transforms for Efficient 3D Gaussian Splatting</strong></h1>
  <p align="center">
    <a href='https://hungnguyen311299.github.io/' target='_blank'>Hung Nguyen</a>
    ·
    <a href='https://www.linkedin.com/in/le-dinh-an/' target='_blank'>An Le</a>
    ·
    <a href='https://blarklee.github.io/' target='_blank'>Runfa Li</a>
    ·
    <a href='https://jacobsschool.ucsd.edu/people/profile/truong-q-nguyen' target='_blank'>Truong Nguyen</a>
    <br>
    Video Processing Lab, University of California San Diego
    <br>
    ICCV Workshop 2025
  </p>
</p>
<p align="center">
  <a href='https://arxiv.org/abs/2506.23042'>
    <img src='https://img.shields.io/badge/arXiv-2506.23042-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a>
  <a href='https://arxiv.org/pdf/2506.23042'>
    <img src='https://img.shields.io/badge/Paper-PDF-yellow?style=flat&logo=arXiv&logoColor=yellow'></a>
  <a href='https://hungnguyen311299.github.io/projects/autoopti3dgs/'>
    <img src='https://img.shields.io/badge/Project-Page-green?style=flat&logo=Google%20chrome&logoColor=green'></a>
</p>

## Environment

```sh
git clone --recursive https://github.com/hungnguyen311299/AutoOpti3DGS.git
cd AutoOpti3DGS
conda create -n autoopti3dgs python=3.11 -y
conda activate autoopti3dgs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation   # compiles the CUDA submodules (needs nvcc matching PyTorch's CUDA)
```

## Data

These commands download LLFF, Mip-NeRF 360, and the initial point clouds of the sparse input views released by DropGaussian:

```sh
mkdir data
wget -O data/llff.zip https://www.kaggle.com/api/v1/datasets/download/arenagrenade/llff-dataset-full
wget -O data/360_v2.zip http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
gdown --folder https://drive.google.com/drive/folders/1P3I9m_HU0jF50qwxIIhXhegOVk-kihdI -O data
unzip data/llff.zip -d data && mv data/nerf_llff_data data/llff
unzip data/360_v2.zip -d data/mip360
unzip data/nerf_llff_data.zip -d data/llff && unzip data/mipnerf360.zip -d data/mip360
```

## Run

```sh
bash run.sh 3dgs           # 3DGS
bash run.sh opti3dgs       # Opti3DGS (opti3dgs_no_dropout: without dropout)
bash run.sh autoopti3dgs   # AutoOpti3DGS, our ICCV Workshop 2025 method
bash run.sh ours           # our EUSIPCO 2026 method
```

Each command trains every scene (8 from LLFF, 7 from Mip-NeRF 360) and prints the mean test metrics for each dataset.
To run a single dataset, add `llff` or `mip360`, for example `bash run.sh ours llff`. Outputs go to
`output/<dataset>/<scene>/<method>/`. Finished scenes are skipped when you run the script again.

## Results

Training time is per scene, on one RTX 4090.

**LLFF (3 input views)**

| Method | PSNR | SSIM | LPIPS | Gaussians | Time (s) |
|---|---|---|---|---|---|
| 3DGS | 20.32 | 0.706 | 0.196 | 271K | 57 |
| Opti3DGS (with dropout) | 20.22 | 0.692 | 0.204 | 260K | 55 |
| Opti3DGS (without dropout) | 19.53 | 0.658 | 0.227 | 243K | 52 |
| AutoOpti3DGS | 20.34 | 0.699 | 0.214 | 223K | 60 |
| Ours | 20.28 | 0.685 | 0.224 | 217K | 66 |

**Mip-NeRF 360 (12 input views)**

| Method | PSNR | SSIM | LPIPS | Gaussians | Time (s) |
|---|---|---|---|---|---|
| 3DGS | 19.22 | 0.564 | 0.348 | 685K | 98 |
| Opti3DGS | 19.06 | 0.551 | 0.358 | 602K | 89 |
| AutoOpti3DGS | 19.32 | 0.554 | 0.374 | 583K | 94 |
| Ours | 19.28 | 0.550 | 0.377 | 529K | 100 |

## Citation

```bibtex
@inproceedings{nguyen2026learnable,
  title     = {Learnable Multi-level Discrete Wavelet Transforms for 3D Gaussian Splatting Frequency Modulation},
  author    = {Nguyen, Hung and Le, An and Nguyen, Truong},
  booktitle = {European Signal Processing Conference (EUSIPCO)},
  year      = {2026}
}

@inproceedings{nguyen2025coarse,
  title     = {From Coarse to Fine: Learnable Discrete Wavelet Transforms for Efficient 3D Gaussian Splatting},
  author    = {Nguyen, Hung and Le, An and Li, Runfa and Nguyen, Truong},
  booktitle = {IEEE/CVF International Conference on Computer Vision Workshops (ICCVW)},
  pages     = {3170--3179},
  year      = {2025},
  doi       = {10.1109/ICCVW69036.2025.00331}
}
```
