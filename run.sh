#!/usr/bin/env bash
# Run one method on every benchmark scene and print the mean test metrics.
#   bash run.sh <3dgs|opti3dgs|autoopti3dgs|ours> [llff|mip360]      (default: both datasets)
# LLFF uses 3 input views and Mip-NeRF 360 uses 12, both at 1/8 resolution. All methods are trained for 10K
# iterations with DropGaussian's sparse-view settings.
# Outputs go to output/<dataset>/<scene>/<method>/. Finished scenes are skipped, so the script can be re-run.
set -euo pipefail
cd "$(dirname "$0")"
METHOD=${1:?usage: bash run.sh <3dgs|opti3dgs|autoopti3dgs|ours> [llff|mip360]}
DATASETS=${2:-llff mip360}
LLFF=${LLFF:-fern flower fortress horns leaves orchids room trex}
MIP360=${MIP360:-bicycle bonsai counter garden kitchen room stump}
run() { echo "[$(date +%T)] $*"; "$@"; }

run_scene() {  # run_scene <dataset> <scene>
    local M=output/$1/$2/$METHOD ARGS
    case $1 in
        llff)   ARGS="--n_views 3 --densify_grad_threshold 0.0001 --densification_interval 500" ;;
        mip360) ARGS="--n_views 12 --densify_grad_threshold 0.0002 --densification_interval 200" ;;
    esac
    # the paper's Opti3DGS results on LLFF are without DropGaussian's dropout
    if [[ $METHOD == opti3dgs && $1 == llff ]]; then ARGS+=" --drop_rate 0"; fi

    [[ -f $M/stats.json ]]   || run python train.py -s data/$1/$2 -m $M --method $METHOD $ARGS
    [[ -f $M/results.json ]] || run python render.py -m $M
}

for DATASET in $DATASETS; do
    case $DATASET in
        llff)   SCENES=$LLFF ;;
        mip360) SCENES=$MIP360 ;;
        *) echo "unknown dataset: $DATASET"; exit 1 ;;
    esac
    for SCENE in $SCENES; do run_scene $DATASET $SCENE; done
    python - $METHOD $DATASET $SCENES <<'EOF'
import json, sys
method, dataset, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
r = [json.load(open(f"output/{dataset}/{s}/{method}/results.json")) for s in scenes]
mean = {k: sum(x[k] for x in r) / len(r) for k in r[0]}
print(f"{method} on {dataset} ({len(r)} scenes): PSNR {mean['PSNR']:.2f} / SSIM {mean['SSIM']:.3f} / LPIPS {mean['LPIPS']:.3f}, "
      f"{mean['gaussians'] / 1000:.0f}K Gaussians, {mean['seconds']:.0f} s")
EOF
done
