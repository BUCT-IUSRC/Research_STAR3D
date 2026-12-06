# STAR3D: Spatio-Temporal Adaptive Representation Regulation for Temporal Multi-Modal 3D Object Detection

Tianyu Shen*, Zhiqi Zhang*, Zhihan Fu, Guanlin Li, Sifan Xiang, Rui Wu, Jian Wang†

\* Equal contribution. † Corresponding author.

This repository accompanies STAR3D, a framework for temporal LiDAR-camera 3D object detection in autonomous driving.

## Framework Overview

STAR3D improves the reliability of object representations during cross-modal fusion and temporal propagation. It introduces two complementary components:

- **Fusion-oriented Geometric Query Refinement (FGQR)** selects informative geometric tokens and refines LiDAR object queries before multi-modal fusion.
- **Motion-consistent Temporal Dependency Regulation (MTDR)** uses short-term motion consistency and long-term category-level motion statistics to regulate temporal representations during training.

The framework is evaluated on the nuScenes and Argoverse 2 benchmarks.

![STAR3D framework overview](assets/framework.png)

## Install

### Environment

The current implementation uses Linux, Python 3.8, PyTorch 1.11.0, and CUDA 11.3. Run the following commands from the repository root after the code is released.

Create a Conda environment and install PyTorch:

```bash
conda create -n star3d python=3.8.10 -y
conda activate star3d
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
```

Install the OpenMMLab dependencies:

```bash
pip install mmcv-full==1.6.1 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
pip install mmcls==0.23.2 mmdet==2.25.1 mmsegmentation==0.28.0
pip install mmdet3d==1.0.0rc4
```

Install additional dependencies:

```bash
pip install nuscenes-devkit==1.1.11 av2 refile==0.4.1
pip install spconv-cu113==2.3.6
pip install flash-attn==1.0.2
pip install torch-scatter==2.1.2 \
  -f https://data.pyg.org/whl/torch-1.11.0+cu113.html
pip install git+https://github.com/Abyssaledge/TorchEx.git
```

CUDA-dependent packages require a compatible CUDA toolkit and compiler. The commands above are based on the existing research environment; a complete installation check will accompany the public code release.

### Dataset

**nuScenes.** Download the dataset from the [official nuScenes website](https://www.nuscenes.org/nuscenes), including the camera images, LiDAR point clouds, annotations, and maps. Prepare the temporal information files using the dataset conversion tools provided with the code. The expected directory structure is:

```text
data/nuscenes/
├── maps/
├── samples/
├── sweeps/
├── v1.0-trainval/
├── v1.0-test/
├── nuscenes2d_temporal_infos_train_new.pkl
└── nuscenes2d_temporal_infos_val_new.pkl
```

Set `data_root` and the annotation paths in the configuration file to match your local dataset directory.

**Argoverse 2.** Download the Sensor Dataset from the [official Argoverse website](https://www.argoverse.org/av2.html). Data preparation follows the Argoverse 2 pipeline used by [MV2DFusion](https://arxiv.org/abs/2408.05945) and [Far3D](https://github.com/megvii-research/Far3D). Dataset-specific configurations are located under `projects/configs/argo/` in the research implementation.

### Pretrained Weights

Place the pretrained image and LiDAR backbone weights in `weights/` and update their paths in the configuration. The nuScenes example below references:

```text
weights/
├── fsdv2-converted.pth
└── mask_rcnn_r50_fpn_1x_nuim_20201008_195238-e99f5182.pth
```

Backbone preparation and checkpoint conversion details will be provided with the code release.

## Run

The following examples use the original nuScenes training configuration recorded in the model checkpoint, with a ResNet-50 image backbone and an FSDv2 LiDAR backbone. Its filename retains the development naming convention. The source files and checkpoints referenced here are not included in the current README-only release.

### Training

Train on four GPUs:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
CONFIG=projects/configs/nusc/mv2dfusion-fsd_freeze-r50_1600_gridmask-ep24_nusc_mix_s+l.py

bash tools/dist_train.sh "$CONFIG" 4 --work-dir work_dirs/star3d
```

The training configuration uses `num_gpus = 4`, `batch_size = 2` (eight samples in total), and `num_iters_per_epoch = 3516` for 24 epochs.

Training logs and checkpoints are saved under `work_dirs/star3d/`.

### Evaluation

Evaluate a trained checkpoint on the nuScenes validation set:

```bash
export CUDA_VISIBLE_DEVICES=0
CONFIG=projects/configs/nusc/mv2dfusion-fsd_freeze-r50_1600_gridmask-ep24_nusc_mix_s+l.py

bash tools/dist_test.sh "$CONFIG" work_dirs/star3d/latest.pth 1 --eval bbox
```

The nuScenes evaluation reports mean Average Precision (mAP), nuScenes Detection Score (NDS), and the associated detection error metrics.

For additional command-line options:

```bash
python tools/train.py --help
python tools/test.py --help
```

## Publication

Publication details and the BibTeX entry will be added when available.

## Acknowledgements

Our implementation builds upon MV2DFusion and the open-source ecosystems of [MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [SST](https://github.com/tusen-ai/SST), and [Far3D](https://github.com/megvii-research/Far3D). We thank their authors for making their work available.


