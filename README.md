# SiDF-SR: Single-Image Depth Fusion for DEM Super-Resolution

This repository contains the PyTorch implementation of **SiDF-SR**, a two-stage framework for natural-terrain DEM super-resolution. The released configuration follows the manuscript: four directional Depth Anything V2 predictions are high-pass processed and concatenated with Sentinel-2 RGB imagery to form a 7-channel conditional input. A conditional diffusion module refines the terrain-depth prior, which is then fused with an upsampled low-resolution DEM through difference-based residual reconstruction.

## Repository scope

The repository contains the core training, inference, high-pass preprocessing, model, and data-split code. It does not contain source imagery, DEMs, generated depth maps, checkpoints, or manuscript result files.

## Environment

The implementation was developed with Python 3.8, PyTorch 1.10, CUDA 11.3/11.4, and the OpenMMLab stack listed in `requirements.txt`. Install a PyTorch build matching the local CUDA version before installing `mmcv-full`.

```bash
pip install -r requirements.txt
```

## Data layout

Set `DATA_DIR` to a directory with the following structure. The sample names must match `data_json/dem_data.json`, while `data_json/norm_config.json` provides the per-tile normalization statistics used during training and inference.

```text
DATA_DIR/
├── Sen_Q1_1_stretch/                 # Sentinel-2 RGB images
├── cop/                              # resampled low-resolution COP DEMs
├── dem_10m/                          # 10 m HR DEM references
├── Depth_Sen_Q1_1_0/                 # Depth Anything V2, 0 degrees
├── Depth_Sen_Q1_1_90/                # Depth Anything V2, 90 degrees
├── Depth_Sen_Q1_1_180/               # Depth Anything V2, 180 degrees
├── Depth_Sen_Q1_1_270/               # Depth Anything V2, 270 degrees
├── Depth_Sen_Q1_1_0_highpass/
├── Depth_Sen_Q1_1_90_highpass/
├── Depth_Sen_Q1_1_180_highpass/
└── Depth_Sen_Q1_1_270_highpass/
```

The four original depth directories are produced by rotating each input image by 0, 90, 180, and 270 degrees, running Depth Anything V2 independently, and rotating the resulting maps back to the original orientation. Create the high-pass directories with:

```bash
python preprocess_highpass.py --data_root /path/to/DATA_DIR
```

The released preprocessing uses a Gaussian kernel size of 15 and sigma of 3.0, followed by per-image min-max normalization.

## Training

The manuscript configuration uses Adam with a learning rate of 0.001, batch size 4, and 200 epochs. It jointly optimizes the diffusion refinement and residual-fusion stages from scratch.

```bash
DATA_DIR=/path/to/DATA_DIR \
EXPERIMENT_DIR=./experiments \
bash train_sidf_sr.sh
```

The training script saves chronological checkpoints and retains the final two to support resumption. It does **not** evaluate the test split during training and does **not** select a checkpoint using test-set MAE. The fixed final checkpoint from the stated schedule is `model_00200.pt`.

## Test inference

Evaluate the fixed final checkpoint once on the independent 240-tile test split:

```bash
DATA_DIR=/path/to/DATA_DIR \
CKPT=./experiments/<timestamp>_sidf_sr/model_00200.pt \
OUT_DIR=./test_results/sidf_sr \
bash test_sidf_sr.sh
```

The script writes physically scaled per-tile DEM predictions, `test_metrics.csv`, and `test_summary.txt`.

## Attribution

The conditional diffusion design was adapted from [DiffusionDepth](https://github.com/duanyiqun/DiffusionDepth). The repository also includes components originating from the corresponding OpenMMLab and NLSPN-based code dependencies. Please cite the SiDF-SR manuscript when using this implementation and comply with the licenses of the upstream projects.

## License

A project license has not yet been selected for this release. Before making a public repository available, add a license compatible with the upstream code dependencies.
