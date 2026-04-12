# DiffTR-Flow3D Usage Guide

> A diffusion-based generative framework for 3D scene flow estimation in multi-frame particle tracking

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Environment Setup](#2-environment-setup)
3. [Dataset Preparation](#3-dataset-preparation)
4. [Project Structure](#4-project-structure)
5. [Model Architecture](#5-model-architecture)
6. [Training Guide](#6-training-guide)
7. [Evaluation and Inference](#7-evaluation-and-inference)
8. [Command-Line Arguments](#8-command-line-arguments)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Advanced Usage](#10-advanced-usage)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Project Overview

DiffTR-Flow3D is a generative AI framework for exploring diffusion dynamics from multi-frame particle tracking. It employs a conditional diffusion model to estimate 3D scene flow between consecutive frames of particle point clouds in fluid simulations.

### Key Features

- **3D Scene Flow Estimation**: Given two consecutive frames of particle point clouds, predicts the 3D displacement vector for each particle
- **Multi-frame Temporal Consistency**: Polynomial trajectory fitting via Ridge regression ensures consistency across multi-frame sequences
- **Efficient Inference**: DDIM accelerated sampling reduces diffusion steps from 20 to 2, achieving a 10x inference speedup
- **Dual Backbone Support**: Compatible with both DGCNN (default) and PointNet for point cloud feature extraction

### Technical Overview

**Training**: Noise is added to the ground-truth scene flow $d_0$ to produce $d_t = \sqrt{\bar{\alpha}_t}\, d_0 + \sqrt{1-\bar{\alpha}_t}\, \varepsilon$. The network learns to denoise the corrupted flow at each timestep.

**Inference**: Starting from random Gaussian noise, the network recovers the scene flow via DDIM reverse sampling in just 2 steps.

---

## 2. Environment Setup

### Hardware Requirements

| Item | Minimum | Recommended |
|------|---------|-------------|
| OS | Linux | Linux (Ubuntu 18.04+) |
| GPU | Single NVIDIA 16 GB+ | Two NVIDIA RTX 4090 GPUs |
| VRAM | 16 GB (batch_size=4) | 48 GB (batch_size=8, dual GPU) |
| RAM | 32 GB | 64 GB |

> **Note**: The paper reports experiments on two NVIDIA RTX 4090 GPUs. Full training (~500 epochs) takes approximately 100 hours on this hardware.

### Software Requirements

| Package | Version |
|---------|---------|
| Python | 3.8.19 |
| PyTorch | 1.10.1 |
| torchvision | 0.11.2 |
| torchaudio | 0.10.1 |
| CUDA | Compatible with PyTorch 1.10.1 (11.3 recommended) |
| Conda | Any version (recommended) |

### Installation Steps

**Step 1: Create and activate a Conda environment**

```bash
conda create -n difftr-flow3d python=3.8.19
conda activate difftr-flow3d
```

**Step 2: Install PyTorch**

```bash
conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 -c pytorch
```

**Step 3: Install remaining dependencies**

```bash
pip install -r requirements.txt
```

Key packages in `requirements.txt`:

| Package | Version | Purpose |
|---------|---------|---------|
| mmcv | 2.2.0 | Computer vision utilities |
| numba | 0.56.0 | JIT acceleration |
| opencv_python | 4.9.0.80 | Image processing |
| scikit_learn | 1.3.2 | Ridge regression (multi-frame polyfit) |
| scipy | 1.10.1 | Scientific computing |
| tqdm | 4.65.0 | Progress bars |
| wandb | 0.16.5 | Experiment tracking (optional) |
| tensorboard | 2.12.1 | Training visualization (optional) |
| numpy | 1.20.3 | Numerical computing |

**Verify installation**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# Expected output: 1.10.1  True
```

---

## 3. Dataset Preparation

### TR-Flow3D Dataset

TR-Flow3D is a synthetic fluid flow dataset containing six types of flow field simulations.

**Download**: [Figshare](https://figshare.com/articles/dataset/TR-Flow3D/27617541)

### Dataset Statistics

| Split | Samples |
|-------|---------|
| Training | 19,500 |
| Test | 1,950 |

### Directory Structure

After downloading, place the data under the `TR-Flow3D/` folder in the project root:

```
DiffTR-Flow3D/
└── TR-Flow3D/
    ├── TRAIN_beltrami.npz
    ├── TRAIN_channel.npz
    ├── TRAIN_isotropic1024coarse.npz
    ├── TRAIN_mhd1024.npz
    ├── TRAIN_transition_bl.npz
    ├── TRAIN_uniform.npz
    ├── ... (18 training files total)
    ├── TEST_beltrami.npz
    ├── TEST_channel.npz
    ├── TEST_isotropic1024coarse.npz
    ├── TEST_mhd1024.npz
    ├── TEST_transition_bl.npz
    ├── TEST_uniform.npz
    └── ... (18 test files total)
```

### Data Format

Each `.npz` file contains the following fields:

| Field | Shape | Description |
|-------|-------|-------------|
| `start_points` | `(N, 3)` | Particle positions at frame 0 (x, y, z) |
| `next_points_set` | `(9, N, 3)` | Particle positions at frames 1–9 |
| `flow_set` | `(9, N, 3)` | Ground-truth scene flow vectors for frames 0–8 |

N = 2048 particles per frame. Each sequence contains 10 frames (0–9) and 9 inter-frame flow fields.

### Flow Field Types

| Identifier | Flow Type |
|------------|-----------|
| `beltrami` | Beltrami helical flow |
| `channel` | Channel flow |
| `isotropic1024coarse` | Isotropic turbulence |
| `mhd1024` | Magnetohydrodynamics (MHD) |
| `transition_bl` | Boundary layer transition |
| `uniform` | Uniform flow |

---

## 4. Project Structure

```
DiffTR-Flow3D/
├── difftr_flow3d_main.py          # Main entry point: training / evaluation orchestrator
├── utils.py                       # Evaluation metric utilities
├── requirements.txt               # Python dependency list
│
├── models/                        # Model definitions
│   ├── difftr_flow3d.py           # Core model (DiffTR_Flow3D)
│   ├── backbone.py                # Point cloud feature backbones (DGCNN / PointNet)
│   ├── transformer.py             # Transformer modules (Point Transformer & Global Transformer)
│   └── matching.py                # Feature matching and motion estimation (global & self-correlation)
│
├── denoising_diffusion_pytorch/
│   └── denoising_diffusion_pytorch.py  # Gaussian diffusion forward/reverse process (GaussianDiffusion)
│
├── datasetloader/
│   └── datasets.py                # TR-Flow3D dataset loader
│
├── loss/
│   └── sceneflow_loss.py          # Robust regression loss function
│
├── TR-Flow3D/                     # Dataset folder (download manually)
│   ├── TRAIN_*.npz
│   └── TEST_*.npz
│
└── scripts/
    └── run.sh                     # Example training / evaluation scripts
```

---

## 5. Model Architecture

The DiffTR-Flow3D inference pipeline consists of the following stages:

```
Input point cloud pair [P_s; P_t]
         │
         ▼
[Eq. 7]  Backbone feature extraction (DGCNN / PointNet)
         │  F_s, F_t
         ▼
[Eq. 8]  Global correlation soft-matching → coarse scene flow D_c
         │
         ▼
[Eq. 9]  Self-correlation motion approximation → refined flow (handles occluded particles)
         │
         ▼
[Eq. 10] Point Transformer local correlation (neighborhood attention)
         │
         ▼
[Eq. 11] Global Transformer (self-attention + cross-attention)
         │
         ▼
Final scene flow prediction D_est
```

The full model contains **9.28 million parameters**.

### 5.1 Backbone Networks (backbone.py)

**DGCNN (default)**

- Builds a dynamic graph with $k=16$ nearest neighbors
- 5 graph convolution layers (LeakyReLU + BatchNorm)
- Multi-scale features concatenated and projected to 128 dimensions

**PointNet**

- 5 Conv1d layers (3→64→64→64→128→output)
- Global context modeling without neighbor dependency
- Suitable for memory-constrained settings

### 5.2 Diffusion Model (denoising_diffusion_pytorch.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `timesteps` | 20 | Number of training diffusion steps |
| `sampling_timesteps` | 2 | DDIM inference steps |
| `beta_schedule` | `cosine` | Noise schedule type |
| `objective` | `pred_x0` | Prediction target (predict denoised $x_0$) |
| `ddim_sampling_eta` | 0.0 | DDIM stochasticity (0 = deterministic sampling) |

### 5.3 Multi-frame Consistency (Polyfit)

At test time, for each 10-frame sequence:

1. Independently predict scene flow for each pair of adjacent frames
2. Fit a polynomial trajectory per particle via Ridge regression (Eq. 13)
3. Use the fitted trajectory as the initial condition for the next frame's reverse diffusion, improving temporal consistency

---

## 6. Training Guide

### Basic Training Commands

**Single GPU**

```bash
CUDA_VISIBLE_DEVICES=0 python difftr_flow3d_main.py \
    --train_dataset TR-Flow3D \
    --val_dataset TR-Flow3D \
    --lr 4e-5 \
    --train_batch_size 4 \
    --num_epochs 500 \
    --result_dir results
```

**Dual GPU (recommended)**

```bash
CUDA_VISIBLE_DEVICES=0,1 python difftr_flow3d_main.py \
    --train_dataset TR-Flow3D \
    --val_dataset TR-Flow3D \
    --lr 4e-5 \
    --train_batch_size 8 \
    --num_epochs 500 \
    --result_dir results
```

### Resuming from a Checkpoint

```bash
CUDA_VISIBLE_DEVICES=0,1 python difftr_flow3d_main.py \
    --train_dataset TR-Flow3D \
    --val_dataset TR-Flow3D \
    --lr 4e-5 \
    --train_batch_size 8 \
    --num_epochs 500 \
    --result_dir results \
    --resume results/checkpoints/model_best.pt
```

### Training Output

The following files are saved to `--result_dir` during training:

```
results/
├── checkpoints/
│   ├── model_best.pt      # Best checkpoint on the validation set
│   └── model_latest.pt    # Checkpoint from the most recent epoch
└── logs/                  # TensorBoard or WandB logs
```

### Recommended Hyperparameters

| Argument | Suggested Value | Notes |
|----------|-----------------|-------|
| `--lr` | `4e-5` | Learning rate used in the paper (OneCycleLR schedule; code default is `4e-4`) |
| `--train_batch_size` | `8` (dual GPU) / `4` (single GPU) | Per-GPU batch size |
| `--num_epochs` | `500` | Total training epochs (~100 hours on two RTX 4090s) |
| `--timesteps` | `20` | Training diffusion steps (do not change) |
| `--samplingtimesteps` | `2` | DDIM inference steps (do not change) |
| `--backbone` | `DGCNN` | Higher accuracy than PointNet |
| `--num_transformer_layers` | `14` | Affects accuracy and VRAM usage |

---

## 7. Evaluation and Inference

### Evaluating with a Pre-trained Model

1. Download the pre-trained weights `model_best.pt` from [Google Drive](https://drive.google.com/drive/folders/1zBdeqwQTmWd6gOKrgGV_n9yKe3iA24n4?usp=sharing)

2. Run evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python difftr_flow3d_main.py \
    --train_dataset TR-Flow3D \
    --val_dataset TR-Flow3D \
    --result_dir results \
    --resume model_best.pt \
    --eval
```

### Evaluation Output

After evaluation, per-flow-type metrics and global averages are printed to the terminal:

```
Flow type: beltrami   | EPE: 0.0xx | Acc_strict: xx.x% | Acc_relax: xx.x% | Outlier: x.x%
Flow type: channel    | EPE: 0.0xx | ...
...
Average               | EPE: 0.0xx | Acc_strict: xx.x% | Acc_relax: xx.x% | Outlier: x.x%
```

### Benchmark Performance

The following results are reported in the paper for the TR-Flow3D test set (multi-frame evaluation with polynomial trajectory fitting):

| Method | EPE (m) | Acc Strict (%) | Acc Relax (%) | Outliers (%) |
|--------|---------|----------------|---------------|--------------|
| DiffTR-Flow3D (multi-frame) | 0.00316 | 98.48 | 98.72 | 1.28 |

> Results are from Table 2 / Table 3 of the paper. Evaluation uses the `compute_epe2` function in `utils.py`, which applies the paper's relative-error-only definition for Acc Strict and Acc Relax.

### Inference Pipeline

1. **Initialization**: Load the pre-trained `GaussianDiffusion` + `DiffTR_Flow3D` model
2. **Data loading**: The test set returns full 10-frame sequences of shape `(10, N, 3)`
3. **Frame-by-frame inference**:
   - Concatenate adjacent frame pair `[P_s; P_t]` into shape `(B, 6, N)`
   - Call `diffusion.sample(pcs)` to run DDIM 2-step sampling and obtain the predicted flow
4. **Multi-frame post-processing (Polyfit)**:
   - Fit polynomial trajectories via Ridge regression across all 9 predicted flows
   - Use the fitted flow as the initial condition for the next frame's diffusion
5. **Metric computation**: Call functions in `utils.py` to compute EPE, Acc3d, etc.

---

## 8. Command-Line Arguments

Run `python difftr_flow3d_main.py --help` to list all arguments.

### Dataset Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--train_dataset` | str | `TR-Flow3D` | Training dataset name (only `TR-Flow3D` supported) |
| `--val_dataset` | str | `TR-Flow3D` | Validation dataset name |

### Training Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--lr` | float | `4e-4` | Initial learning rate (OneCycleLR schedule) |
| `--train_batch_size` | int | `24` | Training batch size |
| `--test_batch_size` | int | `12` | Validation / test batch size |
| `--num_epochs` | int | `100` | Total training epochs |
| `--resume` | str | `None` | Path to checkpoint for resuming training or evaluation |
| `--result_dir` | str | `results` | Directory for saving results |
| `--checkpoint_dir` | str | `checkpoints` | Subdirectory name for checkpoints |

### Diffusion Model Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--timesteps` | int | `20` | Forward diffusion steps (training noise schedule) |
| `--samplingtimesteps` | int | `2` | DDIM inference steps (fewer = faster; 2 is the optimal trade-off) |

### Model Architecture Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--backbone` | str | `DGCNN` | Point cloud backbone: `DGCNN` or `PointNet` |
| `--feature_channels` | int | `128` | Feature embedding dimension |
| `--ffn_dim_expansion` | int | `4` | FFN expansion factor in Transformer |
| `--num_transformer_pt_layers` | int | `1` | Number of Point Transformer local correlation layers |
| `--num_transformer_layers` | int | `14` | Number of global Transformer layers (main accuracy / VRAM trade-off) |

### Mode Arguments

| Argument | Type | Description |
|----------|------|-------------|
| `--eval` | flag | Evaluation-only mode; requires `--resume` |

### Configuration Examples

**High-accuracy configuration (sufficient VRAM)**

```bash
python difftr_flow3d_main.py \
    --backbone DGCNN \
    --num_transformer_layers 14 \
    --num_transformer_pt_layers 1 \
    --feature_channels 128 \
    --ffn_dim_expansion 4 \
    --timesteps 20 \
    --samplingtimesteps 2 \
    --train_batch_size 8
```

**Lightweight configuration (limited VRAM)**

```bash
python difftr_flow3d_main.py \
    --backbone PointNet \
    --num_transformer_layers 6 \
    --num_transformer_pt_layers 1 \
    --feature_channels 64 \
    --train_batch_size 4
```

---

## 9. Evaluation Metrics

`utils.py` provides the following standard scene flow evaluation metrics:

### EPE3D (End-Point Error)

$$\text{EPE3D} = \frac{1}{N} \sum_{i=1}^{N} \|D^{est}_i - D^{gt}_i\|_2$$

- Unit: meters (m)
- Lower is better
- Measures the mean L2 distance between predicted and ground-truth flow vectors

### Acc3d Strict

Percentage of points whose relative error is below 5%:

$$\frac{\|D^{est}_i - D^{gt}_i\|_2}{\|D^{gt}_i\|_2} < 5\%$$

- Higher is better (percentage)

### Acc3d Relax

Percentage of points whose relative error is below 10%:

$$\frac{\|D^{est}_i - D^{gt}_i\|_2}{\|D^{gt}_i\|_2} < 10\%$$

- Higher is better (percentage)

### Outliers

Percentage of points satisfying either condition:

$$\|D^{est}_i - D^{gt}_i\|_2 > 0.30\,\text{m} \quad \text{or} \quad \frac{\|D^{est}_i - D^{gt}_i\|_2}{\|D^{gt}_i\|_2} > 10\%$$

- Lower is better (percentage)

---

## 10. Advanced Usage

### 10.1 Using a Custom Dataset

To extend the framework to custom fluid data, modify `datasetloader/datasets.py`:

1. Create a new dataset class inheriting from `torch.utils.data.Dataset`
2. Ensure `__getitem__` returns the same format as `FluidflowDataset3D`:

Training split:
```python
{
    'pcs':     torch.Tensor,  # (2*N, 3)  two concatenated point cloud frames
    'flow_3d': torch.Tensor   # (N, 3)    ground-truth scene flow
}
```

Test split:
```python
{
    'pcs':       torch.Tensor,  # (T, N, 3)    T-frame point cloud sequence
    'flow_3d':   torch.Tensor,  # (T-1, N, 3)  ground-truth scene flow
    'filenames': str            # path to source .npz file
}
```

3. Register the new dataset name in the `build_train_dataset()` and `build_test_dataset()` factory functions.

### 10.2 Adjusting Diffusion Sampling Steps

```bash
# More inference steps (higher accuracy, slower)
python difftr_flow3d_main.py --samplingtimesteps 5 --eval --resume model_best.pt

# Fastest inference (1 step, slightly lower accuracy)
python difftr_flow3d_main.py --samplingtimesteps 1 --eval --resume model_best.pt
```

### 10.3 Experiment Tracking with WandB

WandB is already integrated in `difftr_flow3d_main.py` via `wandb.init()`. Log in before the first run:

```bash
wandb login
```

Then run any training command as usual — results are automatically uploaded to WandB.

### 10.4 TensorBoard Visualization

```bash
tensorboard --logdir results/logs
```

Open `http://localhost:6006` in a browser to view training curves.

### 10.5 Switching the Backbone

```bash
# PointNet (faster, slightly lower accuracy)
python difftr_flow3d_main.py --backbone PointNet ...

# DGCNN (default, higher accuracy)
python difftr_flow3d_main.py --backbone DGCNN ...
```

---

## 11. Troubleshooting

### Q1: CUDA Out of Memory

**Cause**: Batch size or model capacity exceeds available VRAM.

**Solutions**:
```bash
# Reduce batch size
--train_batch_size 4  # or lower

# Reduce Transformer depth
--num_transformer_layers 8

# Reduce feature dimension
--feature_channels 64

# Switch to a lighter backbone
--backbone PointNet
```

### Q2: Training Loss Does Not Decrease

**Possible cause**: Learning rate is too high.

**Suggestion**:
```bash
# Try a smaller learning rate
--lr 4e-5  # instead of 4e-4
```

### Q3: Dataset Files Not Found

**Checklist**:
1. Confirm the `TR-Flow3D/` directory is in the project root
2. Confirm `.npz` files follow the naming convention `TRAIN_*.npz` and `TEST_*.npz`
3. Verify the `root` parameter default in `datasetloader/datasets.py` is `'TR-Flow3D'`

### Q4: How to Monitor Training Progress

- **Terminal**: Loss and validation metrics are printed at the end of each epoch
- **TensorBoard**: `tensorboard --logdir results/logs`
- **WandB**: Run `wandb login` before training; results upload automatically

### Q5: Understanding the Evaluation Metrics

| Metric | Description | Direction |
|--------|-------------|-----------|
| EPE | Mean L2 distance between predicted and ground-truth flow (meters) | Lower is better |
| Acc_strict | % of points with relative error < 5% | Higher is better |
| Acc_relax | % of points with relative error < 10% | Higher is better |
| Outlier | % of points with EPE > 0.3 m or relative error > 10% | Lower is better |

### Q6: Running Single-Frame Inference with a Pre-trained Model

Load the weights and call the inference interface directly:

```python
import torch
from denoising_diffusion_pytorch.denoising_diffusion_pytorch import GaussianDiffusion
from models.difftr_flow3d import DiffTR_Flow3D

# Load model
model = DiffTR_Flow3D(backbone='DGCNN', channels=128)
diffusion = GaussianDiffusion(model, timesteps=20, sampling_timesteps=2)

checkpoint = torch.load('model_best.pt')
diffusion.load_state_dict(checkpoint['model'])
diffusion.eval().cuda()

# Prepare input: two point cloud frames each of shape (N, 3),
# concatenated and reshaped to (1, 6, N)
pcs = torch.cat([pc1, pc2], dim=-1).unsqueeze(0).cuda()  # (1, 6, N)

# Inference
with torch.no_grad():
    flow_pred = diffusion.sample(pcs)  # (1, 3, N)
```

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{
  title={{Generative AI models for exploring diffusion dynamics from multi-frame particle tracking}},
  author={Jianan Wei and Qiang Zhang and Hao Sun and Yi Yang and Wenguan Wang},
}
```

---

*Documentation version: 2026-04-12*
