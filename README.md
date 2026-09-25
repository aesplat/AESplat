<div align="center">

<h1>
<img src="assets/icon.png" alt="AESplat" width="72" style="vertical-align: middle; margin-right: 12px;"/>AESplat: Advancing Pose-free Feed-forward 3D Gaussian Splatting via Decoupled Appearance Modeling
</h1>

[🌐 Project Page](https://aesplat.github.io) | [🤗 Model Weights](https://huggingface.co/aesplat/AESplat_ckeckpoints/tree/main) | [📄 Paper](https://arxiv.org/abs/2508.01171)

<br>

<img src="assets/teaser.png" alt="AESplat teaser" width="100%"/>

</div>

## 🚀 What Makes AESplat Special?

**AESplat** is a pose-free feed-forward 3DGS framework that shifts from a **unified** appearance modeling paradigm to a **decoupled** one, substantially improving rendering quality. It stands out with:

- **🔀 Unified → Decoupled**: Revisits Gaussian appearance through the lens of spherical harmonics (SH), modeling view-independent and view-dependent appearance with tailored strategies instead of predicting all SH coefficients uniformly.
- **🎨 Efficient Decoupled Appearance Modeling**: Zeroth-order SH (view-independent) is derived from input images without training via **I2DC**; higher-order SH (view-dependent) is predicted by a shallow MLP conditioned on two 3D-aware inductive biases, **GVSRE** and **WCM**.
- **📈 SOTA Rendering Quality**: Consistently outperforms both pose-free and pose-required feed-forward 3DGS methods—e.g., **+0.8 dB** PSNR over NAS3R and **+1.1 dB** over DepthSplat on RealEstate10K—with strong zero-shot generalization to ACID, DL3DV, and ScanNet++.

## 🏗️ Training Framework

Training uses **PyTorch** and a **CUDA** Gaussian rasterizer. The encoder is initialized from a pretrained **VGGT** backbone.

### 💻 Environment

- **Python**: 3.11
- **PyTorch**: 2.5.1 with CUDA 12.1
- **Conda** for environment setup
- **C++ compiler** compatible with the PyTorch CUDA extension (`diff-gaussian-rasterization`)

> **Note**: Install the rasterizer with `--no-build-isolation` so it builds against the PyTorch in this environment.

## 🚀 Quick Start

### 📥 Clone the Repository

```bash
git clone https://github.com/aesplat/AESplat.git
cd AESplat
```

### ⚙️ Environment Setup

```bash
conda create -n aesplat python=3.11 -y
conda activate aesplat
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt --no-build-isolation
pip install -e submodules/diff-gaussian-rasterization --no-build-isolation
```

### 🤗 Checkpoints

Place the weights in `checkpoints/`.

| Checkpoint | Resolution | Trained on | Views | Use it for |
| --- | :---: | --- | :---: | --- |
| [`AESplat_RE10K.ckpt`](https://huggingface.co/aesplat/AESplat_ckeckpoints/resolve/main/AESplat_RE10K.ckpt) | 224×224 | RealEstate10K | 2 | RealEstate10K, and zero-shot ACID / DL3DV / ScanNet++ |
| [`AESplat_ACID.ckpt`](https://huggingface.co/aesplat/AESplat_ckeckpoints/resolve/main/AESplat_ACID.ckpt) | 224×224 | ACID | 2 | In-domain ACID |

### 📂 Dataset Organization

Preparation details are in [DATASETS.md](DATASETS.md). The expected layout is:

```bash
datasets/
├── re10k/
│   ├── train/
│   └── test/
├── acid/
│   ├── train/
│   └── test/
└── dl3dv/
    ├── train/
    └── test/
```

Override the default roots when your data lives somewhere else:

```bash
dataset.re10k.roots=[YOUR_RE10K_OR_ACID_PATH]
dataset.dl3dv.roots=[YOUR_DL3DV_PATH]
dataset.scannetpp.roots=[YOUR_SCANNETPP_PATH]
```

## 🎯 Training & Evaluation

### ⚡ Train on RealEstate10K

2 views, 224×224:

```bash
python -m src.main +experiment=aesplat/re10k \
    wandb.mode=online wandb.name=aesplat_re10k
```

### 🎨 Train on ACID

2 views, 224×224:

```bash
python -m src.main +experiment=aesplat/acid \
    wandb.mode=online wandb.name=aesplat_acid \
    dataset.re10k.roots=[YOUR_ACID_PATH]
```

### 📊 Evaluate on RealEstate10K

```bash
python -m src.main +experiment=aesplat/re10k mode=test wandb.name=re10k \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_re10k.json \
    checkpointing.load=./checkpoints/AESplat_RE10K.ckpt \
    test.save_image=false test.save_video=false test.align_pose=false
```

### 📊 Evaluate on ACID

```bash
python -m src.main +experiment=aesplat/acid mode=test wandb.name=acid \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
    dataset.re10k.roots=[YOUR_ACID_PATH] \
    checkpointing.load=./checkpoints/AESplat_ACID.ckpt \
    test.save_image=false test.save_video=false test.align_pose=false
```

### 🌍 Cross-dataset Generalization

These runs load `AESplat_RE10K.ckpt` and evaluate zero-shot.

**RealEstate10K → ACID**

```bash
python -m src.main +experiment=aesplat/acid mode=test wandb.name=re10k_acid \
    dataset/view_sampler@dataset.re10k.view_sampler=evaluation \
    dataset.re10k.view_sampler.index_path=assets/evaluation_index_acid.json \
    dataset.re10k.roots=[YOUR_ACID_PATH] \
    checkpointing.load=./checkpoints/AESplat_RE10K.ckpt \
    test.save_image=false test.save_video=false test.align_pose=false
```

**RealEstate10K → DL3DV**

```bash
python -m src.main +experiment=aesplat/dl3dv mode=test wandb.name=dl3dv \
    dataset/view_sampler@dataset.dl3dv.view_sampler=evaluation \
    dataset.dl3dv.view_sampler.index_path=assets/evaluation_index_dl3dv.json \
    checkpointing.load=./checkpoints/AESplat_RE10K.ckpt \
    test.save_image=false test.save_video=false test.align_pose=false
```

**RealEstate10K → ScanNet++**

```bash
python -m src.main +experiment=aesplat/scannetpp mode=test wandb.name=scannetpp \
    dataset/view_sampler@dataset.scannetpp.view_sampler=evaluation \
    dataset.scannetpp.view_sampler.index_path=assets/evaluation_index_scannetpp.json \
    checkpointing.load=./checkpoints/AESplat_RE10K.ckpt \
    test.save_image=false test.save_video=false test.align_pose=false
```

## 🎥 Camera Conventions

We follow the [pixelSplat](https://github.com/dcharatan/pixelsplat) camera system.

| | Convention |
| --- | --- |
| Intrinsics | Normalized. Row 1 is divided by image width, row 2 by image height. |
| Extrinsics | OpenCV camera-to-world: **+X** right, **+Y** down, **+Z** into the screen. |

## 🎯 Quick Facts

| | AESplat |
| --- | --- |
| Ground-truth poses | **Not required** |
| Inference | **Single forward pass** |
| Outputs | 3D Gaussians and camera poses |
| Training resolution | **224×224**, 2 views |
| Zero-shot evaluation | ACID, DL3DV, ScanNet++ |

## 🙏 Acknowledgements

This project is built upon [SPFSplatV2](https://github.com/ranrhuang/SPFSplatV2), [SPFSplat](https://github.com/ranrhuang/SPFSplat), [NoPoSplat](https://github.com/cvg/NoPoSplat), [pixelSplat](https://github.com/dcharatan/pixelsplat), [VGGT](https://github.com/facebookresearch/vggt), [DUSt3R](https://github.com/naver/dust3r), and [CroCo](https://github.com/naver/croco). We extend our gratitude to all the authors for their outstanding contributions and excellent repositories!

## Citation

If you find this repo useful, please cite:

```bibtex
@article{ren2025aesplat,
  title={AESplat: Advancing Pose-free Feed-forward 3D Gaussian Splatting via Decoupled Appearance Modeling},
  author={Ren, Shiwei and Liu, Zhiang and Fang, Yongchun and Chen, Hongwei},
  journal={arXiv preprint arXiv:2508.01171},
  year={2025}
}
```

---

**⭐ If AESplat helps your research, please consider starring this repository!**

*AESplat: Advancing Pose-free Feed-forward 3D Gaussian Splatting via Decoupled Appearance Modeling*
