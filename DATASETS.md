# Datasets

## Training datasets

For training, we mainly use [RealEstate10K](https://google.github.io/realestate10k/index.html) and [ACID](https://infinite-nature.github.io/). We convert the original datasets to pytorch chunk files that can be loaded directly by this codebase.

Expected folder structure:

```
├── datasets
│   ├── re10k
│   │   ├── train
│   │   │   ├── 000000.torch
│   │   │   ├── ...
│   │   │   └── index.json
│   │   └── test
│   │       ├── 000000.torch
│   │       ├── ...
│   │       └── index.json
│   ├── acid
│   │   ├── train
│   │   │   ├── 000000.torch
│   │   │   ├── ...
│   │   │   └── index.json
│   │   └── test
│   │       ├── 000000.torch
│   │       ├── ...
│   │       └── index.json
│   ├── dl3dv
│   │   └── test
│   │       ├── 000000.torch
│   │       ├── ...
│   │       └── index.json
│   └── scannetpp
│       └── test
│           ├── 000000.torch
│           ├── ...
│           └── index.json
```

By default, we assume the datasets are placed in `datasets/re10k`, `datasets/acid`, `datasets/dl3dv`, and `datasets/scannetpp`. Otherwise specify the path with `dataset.DATASET_NAME.roots=[YOUR_DATASET_PATH]` in the running script.

Note: ACID shares the RealEstate10K dataloader, so use `dataset.re10k.roots=[YOUR_ACID_PATH]` when training or evaluating on ACID.

### RealEstate10K and ACID

For experiments on RealEstate10K and ACID, we train and evaluate at **224×224** resolution. Data preparation primarily follows [pixelSplat](https://github.com/dcharatan/pixelsplat) and [MVSplat](https://github.com/donydchen/mvsplat).

Please refer to [here](https://github.com/dcharatan/pixelsplat?tab=readme-ov-file#acquiring-datasets) for acquiring the processed 360p dataset (360×640 resolution). ACID is prepared in the same chunk format.

## Generalization / test-only datasets

We evaluate zero-shot generalization of RealEstate10K-trained models on **ACID**, **DL3DV**, and **ScanNet++**.

### ACID

Use the ACID test split prepared above. Load a RealEstate10K checkpoint and point `dataset.re10k.roots` to the ACID path (see the cross-dataset commands in the README).

### DL3DV

We use [DL3DV](https://github.com/DL3DV-10K/Dataset) for zero-shot generalization testing (test split only). Download the [DL3DV-480p](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) dataset (270×480 resolution), then convert it with [src/scripts/convert_dl3dv_train.py](src/scripts/convert_dl3dv_train.py) and generate `index.json` with [src/scripts/generate_dl3dv_index.py](src/scripts/generate_dl3dv_index.py).

Please update the dataset paths in those processing scripts before running.

### ScanNet++

We follow [NoPoSplat](https://github.com/cvg/NoPoSplat) to test on ScanNet++. You can download processed ScanNet++ datasets from [here](https://drive.google.com/file/d/1bmkNjXuWLhAOkf-6liS0yyARCybZyQSE/view?usp=sharing).
