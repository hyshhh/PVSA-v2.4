# Jetson AGX Orin deployment (isolated)

This folder is deployment-only. It does not replace the repository's original training or evaluation entry points.

- **Training server:** keep using the original `tools/train.py` and any original config under `configs-h/`, including the BiFormer/Swin/ViT comparison configs. Train on the RTX 3090 server and save the checkpoint.
- **Edge box:** copy the checkpoint to AGX Orin, compile the custom `sm_87` CUDA extension, then run this folder's CUDA Graph inference command.

The deploy runner requires the exact config that created the checkpoint. It sets the model backend to `cuda`, prewarms a fixed image size, captures one CUDA Graph, and replays it for each input image. Strict mode rejects route-kernel fallback rather than silently using the training/PyTorch route.

## 1. Jetson prerequisites

Use Ubuntu 20.04 with JetPack 5.x. Install `python3-venv`, `python3-opencv`, a C++ compiler, and the NVIDIA-compatible PyTorch wheel for that JetPack **before** running setup. Do not overwrite the Jetson PyTorch with a generic PyPI wheel. The extension is compiled for Orin compute capability 8.7.

From the repository root:

```bash
bash deploy/orin/orin.sh setup
```

To rebuild only the extension:

```bash
bash deploy/orin/orin.sh build
```

## 2. Train on the 3090 server

Use the repository's original training method/config, for example:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py \
  --work-dir work_dirs/PVSA
```

Comparison-model training configs remain under `configs-h/compare/`; their model implementations remain under `mmseg/models/backbones/compare/`. Other original project configs and custom train options are retained. Training uses the differentiable PyTorch path; the custom CUDA extension is inference-only.

Copy the selected checkpoint and the matching config to the Orin box. Example:

```bash
scp work_dirs/PVSA/epoch_200.pth lab622@orin:/home/lab622/PVSA/checkpoints/model.pth
```

## 3. Run CUDA Graph inference on Orin

Run from the repository root and pass the **same model config** used for training:

```bash
bash deploy/orin/orin.sh infer \
  --config configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py \
  --checkpoint /home/lab622/PVSA/checkpoints/model.pth \
  --input /home/lab622/PVSA/images \
  --output /home/lab622/PVSA/masks
```

Optional static input dimensions (default 256x256):

```bash
bash deploy/orin/orin.sh infer \
  --config configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py \
  --checkpoint /home/lab622/PVSA/checkpoints/model.pth \
  --input /home/lab622/PVSA/images \
  --output /home/lab622/PVSA/masks \
  --height 224 --width 224
```

The script accepts one image or a directory, saves class-index PNG masks, and reports the end-to-end throughput. Input images are resized to the fixed graph dimensions, and masks are resized back to each image's original resolution.

## Separation

```text
tools/train.py                 original train entry point (3090 server)
configs-h/                     original training/config matrix, including comparisons
mmseg/models/backbones/        original PVSA and comparison model implementations
mmseg/ops/topp_flash/          shared custom CUDA source

deploy/orin/                   Orin-only setup/build/inference scripts
```
