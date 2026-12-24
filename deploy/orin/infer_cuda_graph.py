#!/usr/bin/env python3
"""Fixed-shape custom CUDA kernel + CUDA Graph inference.

Only the CUDA backend is accepted. There is deliberately no PyTorch fallback in
this deployment entry point: a fallback would make graph captures invalid and
hide an Orin deployment error.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.7')
os.environ.setdefault('PVSA_TOPP_FLASH_ARCH', '8.7')
os.environ.setdefault('PVSA_TOPP_FLASH_STRICT_CUDA', '1')
os.environ.setdefault('PVSA_TOPP_ROUTE_CUDA', '1')
os.environ.setdefault('PVSA_TOPP_FLASH_VERBOSE', '0')

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mmengine.config import Config
from mmengine.runner import load_checkpoint

from mmseg.registry import MODELS
from mmseg.utils import register_all_modules
from mmseg.models.utils.topp_flash_kernel import _load_cuda_extension


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_args():
    parser = argparse.ArgumentParser(description='PVSA custom CUDA Graph inference')
    parser.add_argument('--config', required=True, help='the exact model config used for training')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True, help='image file or image directory')
    parser.add_argument('--output', default='outputs/orin_masks')
    parser.add_argument('--height', type=int, default=224)
    parser.add_argument('--width', type=int, default=224)
    parser.add_argument('--warmup', type=int, default=3)
    return parser.parse_args()


def list_images(path: Path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    images = [p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not images:
        raise FileNotFoundError(f'no images found under {path}')
    return sorted(images)


def preprocess(path: Path, height: int, width: int, mean, std, device):
    image = Image.open(path).convert('RGB')
    original_size = (image.height, image.width)
    resampling = getattr(Image, 'Resampling', Image)
    image = image.resize((width, height), resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().to(device=device)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0), original_size


def save_mask(logits: torch.Tensor, original_size, output_path: Path):
    logits = F.interpolate(logits, size=original_size, mode='bilinear', align_corners=False)
    mask = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode='L').save(output_path)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for custom CUDA Graph inference.')
    if args.height <= 0 or args.width <= 0:
        raise ValueError('height and width must be positive integers')

    device = torch.device('cuda:0')
    cfg = Config.fromfile(args.config)
    cfg.model.backbone.topp_flash_backend = 'cuda'
    cfg.model.backbone.topp_flash_debug = False
    register_all_modules(init_default_scope=True)

    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.to(device=device).eval()
    if hasattr(model.backbone, 'optimize_for_inference'):
        model.backbone.optimize_for_inference()

    # Compile before graph capture. JIT compilation inside capture is forbidden.
    _load_cuda_extension()
    pre_cfg = cfg.model.get('data_preprocessor', {})
    mean = torch.tensor(pre_cfg.get('mean', [123.675, 116.28, 103.53]), device=device).view(3, 1, 1)
    std = torch.tensor(pre_cfg.get('std', [58.395, 57.12, 57.375]), device=device).view(3, 1, 1)
    first_path = list_images(Path(args.input))[0]
    static_input, _ = preprocess(first_path, args.height, args.width, mean, std, device)

    with torch.inference_mode():
        for _ in range(max(args.warmup, 1)):
            model._forward(static_input)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        graph_input = static_input.clone()
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph):
            graph_logits = model._forward(graph_input)
        torch.cuda.synchronize(device)
    print('CUDA Graph: captured; backend=cuda; arch=8.7')

    output_root = Path(args.output)
    image_paths = list_images(Path(args.input))
    start = time.perf_counter()
    with torch.inference_mode():
        for image_path in image_paths:
            tensor, original_size = preprocess(image_path, args.height, args.width, mean, std, device)
            graph_input.copy_(tensor)
            graph.replay()
            torch.cuda.synchronize(device)
            output_path = output_root / f'{image_path.stem}.png'
            save_mask(graph_logits.detach(), original_size, output_path)
    elapsed = time.perf_counter() - start
    print(f'inferred={len(image_paths)} elapsed={elapsed:.3f}s fps={len(image_paths) / max(elapsed, 1e-9):.2f}')
    print(f'masks={output_root.resolve()}')


if __name__ == '__main__':
    main()
