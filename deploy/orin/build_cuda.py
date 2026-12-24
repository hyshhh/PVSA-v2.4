#!/usr/bin/env python3
"""Compile the only custom CUDA extension used by Orin deployment."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.7')
os.environ.setdefault('PVSA_TOPP_FLASH_ARCH', '8.7')
os.environ.setdefault('MAX_JOBS', '2')

import torch

from mmseg.models.utils.topp_flash_kernel import _load_cuda_extension


if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available; run this on the AGX Orin.')
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
    print(f'building PVSA custom kernel for TORCH_CUDA_ARCH_LIST={os.environ["TORCH_CUDA_ARCH_LIST"]}')
    _load_cuda_extension()
    torch.cuda.synchronize()
    print('PVSA custom CUDA extension: OK')
