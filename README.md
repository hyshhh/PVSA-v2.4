# PVSA Orin Minimal

这个分支只保留两条路径：

1. **训练**：PyTorch 可微 Top-P 路径（`topp_flash_backend=None`）；
2. **部署**：自定义 CUDA Top-P/Flash 内核 + 固定输入 CUDA Graph 重放。

已移除 TensorRT、ONNX、对比模型、通用演示、测试套件、模型转换器和无关数据集配置。
目标平台是 **Jetson AGX Orin 64 GB / Ubuntu 20.04 / JetPack 5.x**，GPU 架构固定为 **8.7**。

## 1. 数据目录

当前配置默认读取 `./data/gqyyz`，也可以通过 `PVSA_DATA_ROOT` 覆盖：

```text
data/gqyyz/
├── image/
│   ├── train/
│   ├── val/
│   └── test2/
└── annotation/
    ├── train/
    ├── val/
    └── test2/
```

图片和标注使用同名文件，标注为 PNG。`YZSegDataset` 当前类别数是 3：`water / ground / object`。

## 2. 一键准备 Orin 环境

先在 JetPack 提供的 Python 环境中安装 NVIDIA 对应的 PyTorch/aarch64 wheel；不要用普通 PyPI `torch` 覆盖 Jetson 版本。
然后执行：

```bash
bash orin.sh setup
```

脚本会创建 `.venv`、安装纯 Python 依赖、检查 CUDA，并把唯一自定义扩展编译为 Orin `sm_87`：

```text
mmseg/ops/topp_flash/topp_flash.cpp
mmseg/ops/topp_flash/topp_flash_cuda.cu
```

如果只想重新编译内核：

```bash
bash orin.sh build
```

## 3. 一键训练

```bash
PVSA_DATA_ROOT=/home/orin/PVSA/data/gqyyz \
PVSA_WORK_DIR=/home/orin/PVSA/work_dirs/orin \
bash orin.sh train --amp
```

不使用 AMP 时去掉 `--amp`。训练配置在 `configs/pvsa_orin.py`。训练阶段**不会**调用自定义 CUDA 推理内核，因为该内核没有反向传播；它使用原始可微 PyTorch Top-P 实现。

## 4. 一键部署 / CUDA Graph 推理

```bash
bash orin.sh deploy \
  --checkpoint work_dirs/orin/epoch_200.pth \
  --input /home/orin/PVSA/data/images \
  --output outputs/orin_masks
```

部署入口只接受 CUDA 后端，启动时会：

1. 加载权重；
2. 编译/加载自定义 CUDA 扩展；
3. 固定到 `256x256` 做预热；
4. 捕获一次 CUDA Graph；
5. 对目录中的图片执行 Graph replay，并将类别索引掩码保存到输出目录。

可选固定输入尺寸：

```bash
bash orin.sh deploy --checkpoint xxx.pth --input images \
  --height 224 --width 224 --output outputs/masks
```

部署强制设置 `PVSA_TOPP_FLASH_STRICT_CUDA=1`，任何 CUDA 路径失败都会直接报错，不会悄悄退回 PyTorch 路径。这样才能保证测速和实际部署确实是自定义内核 + CUDA Graph。

## 5. 文件入口

```text
configs/pvsa_orin.py             唯一训练/部署配置
tools/train.py                   极简训练入口
tools/build_cuda.py              编译自定义 CUDA 扩展
tools/infer_cuda_graph.py        自定义 CUDA + CUDA Graph 推理
mmseg/ops/topp_flash/            唯一 CUDA 源码
mmseg/models/backbones/          PVSA 主干
mmseg/models/utils/top_p_bra.py  Top-P 路由和注意力
orin.sh                          setup/build/train/deploy 一键入口
```
