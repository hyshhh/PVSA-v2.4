# AGX Orin 部署
# JetPack 环境准备并编译 sm_87 自定义 CUDA 扩展（先安装 NVIDIA 对应 PyTorch）
bash deploy/orin/orin.sh setup
# 仅重新编译自定义 CUDA 扩展
bash deploy/orin/orin.sh build
# 用训练时同一份配置，在 Orin 上运行 CUDA + CUDA Graph 推理
bash deploy/orin/orin.sh infer --config configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --checkpoint /path/to/model.pth --input /path/to/images --output /path/to/masks
# 固定 224x224 输入尺寸运行 CUDA Graph 推理
bash deploy/orin/orin.sh infer --config configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --checkpoint /path/to/model.pth --input /path/to/images --output /path/to/masks --height 224 --width 224
