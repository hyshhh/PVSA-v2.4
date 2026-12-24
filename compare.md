# 对比模型训练与测速（RTX 3090）
# 训练 BiFormer-T
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/biformer_t-compare_gqy-256x256.py --work-dir work_dirs/compare/biformer_t
# 训练 BiFormer-S
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/biformer_s-compare_gqy-256x256.py --work-dir work_dirs/compare/biformer_s
# 训练 BiFormer-B
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/biformer_b-compare_gqy-256x256.py --work-dir work_dirs/compare/biformer_b
# 训练 Swin-T
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/swin_t-compare_gqy-256x256.py --work-dir work_dirs/compare/swin_t
# 训练 Swin-S
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/swin_s-compare_gqy-256x256.py --work-dir work_dirs/compare/swin_s
# 训练 Swin-B
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/swin_b-compare_gqy-256x256.py --work-dir work_dirs/compare/swin_b
# 训练 ViT-T
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/vit_t-compare_gqy-256x256.py --work-dir work_dirs/compare/vit_t
# 训练 ViT-S
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/vit_s-compare_gqy-256x256.py --work-dir work_dirs/compare/vit_s
# 训练 ViT-B
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/compare/vit_b-compare_gqy-256x256.py --work-dir work_dirs/compare/vit_b
# 对训练后的 PVSA 运行自定义 CUDA + CUDA Graph 公平测速
CUDA_VISIBLE_DEVICES=0 python tools/analysis_tools/compare/benchmark_pvsa.py configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --cfg-options model.backbone.topp_flash_backend=cuda model.backbone.topp_flash_debug=0 --input-size 256 256 --cuda-graph true --batch-size 1 --warmup 30 --iters 200 --output work_dirs/compare/pvsa/fps.json
# 对任一对比模型运行 CUDA Graph 测速（替换配置路径和输出路径）
CUDA_VISIBLE_DEVICES=0 python tools/analysis_tools/compare/benchmark_compare.py configs-h/compare/biformer_t-compare_gqy-256x256.py --input-size 256 256 --cuda-graph true --batch-size 1 --warmup 30 --iters 200 --output work_dirs/compare/biformer_t/fps.json
