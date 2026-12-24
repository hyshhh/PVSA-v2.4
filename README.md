# 训练（RTX 3090）
# 在仓库根目录训练 PVSA
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --cfg-options model.backbone.topp_flash_backend=None model.backbone.feature_vis_config.enabled=False model.backbone.attn_vis_config.enabled=False train_dataloader.batch_size=16 --work-dir work_dirs/PVSA
# 使用 AMP 训练 PVSA
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --amp --work-dir work_dirs/PVSA_amp
# 从 work_dirs/PVSA 最新 checkpoint 恢复训练
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs-h/biformer/biformer_mm-20k_chase_db1-512x512.py --work-dir work_dirs/PVSA --resume
