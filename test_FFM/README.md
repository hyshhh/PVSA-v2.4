# FFM 四阶段测试

该目录实现特征融合模块（FFM），四阶段单分支通道数为：

```text
Stage 1: 32
Stage 2: 64
Stage 3: 128
Stage 4: 256
```

核心流程与论文公式对应：

```text
Gc' = GAP(Fc) + GMP(Fc)
Gt' = GAP(Ft) + GMP(Ft)
Gs  = MLP(Concat(Gc', Gt'))
wc  = Sigmoid(Gc' + Gs[:C])
wt  = Sigmoid(Gt' + Gs[C:])
Fc_hat = Fc + wc * Fc
Ft_hat = Ft + wt * Ft
Ffus = Concat(Fc_hat, Ft_hat)
Fsa  = DWConv3(Ffus) + DWConv5(Ffus) + DWConv7(Ffus)
Fcout = Fc_hat + Fsa
Ftout = Ft_hat + Fsa
```

图示中的调制路径为 `F_hat = w * F`。默认实现按论文公式使用残差形式
`F_hat = F + w * F`；如需严格按图示测试，可传入：

```python
from test_FFM import FourStageFFM

model = FourStageFFM(feature_residual=False)
```

直接运行四阶段形状、前向和反向传播测试：

```bash
cd /path/to/PVSA-v2.4
CUDA_VISIBLE_DEVICES=0 python test_FFM/test_ffm.py
```

脚本不依赖 `mmseg`、`mmcv`，只需要 PyTorch。检测到 CUDA 时会同时在 CPU
和 GPU 上测试；3090 上会输出类似：

```text
[PASS] device=cpu channels=(32, 64, 128, 256)
[PASS] device=cuda channels=(32, 64, 128, 256)
FFM total parameters: ...
Stage 1: single-branch C=32, FFM params=...
Stage 2: single-branch C=64, FFM params=...
Stage 3: single-branch C=128, FFM params=...
Stage 4: single-branch C=256, FFM params=...
All FFM checks passed.
```

Windows 本地也可以直接运行：

```powershell
python test_FFM/test_ffm.py
```

单独调用四阶段模块：

```python
from test_FFM import FourStageFFM

model = FourStageFFM()
cnn_outputs, transformer_outputs = model(cnn_features, transformer_features)
```

其中 `cnn_features` 和 `transformer_features` 均包含 4 个 NCHW 张量，
对应单分支通道数依次为 `32, 64, 128, 256`。
