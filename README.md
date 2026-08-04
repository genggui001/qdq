# nvfp4_qdq

`nvfp4_qdq` 是一套使用普通 PyTorch 运算实现的 NVFP4 1×16
Quantize-Dequantize（QDQ）模拟。它可以在 A100 上运行，用于训练和精度实验，
但不会打包 FP4 数据，也不会带来原生 FP4 GEMM 加速。

包的主要公共接口只有：

```python
from nvfp4_qdq import fake_nvfp4_quantization_ste
```

## 安装

在已有 PyTorch/CUDA 环境中安装：

```bash
pip install -e .
```

构建 wheel：

```bash
pip wheel . --no-deps -w dist
```

## 使用

W 和 A 使用相同的 1×16 QDQ 数学；区别只是 global scale 的来源。

```python
from nvfp4_qdq import fake_nvfp4_quantization_ste

# W：不传 scale，基于整个 W 动态计算 global amax。
w_qdq = fake_nvfp4_quantization_ste(w)

# A：基于当前 activation 动态计算 global amax。
a_dynamic_qdq = fake_nvfp4_quantization_ste(a)

# A：使用校准/训练阶段保存的固定 input global scale。
a_fixed_qdq = fake_nvfp4_quantization_ste(
    a,
    input_global_scale=131.0,
)
```

也可以传入固定 amax，内部会转换为 `input_global_scale = 2688 / global_amax`：

```python
a_qdq = fake_nvfp4_quantization_ste(a, global_amax=20.519)
```

约束与行为：

- 最后一维必须能被 16 整除。
- 输入必须是非空浮点 Tensor；通常使用 BF16 或 FP16。
- forward 返回与输入相同 shape/dtype 的 QDQ Tensor。
- backward 使用 identity STE，直接传递上游梯度。
- `input_global_scale` 与 `global_amax` 不能同时提供。
- CUDA 上量化核心通过 `torch.compile` 融合；CPU 使用 eager 参考路径。

当前实现是 1×16 block scaling。如果以后 W 改为 Transformer Engine 默认的
16×16 weight scaling，需要为 W 增加独立实现。

## RTX 5090 原生 NVFP4-A4 实测

以下结果来自 RTX 5090、vLLM 0.25.1 的实际运行。测试配置：

- A/W dtype：BF16。
- `tokens=1024`。
- `in_features=2048`。
- `out_features=512`。
- W 使用 He normal initialization。
- loss 使用逐 token CrossEntropy。
- 固定 A scale 使用 `input_global_scale=131`。
- 原生路径使用 `scaled_fp4_quant` 和 FlashInfer b12x FP4 GEMM。
- 表中误差均相对于 BF16 baseline，而不是 QDQ 与原生结果之间的直接误差。

运行命令：

```bash
python experiments/compare_native_nvfp4_sm120.py \
  --device cuda \
  --tokens 1024 \
  --in-features 2048 \
  --out-features 512 \
  --fixed-input-global-scale 131
```

### Forward 与 CrossEntropy 精度

| 方法名称 | y_avg_abs | y_max_abs | loss_avg_abs | loss_max_abs |
|---|---:|---:|---:|---:|
| BF16（A/W 均不量化） | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| QDQ 固定 input global scale | 1.519085e-01 | 1.007812e+00 | 1.534275e-01 | 7.073898e-01 |
| QDQ 动态 activation amax | 1.517850e-01 | 1.023438e+00 | 1.549760e-01 | 7.242603e-01 |
| 原生 A 量化 + 统一 W 量化 + b12x GEMM 固定 scale | 1.517608e-01 | 1.015625e+00 | 1.533408e-01 | 7.076588e-01 |
| 原生 A 量化 + 统一 W 量化 + b12x GEMM 动态 amax | 1.516332e-01 | 1.023438e+00 | 1.548362e-01 | 7.236128e-01 |

### QDQ quantizer 与 `scaled_fp4_quant` 逐 bit 对比

`FP4 raw diff` 包括数值相同但符号位不同的 `+0/-0`；`FP4 value diff`
忽略这种 signed-zero 差异。

| 量化对象 | FP4 raw diff | FP4 value diff | FP8 scale diff |
|---|---:|---:|---:|
| A 固定 input global scale | 71413/2097152 (3.405e-02) | 0/2097152 (0.000e+00) | 0/131072 (0.000e+00) |
| A 动态 activation amax | 71486/2097152 (3.409e-02) | 60/2097152 (2.861e-05) | 0/131072 (0.000e+00) |
| W 动态 weight amax | 35891/1048576 (3.423e-02) | 116/1048576 (1.106e-04) | 0/65536 (0.000e+00) |

### Quantizer 数值误差

该表直接比较两套 quantizer 解码后的 QDQ Tensor，不经过 GEMM。

| 量化对象 | FP8 scale max abs | QDQ avg abs | QDQ max abs |
|---|---:|---:|---:|
| A 固定 input global scale | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 |
| A 动态 activation amax | 0.000000e+00 | 5.634502e-06 | 2.148438e-01 |
| W 动态 weight amax | 0.000000e+00 | 6.798655e-07 | 6.510417e-03 |

结果表明：

- 三种情况下的 E4M3 block scale 均与 `scaled_fp4_quant` 逐 bit 一致。
- 固定 A scale 的 E2M1 数值和解码结果完全一致；约 3.4% 的 raw bit
  差异来自 `+0/-0`，不影响数值或 GEMM。
- 动态 A/W 只有极少数值落在 E2M1 舍入边界两侧，平均 QDQ 差异很小。
- 固定-scale 主实验中量化操作数在数值上相同，因此 QDQ 与原生结果剩余的
  差异主要来自 BF16 dequantized GEMM 与 packed FP4 b12x GEMM 的累加和舍入。

## 实验与测试

实验代码、RTX 5090 原生 b12x 对比和已有结果统一放在
[`experiments/`](experiments/README.md)，不会包含在安装后的 wheel 中。

运行测试：

```bash
python -m pytest -q
```
