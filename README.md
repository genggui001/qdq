# qdq

`qdq` 是一个可扩展的 PyTorch Quantize-Dequantize 模拟库，用于训练、精度
分析和硬件算子对比。目前包含 scaled FP8 E4M3、NVFP4 1×16 和 group-wise
INT4 QDQ；以后可以在独立子包中加入其他格式，而不需要改变已有实现和接口。

NVFP4 的推荐导入方式：

```python
from qdq.nvfp4 import fake_nvfp4_quantization_ste
```

也可以从顶层便捷导入：

```python
from qdq import fake_nvfp4_quantization_ste
```

源码按量化格式组织：

```text
src/
├── qdq/
│   ├── __init__.py
│   ├── py.typed
│   ├── fp8_e4m3/
│   │   ├── __init__.py
│   │   └── _core.py
│   ├── int4/
│   │   ├── __init__.py
│   │   └── _core.py
│   └── nvfp4/
│       ├── __init__.py
│       ├── _core.py
│       └── _triton.py
```

新增量化格式时，在 `src/qdq/<format>/` 下建立独立子包，并只在该子包的
`__init__.py` 暴露稳定接口；PyTorch 参考数学放在 `_core.py`，可选硬件快速
路径放在独立后端模块中。这样未安装某个可选后端时，不会影响其他量化格式。

## 安装

在已有 PyTorch/CUDA 环境中安装：

```bash
pip install -e .
```

如果环境里安装过旧 distribution，请先执行 `pip uninstall nvfp4_qdq`，再
安装当前的 `qdq`。旧的 `nvfp4_qdq` Python 导入路径不再支持。

项目采用 `src/` 布局。仓库已经在 `pyproject.toml` 和 `.vscode/settings.json`
中为 Pyright 配置了 `src` 搜索路径。如果 IDE 仍报告
`reportMissingImports`，请选择安装了本项目的 Python 解释器，或者在对应环境中
重新执行 `pip install -e .`，然后重启 Pyright/VS Code language server。

构建 wheel：

```bash
pip wheel . --no-deps -w dist
```

## 使用

### FP8 E4M3

```python
from qdq.fp8_e4m3 import fake_fp8_e4m3_quantization_ste

scale = torch.tensor(0.01, dtype=torch.float32, device=x.device)
x_fixed_qdq = fake_fp8_e4m3_quantization_ste(x, scale)

# scale=None 或省略 scale：按当前 Tensor 的 amax 动态计算 scale。
x_dynamic_qdq = fake_fp8_e4m3_quantization_ste(x)
```

该实现参考 `experiments/compare_kv_cache_fp8.py`：先以 FP32 计算 `x / scale`，
饱和到 `[-448, 448]` 后转换为 `torch.float8_e4m3fn`，再以 FP32 执行
`fp8 * scale` 并转回 BF16。输入必须是 CUDA BF16 Tensor，`scale` 必须是正的
单元素 FP32 Tensor。`scale=None` 时，按照参考脚本计算
`scale = x.abs().amax().float() / 448`，并将 scale 的下限限制为 FP32 的
最小 normal 正数，以正确处理全零输入。backward 使用 identity STE，并保留
输入上的 `main_grad` 属性。量化除法会将单元素 scale 视为形状 `[1]` 的 FP32
Tensor，使 BF16 输入直接提升为 FP32 结果，避免为整个输入单独生成
`x.float()` 中间 Tensor。

也可以从顶层导入：

```python
from qdq import fake_fp8_e4m3_quantization_ste
```

### INT4

INT4 使用独立子包导入：

```python
from qdq.int4 import fake_int4_quantization_ste

x_qdq = fake_int4_quantization_ste(x, group_size=128)
```

该实现原样保留所提供的算法：每一行按 `group_size` 分组，以组内绝对值最大值
除以 7.5 得到 scale，随后 round、clamp 到 `[-8, 7]` 并反量化。forward 输出
保持输入 shape/dtype，backward 使用 identity STE，并传递输入上的 `main_grad`
属性。当前要求输入为二维 Tensor、最后一维能被 `group_size` 整除，暂不支持
`tokens_per_expert`。

连续 CUDA BF16/FP16 Tensor 会自动使用融合 Triton kernel，在同一个 kernel
中完成 group amax、scale、ties-to-even round、clamp 和反量化。FP32、CPU、
非连续输入、过大的 group 或未安装 Triton 时自动回退到原始 PyTorch 实现。
融合路径显式保留 scale、归一化和输出在 BF16/FP16 上的舍入点，包括 NaN/Inf、
signed zero 和舍入边界在内均与原算法 raw bit 一致。

A100-SXM4-80GB、BF16 `[65536, 2048]` 实测：

| group size | PyTorch eager | 融合 QDQ | 加速比 |
|---:|---:|---:|---:|
| 16 | 4.535603 ms | 0.316826 ms | 14.316× |
| 128 | 2.986598 ms | 0.315392 ms | 9.469× |

复现命令：

```bash
PYTHONPATH=src python experiments/benchmark_int4_qdq.py \
  --rows 65536 --hidden 2048 --group-size 128
```

也可以从顶层便捷导入：

```python
from qdq import fake_int4_quantization_ste
```

### NVFP4

W 和 A 使用相同的 1×16 QDQ 数学；区别只是 global scale 的来源。

```python
from qdq.nvfp4 import fake_nvfp4_quantization_ste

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

MoE FC2 输入可以按连续的 expert token 分段独立计算 global amax，同时避免
`torch.split`、Python expert 循环和 `torch.cat`：

```python
bias_act_output = fake_nvfp4_quantization_ste(
    bias_act_output,
    group_size=16,
    tokens_per_expert=tokens_per_expert,
)
```

`tokens_per_expert` 可以是 CUDA integer Tensor 或 Python integer sequence，
其总和必须等于 `bias_act_output.shape[0]`。CUDA Tensor 最快；该模式当前使用
动态 per-expert amax，不能同时传 `input_global_scale` 或 `global_amax`。

约束与行为：

- 最后一维必须能被 16 整除。
- 输入必须是非空浮点 Tensor；通常使用 BF16 或 FP16。
- forward 返回与输入相同 shape/dtype 的 QDQ Tensor。
- backward 使用 identity STE，直接传递上游梯度。
- `input_global_scale` 与 `global_amax` 不能同时提供。
- CUDA 上自动选择 Triton/`torch.compile` 快速路径；CPU 使用 eager 参考路径。
- 为避免 CUDA stream 同步，CUDA Tensor 形式的 scale 由调用方保证为有限正数；
  Python/CPU scale 仍会完整校验。

当前实现是 1×16 block scaling。如果以后 W 改为 Transformer Engine 默认的
16×16 weight scaling，需要为 W 增加独立实现。

## A100 性能优化

公共接口会根据输入自动选择最快且数值等价的实现：

- 连续 CUDA BF16/FP16、`group_size=16` 的固定 scale 路径，将 block amax、
  E4M3 scale 舍入、E2M1 舍入和反量化合并进一个 Triton kernel。
- 大 activation 的动态路径先在编译图中计算 tensor-wide amax，再调用上述
  单-kernel QDQ；小张量继续使用延迟更低的 Inductor 路径。
- Python 固定 scale 会缓存为 CUDA 标量；CUDA Tensor scale 不再通过
  `.item()` 做同步校验。
- 无 Triton、非连续 Tensor、FP32、非 16 分组等情况自动回退到纯 PyTorch
  实现，不改变 API。Triton 通常随 CUDA 版 PyTorch 一起安装，不是额外的
  强制依赖。

以下是在 `NVIDIA A100-SXM4-80GB` 上针对大 activation 的实测。环境为
PyTorch 2.11.0+cu129、Triton 3.6.0，输入为 BF16 `[65536, 2048]`；数值是
5 次 warmup 后、每组 10 次调用、3 组测量的 CUDA event median。首次编译
不计入结果。

| 路径 | 优化前 | 优化后 | 加速比 |
|---|---:|---:|---:|
| 固定 CUDA `input_global_scale` | 0.829133 ms | 0.418509 ms | 1.98× |
| 动态 activation amax | 1.357210 ms | 0.616141 ms | 2.20× |
| 固定 scale，训练态 identity STE | — | 0.420045 ms | — |
| 动态 amax，训练态 identity STE | — | 0.618701 ms | — |

固定和动态 forward 均与原 PyTorch QDQ 的 134,217,728 个 BF16 输出原始位
完全一致，backward 梯度也与上游梯度原始位完全一致。复现命令：

```bash
PYTHONPATH=src python experiments/benchmark_qdq.py \
  --rows 65536 \
  --hidden 2048 \
  --warmup 5 \
  --iterations 10 \
  --repeats 3
```

### MoE per-expert FC2 输入

同一张 A100 上，BF16 `[65536, 2048]`、256 experts、均匀 token 分布的结果：

| 路径 | 延迟 | 相对旧实现 |
|---|---:|---:|
| `split` + 256 次 QDQ + `cat` | 18.898842 ms | 1.00× |
| 融合 per-expert QDQ，CUDA counts | 0.859341 ms | 21.99× |
| 融合 per-expert QDQ，Python counts | 0.950272 ms | 19.89× |
| 融合 per-expert QDQ，训练态 STE forward | 0.859443 ms | 21.99× |
| 旧实现 forward + backward | 24.680960 ms | 1.00× |
| 融合实现 forward + backward | 1.120563 ms | 22.02× |

融合输出与旧实现的 134,217,728 个 BF16 原始位完全一致，identity-STE 梯度
也逐位一致。复现命令：

```bash
PYTHONPATH=src python experiments/benchmark_per_expert_qdq.py \
  --tokens 65536 --hidden 2048 --experts 256 \
  --warmup 3 --iterations 10 --repeats 3
```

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
