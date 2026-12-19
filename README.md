# qdq

`qdq` 是一个可扩展的 PyTorch Quantize-Dequantize 模拟库，用于训练、精度
分析和硬件算子对比。目前包含 scaled FP8 E4M3、OCP MXFP4、NVFP4 1×16 和
group-wise INT4 QDQ，以及 SM80/SM90 FlashAttention FP8 QDQ。以后可以在独立子包中加入其他格式，而不需要改变已有实现
和接口。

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
│   ├── _result.py
│   ├── py.typed
│   ├── flash_attn/          # 可选 SM80/SM90 Attention 后端
│   │   ├── __init__.py
│   │   ├── _core.py
│   │   ├── _cuda.py
│   │   └── _runtime.py
│   ├── fp8_e4m3/
│   │   ├── __init__.py
│   │   └── _core.py
│   ├── int4/
│   │   ├── __init__.py
│   │   ├── _core.py
│   │   └── _triton.py
│   ├── mxfp4/
│   │   ├── __init__.py
│   │   ├── _core.py
│   │   └── _triton.py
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

## FlashAttention FP8 QDQ

qdq 1.3.0 集成已验收的推荐版 267。Attention 作为独立子包提供，也支持从 `qdq` 顶层导入：

```python
from qdq.flash_attn import flash_attn_func_fp8_qdq, flash_attn_varlen_func_fp8_qdq

out = flash_attn_func_fp8_qdq(
    q, k, v, causal=True,
    query_scale=query_scale, key_scale=key_scale, value_scale=value_scale,
)
```

输入为原始 BF16 QKV，三个 scale 是同卡单元素 FP32 的 `amax/448`。
算子内部模拟 QKV/P E4M3 量化并支持 STE backward。
普通安装不构建其 CUDA 后端；完整安装、varlen 示例、支持范围与已知精度限制见
[Attention 使用说明](docs/flash_attn.md)。原有四个量化算子的安装与接口继续保留。

在已安装匹配版本 PyTorch 和 CUDA Toolkit 的 Conda 环境中，从项目根目录运行以下命令，
即可为 SM80 和 SM90 同时编译全部 Attention 扩展。CUDA 13.2 对应 Python 3.12 和
`torch==2.13.0+cu132`。编译时无需 GPU，也无需设置 `TORCH_CUDA_ARCH_LIST`。

```bash
QDQ_BUILD_FLASH_ATTN=1 CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=4 \
CC=/usr/bin/gcc CXX=/usr/bin/g++ \
python -m pip install . --no-build-isolation --no-deps --force-reinstall
```

针对 `opencompass`、`megatron-next-torch-29`、`ms-swift-cuda-132`，提供固定构建脚本：

```bash
python3 scripts/build_three_envs.py --install
```

脚本为三个环境各自编译完整 wheel，在 A100 物理卡 6 跑全量测试，通过后再安装并复测。
省略 `--install` 只做构建和隔离测试；不更换环境中的 Torch、Triton 或 CUDA。
Attention 采用提前编译的 CUDA C++；变化 pack 长度不触发 JIT，不再需要固定 PTXAS。
构建步骤和可选参数见上述 Attention 使用说明。

## 使用

### 返回数值 Q 和 scale

四个公开 fake-QDQ 函数都支持 `return_qparams=True`。默认值为
`False`，此时仍直接返回 Tensor，并且保持原有快速路径：

```python
from qdq import fake_nvfp4_quantization_ste

result = fake_nvfp4_quantization_ste(x, return_qparams=True)
x_qdq = result.output       # 也可以使用 result.dequantized
q = result.q                # 未 packed 的数值量化值
scale = result.scale
global_scale = result.global_scale
```

`result` 是 `qdq.QDQResult`。`output` 保留与默认路径相同的 identity
STE；`q`/`scale`/`global_scale` 都已 detach，不参与 backward。返回的
`q` 是未打包的原始数值，不是 FP4 nibble code；调用方可以根据自己的
layout 再执行 code 映射和 packing。

| 格式 | `q` | `scale` | `global_scale` |
|---|---|---|---|
| FP8 E4M3 | `float8_e4m3fn`，与输入同 shape | FP32 scalar 或 `[T,1]` | `None` |
| INT4 | 输入 dtype，同 shape，数值范围 `[-8,7]` | 输入 dtype，`[M,K/group_size]` | `None` |
| MXFP4 | 输入 dtype，同 shape，E2M1 数值 | FP32 decoded E8M0 block scale | `None` |
| NVFP4 | 输入 dtype，同 shape，E2M1 数值 | FP32 rounded E4M3 block scale | FP32 `[1]` 或 per-expert `[E]` |

INT4 的 `q` 保留在输入 dtype，用于完整保留原算法中的 signed zero；
需要打包时可在外部映射为整数。NVFP4 的反量化关系为
`output = q * (scale / global_scale)`，MXFP4/INT4/FP8 的反量化关系为
`output = q * scale`（block scale 需先展开到输入 shape）。

连续 CUDA BF16/FP16 上，INT4、MXFP4 和 NVFP4 的多输出路径仍使用
单个融合 Triton kernel，在同次量化中写出 `output`/`q`/`scale`。
但数值 Q 与 scale 必须物化，因此会增加显存占用和写带宽；不需要
中间结果时应保持默认 `return_qparams=False`。

### FP8 E4M3

```python
from qdq.fp8_e4m3 import fake_fp8_e4m3_quantization_ste

scale = torch.tensor(0.01, dtype=torch.float32, device=x.device)
x_fixed_qdq = fake_fp8_e4m3_quantization_ste(x, scale)

# scale=None 或省略 scale：按当前 Tensor 的 amax 动态计算 scale。
x_dynamic_qdq = fake_fp8_e4m3_quantization_ste(x)

# [T, K] 或 [B, T, K]：每个 token 独立计算一个动态 scale。
x_per_token_qdq = fake_fp8_e4m3_quantization_ste(x, per_token=True)

# 也可以传入已有的 per-token FP32 scale，形状必须是 [..., 1]。
x_per_token_fixed_qdq = fake_fp8_e4m3_quantization_ste(
    x,
    per_token_scale,
    per_token=True,
)

# 在 per-token 基础上，沿最后一维按 token_group 分组统计 scale。
# 例如 token_group=128 时，S 的形状是 [..., K // 128]。
x_token_group_qdq = fake_fp8_e4m3_quantization_ste(
    x,
    per_token=True,
    token_group=128,
)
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

`per_token=True` 要求 CUDA BF16/FP16 输入，形状为 `[..., K]`，例如 `[T, K]`
或 `[B, T, K]`。不传 `scale` 时沿最后一维动态计算；传入时要求 `scale` 是同设备
的 FP32 Tensor，形状严格为 `[..., 1]`。内部生成 `Q` 与输入同形，`S` 形状为
`[..., 1]`：

```python
S = X.abs().amax(dim=-1, keepdim=True).float() / 448
Q = FP8_E4M3FN(X / S)
X_qdq = (Q.float() * S).to(X.dtype)
```

`token_group` 只能和 `per_token=True` 一起使用，并要求 `K` 能被 `token_group`
整除。此时每个 token 在最后一维按组统计 absmax，`S` 的形状为
`[..., K // token_group]`：

```python
G = token_group
Xg = X.unflatten(-1, (K // G, G))
S = Xg.abs().amax(dim=-1).float() / 448
Q = FP8_E4M3FN(Xg / S.unsqueeze(-1)).flatten(-2)
X_qdq = (Q.unflatten(-1, (K // G, G)).float() * S.unsqueeze(-1)).flatten(-2).to(X.dtype)
```

全零 token 的 scale 使用 FP32 最小 normal 正数，QDQ 输出仍为全零。
默认返回 `X_qdq`；需要 `Q` 和 `S` 时使用 `return_qparams=True`。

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

### MXFP4

```python
from qdq.mxfp4 import fake_mxfp4_quantization_ste

x_qdq = fake_mxfp4_quantization_ste(x)

# 扩展 block size；每 128 个值共享一个 E8M0 scale。
x_qdq_g128 = fake_mxfp4_quantization_ste(x, group_size=128)
```

实现与 vLLM `mxfp4_quantize` 的 OCP MXFP4 格式对齐：最后一维每 32 个值共享
一个 E8M0 `uint8` scale，E2M1 使用 RNE 舍入，两个 FP4 code 打包为一个
`uint8`。forward 内部执行量化和反量化，返回与输入相同 shape/dtype 的 QDQ
Tensor；backward 使用 identity STE。输入支持 BF16/FP16，最后一维必须为偶数；
最后一个不足当前 `group_size` 的 block 按相同规则补零计算和存储。

连续 CUDA 输入的 fake-QDQ 使用单个融合 Triton kernel，在寄存器中完成 E8M0
scale、E2M1 RNE 和反量化，不物化 packed FP4/scale 临时 Tensor。独立的 packed
quantize/dequantize 路径仍保留用于格式验证和与 vLLM 对齐。

`group_size=32` 与 vLLM/OCP MXFP4 严格对齐。库也支持其他正偶数 group size，
例如 `128`：E8M0 scale 舍入、E2M1 RNE 和 packed layout 均保持不变，只把每个
scale 覆盖的范围改为 128。该模式是工程扩展，并非当前 vLLM 标准接口。

为了让使用统一 fake-quant 调用点的训练代码无需分支，接口也接受 NVFP4 风格
参数：

```python
x_qdq = fake_mxfp4_quantization_ste(
    x,
    group_size=32,
    global_amax=global_amax,
    # 或 input_global_scale=input_global_scale,
    tokens_per_expert=tokens_per_expert,
)
```

需要注意，OCP/vLLM MXFP4 本身使用 group-32 E8M0 block scale，没有 tensor-wide
global scale。因此 `global_amax` 与 `input_global_scale` 会互斥校验，但为了
保持 MXFP4 的 block-scale 数值语义，不参与计算。
`tokens_per_expert` 无需执行 split/cat：MXFP4 已经逐行、逐 block 独立量化，
整块计算与逐 expert 计算逐位等价。Python sequence 和 CPU Tensor 会完整校验；
CUDA Tensor 为避免 host 同步只校验 shape/dtype，其非负性和总和由调用方保证。

使用指定 k3 环境与 vLLM 直接对比：

```bash
LD_LIBRARY_PATH=/mnt/nas/home/genggui/miniconda3/envs/k3/lib \
PYTHONPATH=src \
/mnt/nas/home/genggui/miniconda3/envs/k3/bin/python \
  experiments/compare_mxfp4_vllm.py \
  --rows 1024 --hidden 2048 --dtype bfloat16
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
