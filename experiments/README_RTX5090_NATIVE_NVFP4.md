# RTX 5090 原生 NVFP4-A4 精度对比

脚本：`experiments/compare_native_nvfp4_sm120.py`

## 环境要求

- Linux
- NVIDIA GeForce RTX 5090 或其他 SM120 GPU
- Python 3.10–3.13（推荐 Python 3.12）
- 支持 CUDA 13 的 NVIDIA Driver
- vLLM 0.25.1 CUDA 13.0 wheel

脚本硬性检查 compute capability 必须为 `(12, 0)`，同时检查
FlashInfer b12x FP4 GEMM backend。检查失败时不会回退到软件模拟。

> 注意：FlashInfer 的 **b12x FP4 GEMM 要求 CUDA 13+**。这里判断的是
> PyTorch/vLLM wheel 内置的 CUDA runtime（`torch.version.cuda`），不是
> 系统 `nvcc --version`。即使本机安装了 CUDA 13 toolkit，只要
> `torch.version.cuda` 仍是 `12.8`，b12x 依然会报错。

## 安装

推荐创建独立环境，避免已有 PyTorch 与 vLLM CUDA ABI 冲突：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.12 .venv-rtx5090
source .venv-rtx5090/bin/activate

uv pip install -r experiments/requirements-rtx5090.txt --torch-backend=cu130
uv pip install -e . --no-deps
```

也可以直接按照 vLLM 官方方式安装：

```bash
uv pip install "vllm==0.25.1" --torch-backend=cu130
uv pip install "rich>=13.9"
```

`vllm` wheel 会安装与其 ABI 匹配的 PyTorch、FlashInfer 以及 CUDA
Python 依赖，不建议先单独安装另一套 PyTorch。

如果当前环境已经显示 `torch.version.cuda == "12.8"`，建议新建环境，
不要在旧环境中混装 CUDA 12/13 wheel：

```bash
uv venv --python 3.12 .venv-rtx5090-cu130
source .venv-rtx5090-cu130/bin/activate
uv pip install -r experiments/requirements-rtx5090.txt --torch-backend=cu130
uv pip install -e . --no-deps
```

## 安装检查

```bash
python -c "import torch, vllm; \
print(torch.__version__, torch.version.cuda, vllm.__version__); \
print(torch.cuda.get_device_name(0)); \
print(torch.cuda.get_device_capability(0)); \
assert int(torch.version.cuda.split('.')[0]) >= 13"
```

RTX 5090 应输出 compute capability `(12, 0)`，并且
`torch.version.cuda` 应为 `13.0` 或更高版本。

检查 FlashInfer b12x：

```bash
python -c "from vllm.utils.flashinfer import has_flashinfer_b12x_gemm; \
print(has_flashinfer_b12x_gemm())"
```

必须输出 `True`。

## 运行

```bash
python experiments/compare_native_nvfp4_sm120.py \
  --device cuda \
  --tokens 1024 \
  --in-features 2048 \
  --out-features 512 \
  --fixed-input-global-scale 131 \
  --output-json experiments/results/rtx5090_native_nvfp4_accuracy.json \
  --output-markdown experiments/results/rtx5090_native_nvfp4_accuracy.md
```

脚本输出五种方法：

1. BF16：A/W 均不量化。
2. QDQ 固定 input global scale。
3. QDQ 动态 activation amax。
4. 原生 A 量化 + 统一 W 量化 + b12x GEMM 固定 input global scale。
5. 原生 A 量化 + 统一 W 量化 + b12x GEMM 动态 activation amax。

权重 W 在 QDQ 与原生 GEMM 路径中共享脚本内的 E2M1/E4M3FN 量化实现。
原生路径中的 activation A 使用真实 b12x 在线量化：

- `vllm._custom_ops.scaled_fp4_quant(..., backend="b12x")`
- `vllm.utils.flashinfer.flashinfer_scaled_fp4_mm(..., backend="b12x")`

这与实际推理一致：W 预先离线量化，A 在每次 GEMM 前由运行时量化。

## 精度指标

表格只比较前向输出 `Y` 和逐 token CrossEntropy loss：

- `y_avg_abs`、`y_max_abs`
- `loss_avg_abs`、`loss_max_abs`

不计算或输出 `dW`、`dA` 梯度误差。

## 量化器逐 bit 对比

主精度表之后还会输出 `Inline quantizer vs scaled_fp4_quant`，分别检查：

- A 使用固定 input global scale。
- A 使用动态 activation amax。
- W 使用动态 weight amax（仅用于诊断，不改变原生 GEMM 路径的 W）。

字段含义：

- `FP4 raw nibble mismatch`：FP4 nibble 不同的数量，包括 `+0/-0`。
- `FP4 numeric mismatch`：忽略 `+0/-0` 后，E2M1 数值不同的数量。
- `FP8 scale bit mismatch`：有效 block scale 中 E4M3 bit 不同的数量，
  不统计 128×4 layout 的 padding。
- `FP8 scale max abs`：block scale 的最大绝对差。
- `QDQ avg/max abs`：两套 packed FP4 + FP8 scale 解码后的张量差异。

如果 `FP4 numeric mismatch`、`FP8 scale bit mismatch` 和 QDQ 差异都为
0，说明脚本内量化器与 `scaled_fp4_quant` 对当前输入数值等价；若
`FP4 raw nibble mismatch` 也为 0，才是 packed FP4 也逐 bit 相同。
此时主表中剩余差异来自 BF16 QDQ GEMM 与原生 packed FP4 GEMM。

vLLM 0.25.1 的 CUDA kernel 与脚本内量化器在数学目标上相同，但执行细节
并不完全相同：

- 两者都在输入 dtype 中求每 16 个元素的 block amax。
- 脚本使用标准 FP32 算术；原生 kernel 使用
  `rcp.approx.ftz.f32(6.0)` 计算 block scale。
- 脚本使用 `global_scale / block_scale`；原生 kernel 使用嵌套的
  `rcp.approx.ftz.f32(block_scale * rcp.approx.ftz.f32(global_scale))`。
- 脚本显式实现 E2M1 ties-to-even 边界；原生 kernel 使用 PTX
  `cvt.rn.satfinite.e2m1x2.f32`。

这些差异通常只会影响极少数接近 E4M3/E2M1 舍入边界的值，新增的逐 bit
表用于确认实际输入中是否发生了变化。

参考：

- [vLLM 0.25.1 `nvfp4_utils.cuh`](https://github.com/vllm-project/vllm/blob/v0.25.1/csrc/libtorch_stable/quantization/fp4/nvfp4_utils.cuh)
- [vLLM 0.25.1 NVFP4 quantization tests](https://github.com/vllm-project/vllm/blob/v0.25.1/tests/kernels/quantization/test_nvfp4_quant.py)
- [NVIDIA Transformer Engine NVFP4 specification](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html)
