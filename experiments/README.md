# 实验代码

这里的脚本用于验证 `qdq` 各量化格式的数值精度，不属于 pip 包的公共 API。
请先在项目根目录安装 editable package：

```bash
pip install -e .
```

## A100 BF16/QDQ 对比

```bash
python experiments/compare_bf16_nvfp4_linear.py --help
```

该脚本包括 BF16、W-only QDQ、W4A4 固定/动态 scale、CrossEntropy 以及
STE backward 精度实验。

## QDQ 性能与逐位验证

公共 API 的 A100 性能、原 PyTorch 路径对比、forward 原始位和 identity-STE
梯度检查：

```bash
PYTHONPATH=src python experiments/benchmark_qdq.py \
  --rows 65536 --hidden 2048 \
  --warmup 5 --iterations 10 --repeats 3
```

`prototype_triton_qdq.py` 保留了不同 Triton block size 的调优实验，不属于
pip 包接口。

验证 `return_qparams=True` 的默认输出对齐、`Q × scale` 反量化重构和
identity STE：

```bash
PYTHONPATH=src python experiments/validate_return_qparams.py \
  --device cuda --rows 256 --hidden 2048
```

测量返回数值 Q/scale 的物化开销：

```bash
PYTHONPATH=src python experiments/benchmark_return_qparams.py \
  --rows 65536 --hidden 2048 --experts 256 \
  --warmup 3 --iterations 10 --repeats 3
```

A100 实测的验证和性能结果见
[`results/return_qparams_a100.md`](results/return_qparams_a100.md)。

MoE FC2 输入的 per-expert global scale 融合 QDQ：

```bash
PYTHONPATH=src python experiments/benchmark_per_expert_qdq.py \
  --tokens 65536 --hidden 2048 --experts 256 \
  --warmup 3 --iterations 10 --repeats 3
```

## FP8 E4M3 KV-cache 转换对比

`compare_kv_cache_fp8.py` 对比 Torch FP8 E4M3 参考转换、vLLM
`convert_fp8` 以及实际 paged KV-cache 写入路径：

```bash
python experiments/compare_kv_cache_fp8.py --device cuda:0
```

`qdq.fp8_e4m3` 的量化阶段采用该脚本中相同的 scaled saturating conversion。

## MXFP4 与 vLLM 对齐

```bash
LD_LIBRARY_PATH=/mnt/nas/home/genggui/miniconda3/envs/k3/lib \
PYTHONPATH=src \
/mnt/nas/home/genggui/miniconda3/envs/k3/bin/python \
  experiments/compare_mxfp4_vllm.py \
  --rows 1024 --hidden 2048 --dtype bfloat16
```

脚本逐 byte 对比 packed E2M1、E8M0 scale 和 fake STE forward。如果 k3 环境
安装了 `amd-quark`，还会直接调用 vLLM `_dequant_mxfp4` 对比反量化输出；未安装
时会明确跳过该项。

MXFP4 `tokens_per_expert` 的逐 expert 数值对齐和性能对比：

```bash
PYTHONPATH=src python experiments/benchmark_mxfp4_per_expert.py \
  --tokens 65536 --hidden 2048 --experts 256 --group-size 128
```

脚本使用包含空 expert 的非均匀路由，逐 bit 对比单次整块调用与显式
`split/QDQ/cat`，同时验证 identity STE 梯度。

MXFP4 与 NVFP4 的普通动态 QDQ、MoE per-expert QDQ 性能对比（输出 Markdown）：

```bash
PYTHONPATH=src python experiments/benchmark_mxfp4_vs_nvfp4.py \
  --tokens 65536 --hidden 2048 --experts 256
```

A100 实测结果见
[`results/mxfp4_tokens_per_expert_a100.md`](results/mxfp4_tokens_per_expert_a100.md)。

## INT4 QDQ 融合性能

融合 INT4 kernel 与原始 PyTorch 算法的逐位验证和性能对比：

```bash
PYTHONPATH=src python experiments/benchmark_int4_qdq.py \
  --rows 65536 --hidden 2048 --group-size 128
```

## RTX 5090 原生 NVFP4-A4 对比

安装和运行方法见
[`README_RTX5090_NATIVE_NVFP4.md`](README_RTX5090_NATIVE_NVFP4.md)。

```bash
python experiments/compare_native_nvfp4_sm120.py --help
```

## 专家 input global scale 导出

```bash
python experiments/export_expert_global_amax.py \
  /path/to/model.safetensors \
  experiments/results/expert_input_global_amax.json
```

## 目录

- `results/`：已有实验 JSON/Markdown 输出。
- `artifacts/`：旧的归档产物。
- `requirements-rtx5090.txt`：RTX 5090/CUDA 13 原生实验依赖。

## FlashAttention FP8 QDQ 接入回归

`validate_flash_attn_fp8_qdq.py` 对照冻结的独立推荐版检查输出与梯度；
`benchmark_flash_attn_fp8_qdq.py` 使用同一套输入做配对计时。
运行方式、GPU 约束和计时口径见 [Attention 文档](../docs/flash_attn.md)。
