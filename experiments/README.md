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
