# `return_qparams` A100 验证与性能

测试环境：NVIDIA A100-SXM4-80GB、PyTorch 2.13.0+cu129、Triton 3.7.1。

## 数值和 STE 验证

执行：

```bash
PYTHONPATH=src python experiments/validate_return_qparams.py \
  --device cuda --rows 256 --hidden 2048
```

NVFP4 dynamic case 自动扩展到 `[4096,2048]`，以覆盖大张量的编译
Triton 快速路径。`raw mismatch` 是对底层 byte 的逐个比较。

| 方法 | 与默认 QDQ raw mismatch | Q×scale 重构 mismatch | Q dtype | scale shape | STE |
|---|---:|---:|---|---|---|
| FP8 E4M3 per-tensor | 0 | 0 | float8_e4m3fn | `()` | 通过 |
| FP8 E4M3 per-token | 0 | 0 | float8_e4m3fn | `(256,1)` | 通过 |
| INT4 group-16 | 0 | 0 | bfloat16 | `(256,128)` | 通过 |
| INT4 group-128 | 0 | 0 | bfloat16 | `(256,16)` | 通过 |
| MXFP4 group-32 | 0 | 0 | bfloat16 | `(256,64)` | 通过 |
| MXFP4 group-128 | 0 | 0 | bfloat16 | `(256,16)` | 通过 |
| NVFP4 fixed global scale | 0 | 0 | bfloat16 | `(256,128)` | 通过 |
| NVFP4 dynamic global amax | 0 | 0 | bfloat16 | `(4096,128)` | 通过 |
| NVFP4 per-expert global amax | 0 | 0 | bfloat16 | `(256,128)` | 通过 |

## `[65536,2048]` 物化开销

执行：

```bash
PYTHONPATH=src python experiments/benchmark_return_qparams.py \
  --rows 65536 --hidden 2048 --experts 256 \
  --warmup 3 --iterations 10 --repeats 3
```

| 方法 | 默认 QDQ (ms) | 返回 Q/scale (ms) | 耗时倍率 |
|---|---:|---:|---:|
| FP8 E4M3 per-token | 4.564890 | 4.517581 | 0.990× |
| INT4 group-128 | 0.317542 | 0.512410 | 1.614× |
| MXFP4 group-32 | 0.612352 | 1.386496 | 2.264× |
| MXFP4 group-128 | 0.609178 | 0.597504 | 0.981× |
| NVFP4 fixed global scale | 0.355021 | 0.542413 | 1.528× |
| NVFP4 dynamic global amax | 0.543130 | 0.727245 | 1.339× |
| NVFP4 per-expert global amax | 0.617267 | 0.799539 | 1.295× |

这些结果表明返回接口没有拆成 quantize + dequantize 两个 kernel；额外成本主要
来自完整 numerical Q 与 scale 的写出。接近 `1.0×` 的项目表示额外写出在该
kernel 的计算或访存调度中被隐藏，不表示没有新增输出显存。MXFP4 group-32 的
Q 写出成本最明显。因此训练主路径不消费中间量时，应保留默认
`return_qparams=False`。
