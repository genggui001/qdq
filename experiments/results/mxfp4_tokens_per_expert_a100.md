# MXFP4 `tokens_per_expert` 精度与 QDQ 性能测试

测试日期：2026-08-28

## 测试环境

- GPU：NVIDIA A100-SXM4-80GB
- PyTorch：2.13.0+cu129
- Triton：3.7.1
- 输入：BF16 `[65536, 2048]`
- MoE：256 experts，非均匀 token 分配，其中 64 个空 expert
- QDQ 对比：CUDA Event；10 次统一 warmup，每组 20 次调用，共 5 组取 median；
  6 个 fake-QDQ case 与 4 个融合前后基线 case 轮转交错测量

## `tokens_per_expert` 精度验证

对以下三种结果进行了逐 byte 比较：

1. 显式 `torch.split`，逐 expert 调用 MXFP4 QDQ，再 `torch.cat`；
2. 单次调用，传入 CUDA `tokens_per_expert`；
3. 单次调用，传入 Python `tokens_per_expert`。

大规模 A100 测试使用 `group_size=128`：

| 检查项 | mismatch |
|---|---:|
| CUDA counts forward vs split/QDQ/cat | 0 |
| Python counts forward vs split/QDQ/cat | 0 |
| identity STE gradient vs upstream gradient | 0 |

CPU 参数化回归测试另外覆盖了：

- BF16 和 FP16；
- `group_size=32` 和 `group_size=128`；
- 空 expert、单 token expert 和高度不均匀 expert；
- Python sequence 与 CPU integer Tensor counts；
- 非法维度、非整数、负数及 token 总数不匹配。

MXFP4 的 E8M0 scale 在每个 token 行内沿 hidden 维分组计算，不跨 token。因此
expert 边界不会改变其数值，单次整块 QDQ 与逐 expert QDQ 在数学上等价。传入
`tokens_per_expert` 时无需构造 split/cat。

## 避免 split/cat 的收益

配置：BF16 `[65536, 2048]`，256 experts，`group_size=128`；1 次 warmup，
3 次测量取 median。

| MXFP4 调用方式 | 延迟 (ms) | 相对 split/cat 加速 |
|---|---:|---:|
| 显式 split/QDQ/cat | 13.087744 | 1.000× |
| 单次调用，CUDA counts | 0.806912 | 16.220× |
| 单次调用，Python counts | 0.821248 | 15.936× |

CUDA counts 没有触发 host 同步；Python counts 会在调用端执行合法性校验，因此
热路径推荐直接传 Megatron 已有的 CUDA integer Tensor。CUDA Tensor 为避免同步
只校验 shape/dtype，counts 非负且总和等于 token 数由调用方保证。

## fake MXFP4 与 fake NVFP4 性能对比

### MXFP4 融合 QDQ 加速

| group_size | two-pass quant + dequant (ms) | fused QDQ (ms) | 加速比 |
|---:|---:|---:|---:|
| 32 | 1.291366 | 0.614349 | 2.102× |
| 128 | 1.213133 | 0.609843 | 1.989× |

### 普通动态 QDQ

| 方法 | scale 范围 | group_size | 延迟 (ms) | 有效带宽 (GB/s) | 相对 NVFP4 |
|---|---|---:|---:|---:|---:|
| `fake_mxfp4_quantization_ste` | 逐行 E8M0 block | 32 | 0.614502 | 873.67 | 0.888× |
| `fake_mxfp4_quantization_ste` | 逐行 E8M0 block | 128 | 0.608768 | 881.90 | 0.896× |
| `fake_nvfp4_quantization_ste` | tensor-wide 动态 global amax + FP8 block | 16 | 0.545485 | 984.21 | 1.000× |

### MoE `tokens_per_expert` QDQ

| 方法 | scale 范围 | group_size | 延迟 (ms) | 有效带宽 (GB/s) | 相对 NVFP4 |
|---|---|---:|---:|---:|---:|
| `fake_mxfp4_quantization_ste` | 逐行 E8M0 block；expert 边界不影响数值 | 32 | 0.613222 | 875.49 | 1.200× |
| `fake_mxfp4_quantization_ste` | 逐行 E8M0 block；expert 边界不影响数值 | 128 | 0.609434 | 880.93 | 1.207× |
| `fake_nvfp4_quantization_ste` | 每 expert 动态 global amax + FP8 block | 16 | 0.735744 | 729.70 | 1.000× |

有效带宽仅按 BF16 输入和输出各读取/写入一次，即 4 bytes/value 计算，不包含
量化临时张量流量。MXFP4 与 NVFP4 的 scale 语义不同，这些数据比较的是当前
fake-QDQ 实现速度，并不表示两种量化格式数值等价。

MXFP4 fake-QDQ 现在使用单 Triton kernel，在寄存器中完成 E8M0 scale、E2M1
RNE 和反量化，不再物化 packed FP4 与 scale。相同交错测量协议下，融合相对
two-pass 路径加速约 1.99–2.10×。普通 QDQ 中 MXFP4 比 NVFP4 慢约 11–12%；
MoE per-expert 场景中，MXFP4 无需计算 expert global amax，因此比 NVFP4 的
per-expert 路径快约 20%。两种 `group_size` 的延迟接近，表明大输入下已主要受
逐元素数据流和 E2M1 转换限制。

## 复现命令

验证 `tokens_per_expert` 的逐 bit 一致性及 split/cat 开销：

```bash
LD_LIBRARY_PATH=/mnt/nas/home/genggui/miniconda3/envs/k3/lib \
PYTHONPATH=src \
/mnt/nas/home/genggui/miniconda3/envs/k3/bin/python \
  experiments/benchmark_mxfp4_per_expert.py \
  --tokens 65536 --hidden 2048 --experts 256 \
  --group-size 128 --dtype bfloat16 --warmup 1 --iterations 3
```

输出 MXFP4 与 NVFP4 Markdown 性能表：

```bash
LD_LIBRARY_PATH=/mnt/nas/home/genggui/miniconda3/envs/k3/lib \
PYTHONPATH=src \
/mnt/nas/home/genggui/miniconda3/envs/k3/bin/python \
  experiments/benchmark_mxfp4_vs_nvfp4.py \
  --tokens 65536 --hidden 2048 --experts 256 \
  --dtype bfloat16 --warmup 10 --iterations 20 --repeats 5
```
