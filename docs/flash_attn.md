# A100 FlashAttention FP8 QDQ

`qdq.flash_attn` 收入正式推荐版 v1.0.0 的两个训练接口，内核基线为
`4b7b06e0be16fc336511b8037bd6f7ae39e18c75`，独立发行提交为
`a1fdf8134690f10e69248f2c2e8cfae13d1d98e3`。安装后的实现不依赖独立
`flash-attn-fp8-qdq` 或普通 `flash-attn` 包。

## 安装完整 A100 版本

验证环境：Linux x86_64、Python 3.12、PyTorch **2.9.1+cu128**、Triton **3.5.1**、
A100 / SM80。普通 `pip install -e .` 或 `pip wheel .` 保持现有轻量安装，
可以导入新接口，但调用 Attention 需要显式构建/安装其后端。
`[flash-attn]` extra 只约束 Python 依赖，不会自行启用 CUDA 扩展构建。

完整 wheel 包含四个 CUDA 扩展、固定的 NVIDIA PTXAS 13.3.33 及许可证：

```bash
python -m pip install --no-deps qdq-1.1.0-cp312-cp312-linux_x86_64.whl
CUDA_VISIBLE_DEVICES=6 python -m qdq.flash_attn --check-cuda
```

普通 `py3-none-any` wheel 不含这些可选二进制。上述 `6` 是本项目测试机获准使用的物理卡；
应用应在启动 Python 前按实际设备分配设置。安装 wheel 不需要 nvcc；首次运行新形状
仍需要 Triton JIT，应先 warmup 再计时或捕获 CUDA Graph。

源码构建需要 CUDA 12.8 和 GCC 11。源码中附带了需要的 CUDA/CUTLASS 头文件。
PTXAS 使用显式路径传入，在构建时校验 SHA256 后复制进 wheel，安装后不依赖该路径：

```bash
QDQ_BUILD_FLASH_ATTN=1 \
QDQ_FLASH_ATTN_PTXAS=/path/to/ptxas-13.3.33 \
CUDA_HOME=/path/to/cuda-12.8 CC=/usr/bin/gcc CXX=/usr/bin/g++ MAX_JOBS=2 \
python -m pip wheel . --no-deps --no-build-isolation -w dist
```

工具也可从本项目完整 wheel 内的 `qdq/flash_attn/_tools/ptxas` 提取。
可从已交付的独立 v1.0.0 包 `flash_attn_fp8_qdq/_tools/ptxas` 取得该工具；
固定 SHA256 为 `7fdd01a4cf50e30746da98989c9272a907f491e6fd7fecfda14642e4375f88fb`。
源码仓库不提交工具二进制，不会自动下载工具。源码归档重建也需要这个显式路径。
开发安装将上面的最后一行改为 `python -m pip install -e . --no-deps --no-build-isolation`。

`python -m qdq.flash_attn` 校验源码/扩展/工具的哈希并显示实际加载路径，
只有加 `--check-cuda` 才会检查 GPU。普通 `import qdq` 不加载 Attention 内核或扩展。

默认缓存为 `${XDG_CACHE_HOME:-~/.cache}/qdq/flash_attn/mma_v1`。
`FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR` 可以指定可写缓存目录；
`FLASH_ATTN_FP8_QDQ_MMA_PTXAS` 可以覆盖运行时工具路径，但必须满足相同哈希。
这些环境变量应在首次调用 Attention 前设置。
`FLASH_ATTN_FP8_QDQ_BACKEND` 保持未设置或 `auto`，公开模式仅接受 `qdq_mode="fa3"`。

## Dense 训练

Q 为 `(batch, seqlen_q, heads_q, head_dim)`，K/V 为 `(batch, seqlen_k, heads_kv, head_dim)`，三者均是同一 GPU 上的 **原始 BF16 张量**。不要先对它们额外调用 QDQ。`heads_q` 必须能被 `heads_kv` 整除。

```python
import torch
from qdq.flash_attn import flash_attn_func_fp8_qdq

q = torch.randn(1, 4096, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, 4113, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn_like(k, requires_grad=True)
scales = [(x.detach().abs().amax().float() / 448).clamp_min(torch.finfo(torch.float32).tiny)
          for x in (q, k, v)]
out = flash_attn_func_fp8_qdq(
    q, k, v, causal=True,
    query_scale=scales[0], key_scale=scales[1], value_scale=scales[2],
)
out.backward(torch.randn_like(out))
```

## Varlen 训练

Q 为 `(total_q, heads_q, head_dim)`，K/V 为 `(total_k, heads_kv, head_dim)`。前缀数组必须是同卡、连续的 CUDA int32 张量，长度为 `batch+1`，从 0 开始，以对应总 token 数结束。允许空子序列。`max_seqlen_q/k` 是每个 batch 中的最大长度，使用 Python int。

```python
from qdq.flash_attn import flash_attn_varlen_func_fp8_qdq

qv, kv, vv = q.reshape(-1, 16, 128), k.reshape(-1, 4, 128), v.reshape(-1, 4, 128)
cq = torch.tensor([0, 4096], device=q.device, dtype=torch.int32)
ck = torch.tensor([0, 4113], device=q.device, dtype=torch.int32)
out = flash_attn_varlen_func_fp8_qdq(
    qv, kv, vv, cq, ck, 4096, 4113, causal=True,
    query_scale=scales[0], key_scale=scales[1], value_scale=scales[2],
)
```

Q/K 长度不同时使用与 FA2/FA3 一致的右下对齐 causal mask。全 mask 行返回零输出/零 dQ。scale 是同卡、正有限、单元素 FP32 **反量化系数**，即 `amax/448`，不是其倒数。scale、ALiBi slopes 不计算梯度；scale 如需跨 TP rank 同步，调用方负责 all-reduce 后传入。本包不包含通信。

两个接口保留基线的 `dropout_p`、`softmax_scale`、`causal`、`window_size`、`softcap`、`alibi_slopes`、`deterministic`、`return_attn_probs` 参数。`return_attn_probs=True` 返回 `(out, FP32 LSE, empty_tensor)`，第三项不是完整注意力矩阵。Varlen 的 `block_table` 必须为 None。本包不提供 KV cache、paged KV、二阶梯度或可训练 scale 的接口保证。

## 精度与计算语义

输入/输出及最终 dQ/dK/dV 为 BF16。QKV 用 FP32 除以 scale、饱和到 ±448、以 nearest-even 舍入到 E4M3，码值无损存放在 BF16 中进行 A100 Tensor Core GEMM。QK/PV 累加和在线 softmax 状态为 FP32。送入 PV 的在线未归一化权重按 `P*256 -> E4M3` 舍入；分母保持未量化权重的 FP32 求和。后续 rescale、归一化和 value_scale 恢复遵循基线实现。

QKV/P 量化采用 identity STE，running max/rescale 按基线语义 stop-gradient。反向保留拆分 dQ 与 dK/dV 设计。发布整理只调整模块命名、发行配置和 fa3-only 参数校验，不改变核函数算术和分块。

## 已知数值限制

正式版本号表示固定实现和安装交付，不代表修复已有数值偏差，也不承诺与 Hopper 逐位相同。

2026-09-28 实测：相对 H20 原生 FA3 FP8，24 个常规前向案例误差中位数 0.5055%；105 个有效案例中位数 0.4381%，最坏 6.7007%（D256、Q193/K271、amp64）。3 个原生非有限案例未计入有效统计。

相对独立 FP64 + identity-STE 参考，64K 普通输入 dQ/dK/dV relative-L2 为 0.2282%/0.2245%/0.2238%；一个 amp64 压力样本为 83.4888%/79.0706%/0.0784%，另一个种子的 dQ/dK 为 3.47%/3.25%。64K 近常量输入 dQ 仍约 5.82%。长序列精度采用首/中/尾 12 个 query 的 loss 和全部 KV，不代表全 loss 精度验证。原生 FA3 在所测版本不支持 FP8 backward；这些不是相对原生 FP8 backward 的误差。

上述偏差保留在本发行版。实际训练应先验证模型输入和收敛表现。

## 接入回归验证

完成开发安装后，现有 QDQ 测试保持原入口。Attention GPU 测试显式启用，未启用时跳过：

```bash
CUDA_VISIBLE_DEVICES=6 QDQ_TEST_FLASH_ATTN=1 python -m pytest tests -q
```

测试已安装的 wheel 时，增加 `-o pythonpath=` 并将仓库根目录加入 `PYTHONPATH`，
避免 pytest 的 `src` 路径优先于被测安装包。

性能和完整逐位对照在 `experiments/`，不属于 pip 公共 API。
下面的冻结实验脚本仅允许本项目 A100 物理卡 6 的 UUID：

```bash
export CUDA_VISIBLE_DEVICES=GPU-bf853058-3fc4-6484-e2e2-c5a4e53e12ab
python experiments/validate_flash_attn_fp8_qdq.py \
  --baseline-package /path/to/standalone-release-install --no-timing --output validation.json
python experiments/benchmark_flash_attn_fp8_qdq.py \
  --baseline-package /path/to/standalone-release-install --output timing.json
```

对照覆盖 28 个输出/LSE/dQ/dK/dV 案例，以及 9 个配对速度案例；包含 dense、
varlen、32K/64K、D256 Q193/K271 amp64 压力输入。使用相同输入和给定 scale，
预热后交错采样两种实现。F 是独立 no_grad 前向，B 和 F+B 是训练路径，
不能用独立 F 与 B 相加代替 F+B。接入验收以保持推荐版结果和速度为目标。

迁移保留 Tensor 返回值；`QDQResult` 仍用于原有单张量量化接口。
量化尺度计算、TP 通信和校准由调用方负责。Attention 输出不会继承 Q 的 `main_grad`。
