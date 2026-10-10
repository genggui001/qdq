# A100 FlashAttention FP8 QDQ

`qdq.flash_attn` 收入正式推荐版 v1.0.0 的两个训练接口，内核基线为
`4b7b06e0be16fc336511b8037bd6f7ae39e18c75`，独立发行提交为
`a1fdf8134690f10e69248f2c2e8cfae13d1d98e3`。安装后的实现不依赖独立
`flash-attn-fp8-qdq` 或普通 `flash-attn` 包。

## 安装完整 A100 版本

验证环境均为 Linux x86_64、A100 / SM80：

| conda 环境 | Python | PyTorch | Triton | CUDA Toolkit |
|---|---|---|---|---|
| opencompass | 3.10 | 2.13.0+cu129 | 3.7.1 | 12.9 |
| megatron-next-torch-29 | 3.12 | 2.9.1+cu128 | 3.5.1 | 12.8 |
| ms-swift-cuda-132 | 3.12 | 2.13.0+cu132 | 3.7.1 | 13.2 |

每个环境分别从同一份 C++/CUDA 源码编译四个 `.so`，不跨环境复用扩展。
wheel 文件名中的 build tag 标识 Torch/CUDA；导入 Attention 前还会核对构建清单中的
Python、Torch、Triton 和 C++ ABI，装错 wheel 会报明确错误。
Triton 3.5.1 / 3.7.1 均保留原 PTXAS 优化路径和 PTX 8.7 / SM80 校验。

普通 `pip install -e .` 或 `pip wheel .` 保持现有轻量安装，
可以导入新接口，但调用 Attention 需要显式构建/安装其后端。
`[flash-attn]` extra 只约束 Python 依赖，不会自行启用 CUDA 扩展构建。

完整 wheel 包含四个 CUDA 扩展、固定的 NVIDIA PTXAS 13.3.33 及许可证：

```bash
# 例：megatron-next-torch-29 环境；另两个环境必须用各自生成的 wheel。
python -m pip install --no-deps qdq-1.1.1-1torch291cu128-cp312-cp312-linux_x86_64.whl
CUDA_VISIBLE_DEVICES=6 python -m qdq.flash_attn --check-cuda
```

普通 `py3-none-any` wheel 不含这些可选二进制。上述 `6` 是本项目测试机获准使用的物理卡；
应用应在启动 Python 前按实际设备分配设置。安装 wheel 不需要 nvcc；首次运行新形状
仍需要 Triton JIT，应先 warmup 再计时或捕获 CUDA Graph。

源码构建使用所在环境匹配的 CUDA Toolkit 和 GCC 11。源码中附带了需要的 CUDA/CUTLASS 头文件。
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
全新 checkout 可以从 NVIDIA 官方 CUDA redistribution 归档取得它：

```bash
mkdir -p /tmp/qdq-ptxas-13.3.33
cd /tmp/qdq-ptxas-13.3.33
curl -fL -o cuda_nvcc.tar.xz \
  https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.3.33-archive.tar.xz
echo '93b098bda4a562ebf3541523ce82adc43f106a81dcf28bcbf8f0d8e093d1c66f  cuda_nvcc.tar.xz' | sha256sum -c -
tar -xf cuda_nvcc.tar.xz cuda_nvcc-linux-x86_64-13.3.33-archive/bin/ptxas
export QDQ_FLASH_ATTN_PTXAS=/tmp/qdq-ptxas-13.3.33/cuda_nvcc-linux-x86_64-13.3.33-archive/bin/ptxas
```

这只提取固定 PTXAS，不替换三个环境中用于原生扩展编译的 nvcc。
单环境开发安装时，把前面构建命令中的 `python -m pip wheel ...` 换为
`python -m pip install -e . --no-deps --no-build-isolation`，保留其构建环境变量。
三个环境使用不同编译产物；不要让它们共享同一个包含 `.so` 的 editable 源码目录。

### 固定三个环境的一键构建

项目提供 `scripts/build_three_envs.py`，默认使用 `~/miniconda3/envs/` 中的上述三个环境。
脚本顺序执行：复制干净源码、调用各环境的 Python/nvcc 构建完整 wheel、隔离安装、执行全量测试和
运行时自检。全量测试显式启用 Attention，出现失败或跳过均不通过验收。
GPU 测试通过 `nvidia-smi --id=6` 取得物理卡 6 的 UUID，仅暴露该卡，测试进程加文件锁。

```bash
cd /mnt/nas/home/genggui/code/nvfp4

# 编译三个环境并跑全部测试，产物按环境分目录保存。
python3 scripts/build_three_envs.py --ptxas /path/to/ptxas-13.3.33

# 完成上述验证后，自动安装进各自 conda 环境，再跑实际安装的全量测试。
python3 scripts/build_three_envs.py --ptxas /path/to/ptxas-13.3.33 --install
```

本机已有 `src/qdq/flash_attn/_tools/ptxas` 时可省略 `--ptxas`；也可设置
`QDQ_FLASH_ATTN_PTXAS`。脚本不下载编译器、不更换 Torch/Triton/CUDA。
缺少 pytest 时仅把 pytest 8.4.2 及依赖放在测试产物目录，不写入训练环境。

默认输出为 `dist/three-envs/<时间戳>/<环境名>/`，含 `dist/`、编译日志、测试日志、JUnit XML、
独立缓存及安装目录；根目录的 `summary.json` 汇总每个阶段的结果。
`--output-dir` 可指定一个尚不存在的目录，避免旧产物污染；失败环境不会阻止后续环境继续尝试，
但脚本最终返回非零状态。`--install` 仅对通过隔离验证的环境执行安装。

可选参数：`--env opencompass`（可重复）、`--conda-root ~/miniconda3`、`--max-jobs 2`、
`--gpu-lock /path/to/shared.lock`。`--skip-tests` 只编译，不能和 `--install` 同用。
`--cache-root /path/to/cache` 可以复用按环境隔离的 JIT 缓存，仍然从零编译四个原生扩展。
普通单环境源码构建命令仍然有效，需使用该环境自己的 Python 和 CUDA_HOME。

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
它们依赖旧的独立 v1.0.0 包，需要在 `megatron-next-torch-29` 中执行。
三个部署环境的完整构建和 pytest 验收使用前述 `scripts/build_three_envs.py`。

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

## 1.1.1 三环境兼容验收

2026-10-10，三个表列环境分别从源码编译四个原生扩展，各自通过全部 132 项 pytest，
没有跳过 Attention。新增检查覆盖误装其他 Python/Torch/Triton/C++ ABI 的 wheel，
以及 D128 dQ 和 D256 dK/dV 优化编译路径的 CUDA Graph 反向。

三个环境分别用相同输入对照旧 A100 推荐版的 28 个案例，输出、LSE、dQ、dK、dV
共 140 个完整张量均逐位一致；覆盖 32K/64K、D256、高幅值和近常量输入。
这验证跨环境兼容性，不改变上文列出的相对 FA3/FP64 的已知误差。
此次 C++/CUDA 内核、Triton 内核和 autograd 算术源码保持不变。
