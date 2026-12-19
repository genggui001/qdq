# SM80 / SM90 FlashAttention FP8 QDQ

qdq 1.3.0 集成推荐版 267，量化、前向和完整反向均为提前编译的 CUDA C++。
完整源码在 `csrc/flash_attn_fp8_qdq/`，FlashAttention/CUTLASS 头文件在 `third_party/`。
不依赖实验目录、独立 attention 包、运行时编译器或普通 `flash-attn` 包。

开启 `QDQ_BUILD_FLASH_ATTN=1` 后，同一份扩展包含 SM80（A100）与 SM90（H100、H20）
的机器码。两种架构使用同一套 BF16 Tensor Core + FP8 QDQ 算法，SM90 也执行 QDQ。
下方推荐版 267 的历史性能、精度与验收数据均来自 A100，不代表 SM90 的实测结果。

## 当前交付版本

推荐版 267 已通过实验 268 的完整复测：D32/64/96/128/160/192/224/256，
dense/varlen、1K/4K/8K/16K/32K/64K，以及 MHA/MQA、混合 pack、非因果和动态 scale。
本包用同一份 CUDA 源码与固定模板参数从零构建，参数清单见 `_build_config.py`，
来源与哈希见 `release_manifest.json`。推荐结果对应默认 `deterministic=False`。

- D32/64/96/160/224 前向使用各自 FA2 调度。
- 标准 head dimension 的普通 attention 采用 FA2 融合反向骨架与 guarded dS 舍入残差补偿；
  D128 短序列、非标准 D、dropout、window、softcap、ALiBi 使用既有回退路径。
- D128 前向先做 FP32 score-minus-max；2K <= min(MAXQ, MAXK) < 16K 使用四 warp 反向，
  保留已经验收的近常量 K 和大幅值输入精度修复。
- D256 普通 attention 在短序列和原生前向中都先用 FP32 计算 QK 与当前行最大值之差，
  再乘缩放因子，计算 exp2 后乘 256，避免先缩放两个接近的分数导致 P 跨过 E4M3 舍入边界。
  history 保存未缩放的 QK 最大值，LSE 保持原有单位。融合反向和确定性反向均按相同顺序重建 P。
  SM90 的 D256 融合反向用 CUTLASS 将两个 FP32 权重直接舍入到 E4M3，再无损展开并乘 FP32 行系数。
  SM80 保留软件舍入。两种架构的矩阵运算仍采用 BF16 输入和 FP32 累加。
- 长度、最大长度上界、batch 和 pack 均为运行时参数，不触发 Attention JIT。

A100/BF16/varlen/B1/H16:4/causal/K=Q+17，F 包含 QKV QDQ、B 包含 STE，
scale 预先提供；两种子共 14 样本取中位数。CUDA Event 含主机提交造成的 GPU 空闲间隙。

| D256 Q | QKV QDQ+FA2 F | 推荐267 F | QKV QDQ+FA2 B | 推荐267 B |
|---|---:|---:|---:|---:|
| 4096 | 1.738 ms | 1.265 ms | 2.896 ms | 3.474 ms |
| 16384 | 14.075 ms | 14.414 ms | 37.889 ms | 43.365 ms |
| 32768 | 48.486 ms | 54.577 ms | 150.085 ms | 167.501 ms |
| 65536 | 193.084 ms | 216.897 ms | 589.856 ms | 666.789 ms |

312 个精度输入的 out/dQ/dK/dV 共 1248 项相对上一推荐版的回归门槛全部通过。
参考为独立 FP64 online P×256 E4M3 + identity STE；不是本次重新测量 H20 原生 FA3。
普通随机输入最坏 relative-L2：out 0.1699%、dQ 0.2550%、dK 0.2560%、dV 0.2919%。
D128 4K 近常量 K 历史输入 dQ 为 0.1861%；D128 64K amp64 历史输入 dQ/dK 最大
绝对误差 3.77e-5/3.24e-5，其真梯度接近零，相对误差仍大。没有保证所有分布精度。D128 Q193/K271 的一个近常量 K 历史输入 dQ 仍为约 6.55%，
短序列回退反向没有获得 4K 修复的收益；发布测试保留该已知误差的回归门槛。
198 个精度用例使用完整 query loss；114 个（包括 32K/64K）使用 12 个 query 的 loss，
并检查全部 dK/dV。完整 F/B 表见 [推荐版评测](attention_267_benchmark.md)。

下方历史迁移章节仅描述当时版本，以本节及本次 wheel 验证记录为准。

## 1.3.0 发布验收

源码实现提交为 `501ab3b1bc2b4a615aee745583912966b2f3350b`，对应推荐版 267。
三个环境均从源码构建 20 个 CUDA 扩展，隔离安装 wheel 后通过整个 qdq 项目的全部
196 项测试，无失败、错误或跳过；两个 PyTorch 2.13 环境各有 14 条上游弃用警告。
没有替换训练环境中原有安装；请安装对应 wheel 后使用本版本。

每环境额外使用相同 BF16 输入、scale 和上游梯度，对 56 组输入的完整 out/dQ/dK/dV
各重复三次核对，覆盖全部标准 D、短序列至 64K、近常量 K、amp64 和混合 pack。
三个环境的 out/dK/dV 均与验收版267逐位一致；dQ 的差异属于允许的 FP32 atomic 累加波动。

| 环境 | 最大 dQ relative-L2 差异（相对验收267） |
|---|---:|
| opencompass | 0.004960% |
| megatron-next-torch-29 | 0.004948% |
| ms-swift-cuda-132 | 0.005233% |

主环境对全部 20 个扩展的 151 个设备函数、552744 条 SASS 指令逐项核对，零差异。
32 组配对 F/B 测速：F 耗时增加最多 0.35%，B 最多 0.64%，F+B 最多 0.42%；
方法为 varlen、B1/H16:4、causal、K=Q+17、给定 scale，全部标准 D、1K/4K/16K/64K，
各预热后交错测量 11 次。这个发布核验对照验收267，不是新测 H20。

初次新增测试曾错误要求所有 D128 短序列近常量 K 的 dQ 误差低于1%。
完整评测已经记录同类旧误差；现固定其历史输入并要求不超过既有误差的1.02倍。
算子没有为此改变，4K/64K 修复仍保留严格回归检查。初测及复测记录均已归档。

A100 统一发布目录：`/mnt/nas/home/genggui/code/nvfp4/dist/release-1.3.0/`，
包含三个 ABI 各自的 wheel、完整源码归档、SHA256 和验收清单。
原始验收记录：`/mnt/nas/home/genggui/code/flash-attention-fp8-qdq-artifacts/continuous-optimization/269_qdq_release/`。

## 编译与安装

目标平台为 Linux x86_64、SM80 或 SM90。构建环境需要匹配下表中的一行。

| conda 环境 | Python | PyTorch | CUDA Toolkit |
|---|---|---|---|
| opencompass | 3.10 | 2.13.0+cu129 | 12.9 |
| megatron-next-torch-29 | 3.12 | 2.9.1+cu128 | 12.8 |
| ms-swift-cuda-132 | 3.12 | 2.13.0+cu132 | 13.2 |

每个环境使用自己的 Python、PyTorch、nvcc 从源码编译 20 个 CUDA 扩展。
wheel 的 build tag 标识 Torch、CUDA 和 `sm80sm90`。加载扩展前校验 Python、Torch、
C++ ABI 和构建目标。构建脚本固定同时生成这两种架构的机器码，无需设置
`TORCH_CUDA_ARCH_LIST`，也不依赖构建机可见的 GPU。
源码和所需的 FlashAttention/CUTLASS 头文件包含在仓库及源码归档中。

在已安装 nvcc、Ninja、setuptools 和 wheel 的目标 Conda 环境中，从仓库根目录安装。

```bash
QDQ_BUILD_FLASH_ATTN=1 CUDA_HOME="$CONDA_PREFIX" MAX_JOBS=4 \
CC=/usr/bin/gcc CXX=/usr/bin/g++ \
python -m pip install . --no-deps --no-build-isolation --force-reinstall

# 无需 GPU，检查扩展加载和哈希。build.sm 应为 [80, 90]。
python -m qdq.flash_attn
# 在 A100 服务器使用指定的 6 号卡。其他机器按实际可用设备选择。
CUDA_VISIBLE_DEVICES=6 python -m qdq.flash_attn --check-cuda
```

只需构建 wheel 时，保留上面的环境变量，把安装命令换为
`python -m pip wheel . --no-deps --no-build-isolation -w dist`。
普通 `pip install .` 仍是可选后端的轻量安装；
`[flash-attn]` extra 不会自行触发 CUDA 构建。
三个环境不能共用含 `.so` 的 editable 源码目录。

Attention 的运行不再调用 Triton JIT，不要求或打包固定 PTXAS 13.3.33，
安装完整 wheel 后不需要 nvcc。nvcc/PTXAS 仅在源码构建时使用所在环境的版本。
项目中其他量化算子的 Triton/torch.compile 路径保持不变。

### 三环境构建脚本

```bash
# 复制干净源码、分别编译 wheel、隔离安装、跑整个 qdq 项目的全部测试。
python3 scripts/build_three_envs.py

# 每个 wheel 通过全量测试后再安装进对应 conda 环境，并复测。
python3 scripts/build_three_envs.py --install
```

默认使用 `~/miniconda3/envs/` 下表列环境。GPU 测试只使用物理卡 6，
以 UUID 限定可见设备并加文件锁；构建时隐藏 GPU。
脚本不更换 Torch/Triton/CUDA。缺少 pytest 时只在测试目录安装测试依赖。

产物位于 `dist/three-envs/<时间戳>/<环境名>/`，包含 wheel、编译/测试日志、JUnit XML
和隔离安装目录；`summary.json` 汇总结果。可用 `--output-dir` 指定新的输出目录、
`--env` 选择环境、`--conda-root` 指定环境根目录、`--max-jobs` 限制编译并发。
`--gpu-lock` 可复用实验锁，`--cache-root` 可复用其他量化算子的编译缓存。
`--skip-tests` 只编译，不能和 `--install` 同用。

`python -m qdq.flash_attn` 校验 Python/扩展哈希并报告
`backend="cuda-cpp-aot"`、`runtime_compilation=false`、`length_specialization=false`。
`--check-cuda` 才检查 GPU。普通 `import qdq` 不加载 Attention 扩展。
公开模式仍只接受 `qdq_mode="fa3"`，`FLASH_ATTN_FP8_QDQ_BACKEND` 保持未设置或 `auto`。

## 动态 pack 与长度

`max_seqlen_q/k`、总 token 数、batch 数和 CUDA `cu_seqlens` 均是运行时参数。
改变这些数值只改变 grid、循环边界和 workspace 大小，不生成新代码、不调用编译器，
也不需要按 32K/64K 分桶。head_dim 的固定模板在构建 wheel 时已全部编译。

`max_seqlen_q/k` 可以是实际最大值或更大的上界；实际访问根据每条序列的前缀边界掩码。
更大的上界可能分配更多 workspace 或空 CTA，建议传入实际最大值。
支持空序列、非整 tile 长度、dense 和 varlen。
长度以 int32 表示，总 Q/K token 数须小于 INT_MAX，batch/head 数受 CUDA grid 限制，
实际最大可运行长度还取决于显存。这里的“任意长度”不意味着无限显存。

算子自身不因长度编译；外层 `torch.compile` 的 shape guard 或 CUDA Graph 的固定地址/shape
约束属于调用框架，变化长度时不能直接复用旧 CUDA Graph。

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

输入/输出及最终 dQ/dK/dV 为 BF16。QKV 用 FP32 除以 scale、饱和到 ±448、以 nearest-even 舍入到 E4M3，码值无损存放在 BF16 中进行 Tensor Core GEMM。QK/PV 累加和在线 softmax 状态为 FP32。送入 PV 的在线未归一化权重按 `P*256 -> E4M3` 舍入；分母保持未量化权重的 FP32 求和。后续 rescale、归一化和 value_scale 恢复遵循基线实现。

QKV/P 量化采用 identity STE，running max/rescale 按基线语义 stop-gradient。默认反向在适用形状上采用 FA2 融合骨架，dQ 的 FP32 atomic 累加不保证逐位确定。
`deterministic=True` 或启用 `torch.use_deterministic_algorithms(True)` 时使用固定顺序回退反向；
速度与舍入误差可能不同，尤其近常量 K 的残差补偿收益不适用于该旧反向。
其余功能仍使用已经保留的 CUDA 回退实现。

## 历史数值限制（迁移前版本）

正式版本号表示固定实现和安装交付，不代表修复已有数值偏差，也不承诺与 Hopper 逐位相同。

以下为迁移前推荐版在 2026-09-28 的历史实测，不能当作 CUDA 迁移后的重新测量：相对 H20 原生 FA3 FP8，24 个常规前向案例误差中位数 0.5055%；105 个有效案例中位数 0.4381%，最坏 6.7007%（D256、Q193/K271、amp64）。3 个原生非有限案例未计入有效统计。

相对独立 FP64 + identity-STE 参考，64K 普通输入 dQ/dK/dV relative-L2 为 0.2282%/0.2245%/0.2238%；一个 amp64 压力样本为 83.4888%/79.0706%/0.0784%，另一个种子的 dQ/dK 为 3.47%/3.25%。64K 近常量输入 dQ 仍约 5.82%。长序列精度采用首/中/尾 12 个 query 的 loss 和全部 KV，不代表全 loss 精度验证。原生 FA3 在所测版本不支持 FP8 backward；这些不是相对原生 FP8 backward 的误差。

以上均为历史数据，不是推荐267的测量。当前修复和残余误差见本文开头及推荐版评测。

## 接入回归验证

完成开发安装后，现有 QDQ 测试保持原入口。Attention GPU 测试显式启用，未启用时跳过：

```bash
CUDA_VISIBLE_DEVICES=6 QDQ_TEST_FLASH_ATTN=1 python -m pytest tests -q
```

测试已安装的 wheel 时，增加 `-o pythonpath=` 并将仓库根目录加入 `PYTHONPATH`，
避免 pytest 的 `src` 路径优先于被测安装包。

性能和完整张量对照在 `experiments/`，不属于 pip 公共 API。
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

## 1.2.0 CUDA 迁移验收

2026-10-12，在 A100 物理卡 6 上对照原已安装 qdq 1.1.1 推荐版。
这里的误差衡量 CUDA 迁移造成的额外变化，不是重新对照 H20 原生 FA3 FP8。

三个部署环境分别从干净源码编译五个原生扩展并隔离安装 wheel，均通过全部 145 项测试，
没有失败或跳过；包含整个 qdq 项目原有算子和 Attention。
`opencompass` / `ms-swift-cuda-132` 各有 14 条上游 `torch.jit.script_method` 弃用警告。
普通安装环境未被替换。

三个环境均使用相同输入，对 28 个案例的输出、LSE、dQ、dK、dV 做完整张量对照：
24 个案例的五项结果全部逐位一致，包括常规 D128/D256 的 32K/64K dense/varlen、
长序列 amp64/近常量和 D256 Q193/K271 amp64。
其余四个案例为 D64、D96、D192 和 local+softcap，存在归约舍入差异。
相对旧推荐版的最坏 relative-L2：输出 0.001795%，dQ 0.012482%，
dK 0.021770%，dV 0.023538%。非有限值的位置也逐项检查一致。

动态长度测试在禁止 Triton JIT、C++ JIT 和子进程启动的条件下，连续运行 116 种不同的
pack/长度组合，包含 32K/64K 边界的前后各一个 token，没有生成编译缓存。
另外覆盖空序列、最大长度上界、非整 tile、GQA、dropout、窗口、ALiBi 和 softcap。
动态测试的 Compute Sanitizer memcheck 为 11 项通过、0 memory errors；
修复了 D192 的 LN160 尾部仅有 32 个逻辑行、但八 warp MMA 写入 64 个物理行时的越界。
独立 FP64 参考验证 QKV/P identity STE，包含跨逻辑 P tile 的反向。

配对速度使用 BF16、varlen、batch=1、Hq/Hkv=16/4、causal、Q=N/K=N+17，
相同输入和给定 scale，预热后 CUDA Graph 交错采样 9 次并取 GPU F+B 中位数。
不包含旧版第一次遇到长度时的 JIT 开销，也不包含调用方计算 scale 的开销。

| head_dim | Q 长度 | 旧推荐版 F+B | CUDA 版 F+B | 时间增加 |
|---|---:|---:|---:|---:|
| 128 | 32768 | 112.06 ms | 121.47 ms | 8.4% |
| 128 | 65536 | 445.26 ms | 480.67 ms | 8.0% |
| 256 | 32768 | 371.78 ms | 421.69 ms | 13.4% |
| 256 | 65536 | 1476.44 ms | 1680.44 ms | 13.8% |

这四个速度案例的输出与 dQ/dK/dV 全部逐位一致。
当前 CUDA 版解决了动态 pack 的反复编译问题，但预热后的速度仍慢于旧版，不能称为速度持平。

NCU 硬件计数器实测 Q4096/K4113、同样的 head 配置：

| kernel | registers/thread | 活跃 warp / 峰值 | Tensor pipe 活跃周期 / 峰值 | local load/store sectors |
|---|---:|---:|---:|---:|
| D128 dQ | 201 | 12.43% | 48.83% | 0 / 0 |
| D256 dQ | 163 | 6.25% | 27.65% | 0 / 0 |
| D256 dK/dV | 220 | 12.50% | 29.39% | 0 / 0 |

同时检查全部 12 个新 dQ/dK/dV 模板的 SASS，LDL/STL 指令均为 0。
被采样的这些 kernel 与 megatron 环境最终 wheel 的机器指令逐项一致。
这些证据排除了所测 kernel 的 local spill，后续优化应重点检查 shared memory/寄存器占用、
CTA 并发和流水线；低占用率本身不足以单独证明全部性能差距的来源。
NCU 会改变采样条件，其 kernel 时长不与上述 CUDA Graph 配对时长混用。

## CUDA 分支后续优化：214

2026-10-12，在 8778f55 的基础上，BD256 的独立 dQ 将每个原 64-key 块按升序分成
两个 32-key 物理片段，保持 reverse-64 块序与 K16 MMA 累加顺序。
量化、前向、dK/dV 和 Python 接口未改，长度仍为运行时参数。
三个 CUDA 工具链的 SASS 差分均仅包含两个 BD256 dQ 模板；其余 kernel 的机器指令一致。

D256/B1/Hq16:Hkv4/causal/Q=N/K=N+17，eager、给定 scale：
两组新种子，每版本每例各 9 次随机交错，合并原始样本中位数。

| 场景 | 8778f55 F+B | 214 优化后 F+B | 原装 QKV QDQ+FA2 | 相对8778f55时间减少 |
|---|---:|---:|---:|---:|
| dense 32K | 422.181 ms | 384.436 ms | 198.236 ms | 8.94% |
| dense 64K | 1682.056 ms | 1531.025 ms | 782.163 ms | 8.98% |
| varlen 32K | 423.076 ms | 384.625 ms | 198.860 ms | 9.09% |
| varlen 64K | 1684.286 ms | 1532.294 ms | 782.845 ms | 9.02% |

1K/4K/8K 同样通过预定无实质回退门槛；完整结果包括冻结 aee4381 与旧 Triton 推荐版。
64K 仍约为原装 QDQ 的 1.96 倍。D128 机器码不变，没有新的速度改善。
D192 通用路径虽有改善，仍明显慢于旧 Triton 路径，尚待进一步优化。

NCU 在 D256 Q4096/K4113 实测：shared memory（含 driver）从 103680 降至 68864 bytes，
shared-memory 限制的 CTA/SM 从 1 增至 2，寄存器从 163 降至 131，活跃 warp 从
6.25% 增至 12.46%，动态 local load/store 仍为 0。

三个环境重新编译变动扩展后，各通过全部 145 项测试；48 组额外边界/MQA/窗口/dropout
对照逐位一致，23 项 memcheck 为 0 errors。12 组短/中长度和 3 组 64K 的压力输入中，
FP32 dQ、FP32 dK/dV partial、delta、最终 BF16 梯度与 8778f55 逐位一致。
两组独立 Graph 配对和 replay/eager 一致性检查也通过。
这些验证说明保留了精度，不代表修复近常量 K 等输入的已知梯度误差。

本节描述分支的后续源码与隔离编译产物。之前 `213_dynamic_pack_cuda/final/` 下的
三个 wheel 仍对应 8778f55，没有被覆盖；使用本节优化应从当前分支重新构建，
或使用 `214_cuda_dq_half_tile` 下各环境的隔离产物。生产训练环境没有自动升级。

## CUDA 分支后续优化：216

2026-10-12，在9568ad0基础上，填充head dimension改用带列掩码的16字节cp.async。
完整维度D64/128/256通过主机分流使用原指令路径；两类模板均AOT编译，
更换序列长度或pack最大长度不会生成新代码。非8倍数或未对齐地址仍使用标量加载。
QKV/P量化、FA3逻辑tile、浮点运算顺序和identity STE均不变。

A100 GPU6，D192/B1/Hq16:Hkv4/causal，varlen Q=N/K=N+17，给定scale、eager，
两组种子随机交错，完整前向＋反向中位数：

| Q | 9568ad0 | 216 | 原装QKV QDQ+FA2 | 相对9568ad0耗时降低 |
|---|---:|---:|---:|---:|
| 4K | 36.167 ms | 11.527 ms | 3.454 ms | 68.13% |
| 16K | 622.777 ms | 170.994 ms | 36.516 ms | 72.54% |
| 32K | 2690.427 ms | 684.564 ms | 138.509 ms | 74.56% |
| 64K | 11439.401 ms | 2744.440 ms | 548.921 ms | 76.01% |

64K仍约为原装QDQ的5倍，也仍慢于安装中的旧Triton实现（2292.330 ms）。
D128/D256主场景没有新的算术或指令改变，所有主测速通过预定回退门槛。
完整主测速64例、2400条随机交错样本；Graph、动态amax、混合长pack分开报告。

三个环境各155项测试全部通过；每环境57个device函数的SASS匹配预期完整/填充分支。
304个边界案例、15个FP32中间值探针与9568ad0严格逐字节一致，包含64K；
33项memcheck无错误。动态长度测试禁止编译入口和子进程，首次attention调用及
116组新长度/pack配置仍完成前后向，未写入编译缓存。

八组近期H20原生FA3 FP8参考在A100重新计算，输出/LSE差异与9568ad0一致。
这轮没有精度改善。D192 64K新种子近常量K的独立STE dQ误差仍为3.44%，
参考是首中尾12个query loss与全部KV，并非原生FA3 FP8 backward。
不同种子误差不能当作版本间精度改进。
同组amp64压力输入的dQ/dK相对误差为14.63%/13.37%，参考范数约
0.00497/0.00547、最大绝对误差约8.58e-5/8.25e-5；这项残余误差同样未修复。

完整原始样本、NCU、失败记录和三环境隔离产物保存在
`216_padded_aot_dispatch`。本节为源码分支更新；原有wheel和生产环境未被覆盖。
使用此版本需从当前分支重新构建，或使用该目录内对应环境的隔离包。

## CUDA 分支后续优化：217

2026-10-12，在4b975e2基础上，仅展开BD>128前向的概率求和sub循环。
原有求和顺序、QKV/P量化、逻辑tile和identity STE均不变；长度仍为运行时参数，
不会因为更换pack的MAXK生成代码。三个环境均从五个translation units干净重编译。

NCU D192/Q4096实测local读写从21,233,664/28,311,552 sectors降到0/0。
动态指令略增加，occupancy仍约6.25%，不能把local消除说成主要瓶颈已解决。

A100 GPU6，BF16/B1/Hq16:Hkv4/causal，varlen K=Q+17，给定scale、eager；
以下为独立holdout两种子随机交错的中位数，单位ms。F/B/F+B各自取中位数。
旧Triton版沿用历史默认调度，保留已有CUDA前向/dKV优化，dQ仍使用Triton。

| Q | 版本 | 前向 F | 反向 B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.884 | 25.637 | 36.521 |
| 16384 | 旧Triton推荐版 qdq1.1.1 | 65.994 | 72.567 | 138.636 |
| 16384 | CUDA216 / 4b975e2 | 84.221 | 86.861 | 171.075 |
| 16384 | CUDA217 | 82.385 | 86.864 | 169.251 |
| 32768 | 原装QKV QDQ+FA2 | 37.038 | 101.224 | 138.294 |
| 32768 | 旧Triton推荐版 qdq1.1.1 | 268.645 | 294.365 | 563.062 |
| 32768 | CUDA216 / 4b975e2 | 339.471 | 345.132 | 684.663 |
| 32768 | CUDA217 | 332.390 | 345.146 | 677.576 |
| 65536 | 原装QKV QDQ+FA2 | 144.707 | 406.404 | 551.039 |
| 65536 | 旧Triton推荐版 qdq1.1.1 | 1107.895 | 1179.969 | 2288.381 |
| 65536 | CUDA216 / 4b975e2 | 1367.631 | 1376.105 | 2743.800 |
| 65536 | CUDA217 | 1342.580 | 1376.208 | 2718.677 |

本轮完整训练耗时约改善1%，D192长序列仍慢于旧Triton和原装QDQ。
没有精度改善：304个增量构建边界案例逐字节一致；干净构建的15个探针使用各自
前向保存状态核对out32/LSE、已初始化history、delta、FP32 partial及BF16梯度，
并回放8组已有H20原生FA3参考。初筛和干净主环境二进制的57个device函数SASS一致。
三个环境各155项测试通过，33项memcheck零错误；主速度66例/1990样本，
Graph、动态amax、混合pack14例/174样本，完整结果见217_forward_register_probabilities。
D256 amp64前向误差、近常量K和amp64梯度误差仍未解决。
旧216探针共享了current前向上下文；217改成各自前向，旧证明范围不作追溯扩张。

本节更新源码分支及隔离构建产物，不覆盖生产环境和既有wheel。
三个环境的隔离包位于本轮clean/<环境名>/installed，使用新版本需重新构建或选择对应产物。

## CUDA 分支后续优化：218

2026-10-12，在ac80db1基础上，BD256通用前向复用生命周期不重叠的K/V共享内存，
并按逻辑LN选择128/192/256三个提前编译的物理scores宽度。MAXK及pack长度仍为
运行时参数，不会因此生成新代码。另在所有通用前向lane0覆盖旧state前加入
__syncwarp，修复racecheck实际发现的跨lane共享状态读写竞争。
FP32运算、MMA/求和顺序、QKV/P量化、逻辑分块与identity STE保持不变。

NCU D192/Q4096：共享内存120.320→79.360 KB/block（含驱动开销），
共享内存限制从1CTA变为2CTA，实测occupancy 6.249%→12.305%；
前向内核6.694432→4.527552ms，动态local读写均为0，动态指令略增加。

A100 GPU6，BF16/B1/Hq16:Hkv4/causal，D192，varlen K=Q+17，给定scale、eager。
以下为独立holdout两种子随机交错的中位数，单位ms；F/B/F+B各自取中位数。
旧Triton推荐版沿用qdq1.1.1默认调度，dQ使用Triton，部分前向/dKV已有CUDA优化。

| Q | 版本 | 前向 F | 反向 B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.900 | 25.635 | 36.539 |
| 16384 | 旧Triton推荐版 qdq1.1.1 | 65.952 | 72.473 | 138.445 |
| 16384 | CUDA217 / ac80db1 | 82.499 | 86.848 | 169.354 |
| 16384 | CUDA218 | 52.261 | 86.858 | 139.120 |
| 32768 | 原装QKV QDQ+FA2 | 37.065 | 101.421 | 138.467 |
| 32768 | 旧Triton推荐版 qdq1.1.1 | 268.079 | 294.006 | 562.167 |
| 32768 | CUDA217 / ac80db1 | 332.475 | 345.123 | 677.665 |
| 32768 | CUDA218 | 205.562 | 345.189 | 550.745 |
| 65536 | 原装QKV QDQ+FA2 | 144.972 | 406.512 | 551.500 |
| 65536 | 旧Triton推荐版 qdq1.1.1 | 1110.079 | 1177.144 | 2287.094 |
| 65536 | CUDA217 / ac80db1 | 1342.905 | 1376.163 | 2718.963 |
| 65536 | CUDA218 | 814.750 | 1376.147 | 2190.978 |

D192长序列F+B降低约18%–19%；32K/64K略快于旧Triton，但仍明显慢于原装QDQ。
D128/D256长序列不能套用这个收益；反向代码未变，精度也没有改善。
三个环境各155项测试通过，另33项无kernel过滤memcheck零错误；
304严格字节边界、160直接逻辑LN案例、15个各自前向保存状态的FP32/FP64梯度探针、
8组已有H20原生FA3输出回放均通过。主测速82例2550样本，补充14例174样本。
v0在测速前被racecheck拦下，旧版和候选共90条warning；失败证据完整保留。
v1的50例候选通用前向racecheck为0 errors/0 warnings，synccheck与memcheck为0。
race/sync按候选kernel过滤，不能解读为旧基线已无竞争。
三环境的5个CUDA attention translation units均干净重编译；其他未改扩展沿用旧产物。
主环境clean与初筛65个device函数SASS一致，45个非通用前向函数与旧版一致。
D256 amp64前向偏差、nearconstant和amp64梯度误差仍未解决，详见本轮REPORT。

本节更新源码分支及隔离构建产物，不覆盖生产环境和既有wheel。
三个环境的隔离包位于218_forward_shared_lifetimes/clean/<环境名>/installed。

## CUDA 分支后续优化：221

在77b9ef8基础上增加真正D192的F/dQ/dKV提前编译模板，只去掉head补到256的空算。
物理Q/K tile、逻辑LN160、量化与identity STE不变；只精确D192使用新模板。
MAXQ/MAXK仍是运行时值，pack长度变化不触发编译。三环境原有65个kernel的SASS不变，新增10个D192 kernel。

A100 GPU6，BF16/B1/Hq16:Hkv4/causal，varlen K=Q+17，给定scale、eager；两种子随机配对中位数，单位ms。
F/B/F+B分别取中位数。旧Triton为qdq1.1.1原默认调度，保留其已有CUDA优化。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.892 | 25.649 | 36.538 |
| 16384 | 旧Triton qdq1.1.1 | 65.898 | 72.420 | 138.330 |
| 16384 | CUDA218 | 52.229 | 86.893 | 139.131 |
| 16384 | CUDA221 | 47.648 | 66.489 | 114.138 |
| 32768 | 原装QKV QDQ+FA2 | 37.182 | 102.380 | 139.474 |
| 32768 | 旧Triton qdq1.1.1 | 268.176 | 293.722 | 561.885 |
| 32768 | CUDA218 | 205.910 | 345.142 | 551.152 |
| 32768 | CUDA221 | 187.851 | 263.477 | 451.323 |
| 65536 | 原装QKV QDQ+FA2 | 145.298 | 406.781 | 552.013 |
| 65536 | 旧Triton qdq1.1.1 | 1109.346 | 1181.097 | 2290.383 |
| 65536 | CUDA218 | 815.240 | 1375.968 | 2191.261 |
| 65536 | CUDA221 | 744.605 | 1049.886 | 1794.428 |

D192完整训练降低约18%；仍明显慢于原装QDQ+FA2。D128/D256内核未改，D256后向差距仍待优化。
NCU D192/4K实测F/dQ/dKV的HMMA均减少25%，local读写0；dQ驻留CTA上限2→3，dKV仍为1。
三环境各155项项目测试通过，另33项attention memcheck零错误；20组新增D192内核的mem/race/sync检查通过。
304严格字节边界、160直接LN、15独立前向状态FP32梯度探针、8组H20归档完整输出回放均通过。
44主测速例1500样本，14补充例174样本。前向和梯度精度未改变；amp64和近常量K问题仍未解决。
长序列梯度探针为首中尾12个query loss与全部KV的独立FP64 STE，不是原生FA3 backward。
隔离三环境包：221_true_d192/clean/<环境>/installed；未覆盖生产环境或既有wheel。
完整数据和来源：continuous-optimization/221_true_d192/REPORT.md；FA2差距归因另见220_fa2_dimension_audit。

## CUDA 分支后续优化：222

在e1c4fb8基础上，仅优化精确D256 dKV：预先计算Q/dO的16-byte搬运地址，并按32query步长推进全局指针。
两个输入各自保留未对齐fallback；K/V、Pq/dS、矩阵累加、FP32与STE不变。MAXQ/MAXK仍为运行时参数。
三个环境75个device函数中只有两个D256 dKV变化，其余73个机器指令不变。

A100 GPU6，BF16/B1/Hq16:Hkv4/causal，D256 varlen K=Q+17，给定scale、eager；两种子随机交错中位数，ms。
F/B/F+B分别取中位数；旧Triton为qdq1.1.1默认调度，保留已有CUDA优化。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 14.079 | 37.886 | 51.944 |
| 16384 | 旧Triton qdq1.1.1 | 20.102 | 73.820 | 93.948 |
| 16384 | CUDA221 | 20.144 | 77.249 | 97.374 |
| 16384 | CUDA222 | 20.103 | 73.001 | 93.129 |
| 32768 | 原装QKV QDQ+FA2 | 48.305 | 149.714 | 198.004 |
| 32768 | 旧Triton qdq1.1.1 | 77.613 | 294.748 | 372.441 |
| 32768 | CUDA221 | 77.499 | 306.694 | 384.177 |
| 32768 | CUDA222 | 77.479 | 289.123 | 366.599 |
| 65536 | 原装QKV QDQ+FA2 | 191.843 | 590.684 | 782.634 |
| 65536 | 旧Triton qdq1.1.1 | 305.719 | 1174.464 | 1480.141 |
| 65536 | CUDA221 | 305.722 | 1225.415 | 1530.934 |
| 65536 | CUDA222 | 305.585 | 1152.131 | 1457.791 |

D256/4K dKV动态warp指令减少20.78%，HMMA/LDSM/EX2不变，local读写0。
寄存器220→232，共享内存和1CTA限制不变。NCU内核时长下降不替代完整接口表。
三环境各155项测试、各28迁移对比、33项attention memcheck通过。
304严格字节边界、160直接LN、80Q/dO对齐组合以及该80组mem/race/sync检查通过。
15个独立前向状态梯度探针、8组H20归档完整输出回放通过；精度不变。
FP32dQ复用221已核验探针，因为其源码和机器指令未改；FP32dKV partial来自各版真实后向。
D256长序列梯度参考是首中尾12个query loss与全部KV的独立FP64 STE，前向history按native BM64检查，非原生FA3 backward。
44主测速例1500样本，14补充例174样本。D128/D192未改，amp64与近常量K误差仍待解决。
隔离包：222_d256_copy_plan/clean/<环境>/installed；完整数据见该目录REPORT.md。
未覆盖生产环境和既有wheel。

## CUDA 分支后续优化：223

新增真正D192的FA2式寄存器前向：BM64/LN160/4warp，P×256 E4M3、online history、identity STE语义保留。
basic场景启用；其他维度和带dropout/local/softcap/alibi的场景仍用原核。MAXQ/MAXK运行时变化不触发编译。
maxQ超过64×65535时运行时回退generic，避免新核grid.y上限。三环境各4个超大maxQ提示逐字节验证，并重跑各155项测试及28项迁移。
寄存器P消除shared scores/P中转，N160去掉物理N192尾部空算，query块扩大并重叠K/V搬运。
归约和累加拓扑变化，所测精度无实质退步；不保证逐位一致。五个既有native扩展不变，新增D192扩展。

A100 GPU6，BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整接口；两种子交错中位数，ms。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.928 | 25.640 | 36.569 |
| 16384 | 旧Triton qdq1.1.1默认调度 | 66.020 | 72.522 | 138.516 |
| 16384 | CUDA222 | 47.698 | 66.474 | 114.179 |
| 16384 | CUDA223 | 12.810 | 66.469 | 79.272 |
| 32768 | 原装QKV QDQ+FA2 | 37.162 | 102.659 | 139.879 |
| 32768 | 旧Triton qdq1.1.1默认调度 | 268.578 | 293.954 | 562.635 |
| 32768 | CUDA222 | 187.924 | 263.532 | 451.502 |
| 32768 | CUDA223 | 48.752 | 264.080 | 312.997 |
| 65536 | 原装QKV QDQ+FA2 | 145.172 | 406.821 | 552.034 |
| 65536 | 旧Triton qdq1.1.1默认调度 | 1109.402 | 1178.367 | 2287.937 |
| 65536 | CUDA222 | 744.899 | 1050.244 | 1795.416 |
| 65536 | CUDA223 | 187.473 | 1050.194 | 1237.627 |

三环境各155项测试与28迁移对比完成，8组真实H20归档回放、30组FP64初筛、9组独立自身前向梯度探针无实质精度退步。
64K梯度参考覆盖12个query loss与全部KV，不是原生FA3 FP8 backward；nearconstant dQ约9.48%仍未解决。
实际Pq系数的120次边界检查覆盖9个midpoint两侧。40测速例904样本包含Graph、动态amax和混合pack。
实际SASS/NCU证实D192前向有spill：动态local读/写5672960/909824 sector；仍比旧核更快。
新增前向44组mem/race/sync检查零错误。完整接口冷启动在未修改的quantize内部报一条cuKernelGetFunction API诊断，原版同样复现；尚未根治。
只读cudaFuncGetAttributes预加载该量化核后，完整接口44组memcheck零错误。没有关闭API报告，也没有把预热加入生产代码；原始日志保留。
D192/Q193完整耗时约增加0.011ms，未触发预设实质回退门槛；详细数据与限制见223_d192_register_forward/REPORT.md。
隔离包：223_d192_register_forward/clean/<环境>/installed。未覆盖生产包和既有wheel。

## CUDA 分支后续优化：225

D192/LN160/无extras的dKV按实际token数量与SM数进行runtime调度，仅大网格将两个完整64行子块与32行尾块分开。尾块使用4warp和真实32行MMA布局，避免8warp的64物理行空算。
调度条件：tq>=2048、maxq>=2048、(tk//160-(batch-1))*hq>=2*SM，且下界为正；其余保留单网格。SM数来自已有device props，不改变params结构或Python边界。
保持QKV/P量化、P×256、history、identity STE及每个K行的query累加顺序。两个新模板AOT构建，MAXQ/MAXK/pack变化不产生新代码。
三环境75个原有device函数SASS不变，只新增2个核；其余五个native扩展hash不变。

A100 GPU6，D192 BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整接口，两种子交错中位数，ms。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.869 | 25.639 | 36.508 |
| 16384 | 旧Triton qdq1.1.1默认调度 | 65.957 | 72.579 | 138.536 |
| 16384 | CUDA223 | 12.849 | 66.462 | 79.312 |
| 16384 | CUDA225 | 12.866 | 60.027 | 72.893 |
| 32768 | 原装QKV QDQ+FA2 | 37.164 | 102.309 | 139.678 |
| 32768 | 旧Triton qdq1.1.1默认调度 | 267.846 | 294.138 | 562.053 |
| 32768 | CUDA223 | 48.478 | 263.786 | 312.264 |
| 32768 | CUDA225 | 48.283 | 237.482 | 285.825 |
| 65536 | 原装QKV QDQ+FA2 | 145.189 | 407.247 | 552.220 |
| 65536 | 旧Triton qdq1.1.1默认调度 | 1109.964 | 1177.439 | 2287.339 |
| 65536 | CUDA223 | 187.396 | 1050.165 | 1237.640 |
| 65536 | CUDA225 | 187.352 | 946.552 | 1133.583 |

三环境各155项全项目测试、28迁移案例、12个大MAXQ/MAXK网格边界通过。
49个公开接口/FP32 partial严格字节对比、80个对齐/LN/选项组合、44个安全边界通过。9个自身前向独立FP64 STE探针误差指标不变；不声称原生FA3 FP8 backward。
8组真实H20归档回放前向out/LSE不变。困难梯度和amp64精度仍未解决。22主测速例590样本、14补充例174样本、36网格例540样本、36不均匀pack例540样本。
NCU动态HMMA减少约16.15%，所有被测新核local读写为0，实际SO与动态PC逐项对应。
完整公开接口冷启动仍报一条原版也存在的quantize cuKernelGetFunction API诊断。只读元数据预查询后44公开例与80对齐例全kernel memcheck通过；80对齐例包含达到分流条件的真实32行尾部，新核race/sync零错误。未关闭API报告，未在生产加入预查询。
详情及全部限制见225_d192_runtime_dispatch/REPORT.md。隔离包在225_d192_runtime_dispatch/clean/<环境>/installed；生产包与wheel未覆盖。

## CUDA 分支后续优化：226

Exact D192、无extras的64行dKV子块，在query循环外预计算Q/dO各三个16-byte片段的行、shared地址和global地址；每轮只递增指针。Q/dO独立对齐回退保留，32行tail不变。
量化、P×256、history、STE、MMA/FP32顺序、225运行时分流均不变；MAXQ/MAXK/pack不产生新代码。
三环境77个device函数只有generic D192 basic和split full两核变化，其余75个及五个其他native扩展hash不变。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17、给定scale eager完整训练，两新种子交错中位数，ms。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.886 | 25.642 | 36.526 |
| 16384 | 旧Triton qdq1.1.1默认调度 | 65.897 | 72.578 | 138.510 |
| 16384 | CUDA225 | 12.825 | 60.038 | 72.879 |
| 16384 | CUDA226 | 12.874 | 57.936 | 70.809 |
| 32768 | 原装QKV QDQ+FA2 | 37.117 | 102.601 | 139.887 |
| 32768 | 旧Triton qdq1.1.1默认调度 | 268.117 | 294.429 | 562.603 |
| 32768 | CUDA225 | 48.282 | 237.454 | 285.719 |
| 32768 | CUDA226 | 48.280 | 229.633 | 277.907 |
| 65536 | 原装QKV QDQ+FA2 | 145.217 | 406.753 | 552.353 |
| 65536 | 旧Triton qdq1.1.1默认调度 | 1110.196 | 1179.159 | 2289.220 |
| 65536 | CUDA225 | 186.846 | 945.730 | 1132.811 |
| 65536 | CUDA226 | 187.063 | 913.495 | 1100.756 |

三环境各155项全项目测试、28迁移精度对比、12大MAXQ/MAXK网格边界通过。
49严格字节/FP32 partial、80分块与独立Q/dO对齐组合、44安全边界、9自身前向独立FP64 STE探针、8真实H20归档回放通过；所测数值不变，困难精度问题仍保留，不称原生FA3 FP8 backward。
22主测速例590样本、14补充例174样本、36网格与36偏斜pack例各360样本，包含Graph、动态amax和混合长pack。
实际SASS及动态PC确认full warp指令减少14.4023%，HMMA不变，动态local读写0；tail指令不变。full寄存器204→216，仍1CTA。
冷启动仍有原版已存在的quantize cuKernelGetFunction API诊断；只读元数据预查询后全kernel memcheck与所选dKV的race/sync通过。API报告未关闭，生产未加预查询。
详情见226_d192_full_copy_plan/REPORT.md；隔离包在clean/<环境>/installed。生产包、wheel和nvfp4/main未覆盖。

## CUDA 分支后续优化：227

Exact D192、无extras的32行dKV尾块，将Q/dO各六个16-byte片段的行、shared地址和global地址移出query循环；每轮递增指针。Q/dO独立对齐回退保留，64行full机器指令不变。
量化、P×256、history、STE、MMA/FP32顺序与运行时分流未变，MAXQ/MAXK/pack变化不会生成新代码。
三环境77个device函数只有split tail一核变化，其他76个和其余五个native扩展不变。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整训练，两种子随机交错中位数，ms。

| Q | 版本 | F | B | F+B |
|---|---|---:|---:|---:|
| 16384 | 原装QKV QDQ+FA2 | 10.910 | 25.644 | 36.555 |
| 16384 | 旧Triton qdq1.1.1默认调度 | 65.962 | 72.387 | 138.408 |
| 16384 | CUDA226 | 12.868 | 57.922 | 70.795 |
| 16384 | CUDA227 | 12.896 | 56.706 | 69.603 |
| 32768 | 原装QKV QDQ+FA2 | 37.197 | 102.508 | 139.863 |
| 32768 | 旧Triton qdq1.1.1默认调度 | 267.914 | 293.755 | 561.672 |
| 32768 | CUDA226 | 48.356 | 229.683 | 278.048 |
| 32768 | CUDA227 | 48.361 | 224.996 | 273.371 |
| 65536 | 原装QKV QDQ+FA2 | 145.195 | 406.842 | 552.133 |
| 65536 | 旧Triton qdq1.1.1默认调度 | 1109.153 | 1177.803 | 2287.902 |
| 65536 | CUDA226 | 187.132 | 913.919 | 1101.086 |
| 65536 | CUDA227 | 187.048 | 894.181 | 1081.161 |

三环境各155全项目测试、28迁移精度、12大MAXQ/MAXK边界通过；49严格字节/FP32partial、80对齐、44安全、9自身前向独立FP64STE、8真实H20归档回放通过。所测数值不变，不宣称精度改善或原生FA3 FP8 backward。
22主测速例590样本、14补充例174样本、36网格与36偏斜pack例各360样本，覆盖Graph、动态amax和混合pack。
实际SASS及动态PC确认tail warp指令减少31.6543%，HMMA不变，动态local读写0。tail寄存器173→234，实测仍2CTA。
冷启动既有quantize cuKernelGetFunction API诊断仍在；只读元数据预查询后memcheck及所选dKV race/sync通过。API报告未关闭，生产未加预查询。
详情227_d192_tail_copy_plan/REPORT.md，三环境隔离包在clean/<环境>/installed。生产包、wheel和nvfp4/main未覆盖。

## CUDA 分支后续优化：228

Exact D256、无extras的dQ，将K/V各八个16-byte片段的shared swizzle地址与global基址移出循环，按reverse64/块内0,32顺序递增指针。K/V独立对齐回退保留。
QKV/P量化、P×256、history、identity STE、MMA及FP32累加顺序未变；前向和dKV未改。MAXQ/MAXK/pack均为运行时数据，77个AOT device函数数量不变。
实际SASS只有一个dQ核变化，动态warp指令减少46.9507%，HMMA不变；动态LDL/STL和硬件local读写均0。寄存器131→165，shared仍限制2CTA。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整训练；两个种子随机交错中位数，ms。

| D | Q | 版本 | F | B | F+B |
|---|---|---|---:|---:|---:|
| 128 | 16384 | 原装QKV QDQ+FA2 | 7.050 | 14.526 | 21.574 |
| 128 | 16384 | 旧Triton qdq1.1.1默认调度 | 7.562 | 23.158 | 30.748 |
| 128 | 16384 | CUDA227 | 7.564 | 25.700 | 33.241 |
| 128 | 16384 | CUDA228 | 7.522 | 25.658 | 33.229 |
| 192 | 16384 | 原装QKV QDQ+FA2 | 10.927 | 25.639 | 36.563 |
| 192 | 16384 | 旧Triton qdq1.1.1默认调度 | 65.943 | 72.532 | 138.447 |
| 192 | 16384 | CUDA227 | 12.816 | 56.705 | 69.518 |
| 192 | 16384 | CUDA228 | 12.954 | 56.714 | 69.651 |
| 256 | 16384 | 原装QKV QDQ+FA2 | 14.101 | 37.830 | 51.910 |
| 256 | 16384 | 旧Triton qdq1.1.1默认调度 | 20.151 | 73.671 | 93.795 |
| 256 | 16384 | CUDA227 | 20.104 | 73.007 | 93.121 |
| 256 | 16384 | CUDA228 | 20.120 | 69.908 | 90.023 |
| 256 | 32768 | 原装QKV QDQ+FA2 | 48.364 | 150.064 | 198.279 |
| 256 | 32768 | 旧Triton qdq1.1.1默认调度 | 77.550 | 294.642 | 372.224 |
| 256 | 32768 | CUDA227 | 77.522 | 289.097 | 366.654 |
| 256 | 32768 | CUDA228 | 77.558 | 276.709 | 354.235 |
| 256 | 65536 | 原装QKV QDQ+FA2 | 192.357 | 590.505 | 782.811 |
| 256 | 65536 | 旧Triton qdq1.1.1默认调度 | 305.553 | 1173.941 | 1479.441 |
| 256 | 65536 | CUDA227 | 305.403 | 1152.042 | 1457.443 |
| 256 | 65536 | CUDA228 | 305.421 | 1102.068 | 1407.533 |

三环境各155全项目测试、28迁移对比、12大MAXQ/MAXK网格边界通过；59严格字节/FP32partial、80独立K/V对齐、44安全、9自身前向独立FP64STE、8真实H20归档回放通过。所测数值与227一致，不宣称精度改善或原生FA3 FP8 backward。
22主测速例590样本、14补充例206样本、36网格和36偏斜pack例各360样本，包含Graph、动态amax与混合pack。所有个例退步均单独审查。
冷启动既有quantize cuKernelGetFunction API诊断仍存在；只读元数据预查询后memcheck及所选D256 dQ race/sync通过。API报告未关闭，生产未加预查询。
详见228_d256_dq_copy_plan/REPORT.md。三环境隔离包clean/<环境>/installed；生产包、wheel及nvfp4/main未覆盖。

## CUDA 分支后续优化：229

Exact D256、无extras的dKV，对完整有效的K/Q内部tile只执行一次统一边界判断，随后使用原来的两次FP32 RN乘法。所有query/key尾部、逻辑尾块、causal边界仍执行原逐元素mask。
QKV/P量化、P×256、history、identity STE、MMA及FP32累加顺序未变；前向和dQ未改。MAXQ/MAXK/pack均为运行时数据，77个AOT device函数数量不变。
实际SASS只有一个dKV核变化，动态warp指令减少11.4658%，HMMA不变；动态LDL/STL和硬件local读写均0。寄存器232→237，仍限制1CTA。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整训练；两个种子随机交错中位数，ms。

| D | Q | 版本 | F | B | F+B |
|---|---|---|---:|---:|---:|
| 128 | 16384 | 原装QKV QDQ+FA2 | 7.078 | 14.526 | 21.594 |
| 128 | 16384 | 旧Triton qdq1.1.1默认调度 | 7.573 | 23.180 | 30.757 |
| 128 | 16384 | CUDA228 | 7.552 | 25.650 | 33.198 |
| 128 | 16384 | CUDA229 | 7.552 | 25.739 | 33.370 |
| 192 | 16384 | 原装QKV QDQ+FA2 | 10.898 | 25.636 | 36.529 |
| 192 | 16384 | 旧Triton qdq1.1.1默认调度 | 65.917 | 72.574 | 138.497 |
| 192 | 16384 | CUDA228 | 12.888 | 56.709 | 69.581 |
| 192 | 16384 | CUDA229 | 12.807 | 56.707 | 69.524 |
| 256 | 16384 | 原装QKV QDQ+FA2 | 14.150 | 37.844 | 51.943 |
| 256 | 16384 | 旧Triton qdq1.1.1默认调度 | 20.246 | 73.662 | 93.924 |
| 256 | 16384 | CUDA228 | 20.204 | 69.916 | 90.120 |
| 256 | 16384 | CUDA229 | 20.190 | 66.896 | 87.102 |
| 256 | 32768 | 原装QKV QDQ+FA2 | 48.367 | 150.233 | 198.535 |
| 256 | 32768 | 旧Triton qdq1.1.1默认调度 | 77.537 | 294.725 | 372.308 |
| 256 | 32768 | CUDA228 | 77.458 | 276.604 | 354.063 |
| 256 | 32768 | CUDA229 | 77.482 | 264.833 | 342.303 |
| 256 | 65536 | 原装QKV QDQ+FA2 | 192.241 | 590.209 | 782.564 |
| 256 | 65536 | 旧Triton qdq1.1.1默认调度 | 305.582 | 1173.332 | 1478.808 |
| 256 | 65536 | CUDA228 | 305.655 | 1102.540 | 1408.338 |
| 256 | 65536 | CUDA229 | 305.581 | 1054.812 | 1360.505 |

三环境各155全项目测试、28迁移对比、12大MAXQ/MAXK网格边界通过；89严格字节/FP32partial、80独立Q/dO对齐、44安全、9自身前向独立FP64STE、8真实H20归档及12新增193/32K/64K原生参考通过。所测数值与228一致，不宣称精度改善或原生FA3 FP8 backward。
22主测速例590样本、14补充例206样本、36网格和36偏斜pack例各360样本，包含Graph、动态amax与混合pack。H4/2K原始单seed异常保留；一次12例264样本eager/Graph复测通过非退步门槛，因果解释尚未证实。
冷启动既有quantize cuKernelGetFunction API诊断仍存在；只读元数据预查询后memcheck及所选D256 dKV race/sync通过。API报告未关闭，生产未加预查询。
详见229_d256_dq_copy_plan/REPORT.md。三环境隔离包clean/<环境>/installed；生产包、wheel及nvfp4/main未覆盖。

## CUDA 分支后续优化：230

Exact D192、无extras的dQ，对六个16-byte K/V片段按三步row/col周期预计算global基址和shared swizzle地址；片段i+3保持原列并增加16行。K/V独立不对齐回退保留。
QKV/P量化、P×256、history、identity STE、MMA及FP32累加顺序未变；前向和dKV未改。MAXQ/MAXK/pack均为运行时数据，77个AOT device函数数量不变。
实际SASS只有一个D192 dQ核变化，动态warp指令减少42.2716%，HMMA不变；动态LDL/STL和硬件local读写均0。寄存器128→155，实际资源仍限制3CTA。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整训练；两个种子随机交错中位数，ms。

| D | Q | 版本 | F | B | F+B |
|---|---|---|---:|---:|---:|
| 128 | 16384 | 原装QKV QDQ+FA2 | 7.070 | 14.519 | 21.549 |
| 128 | 16384 | 旧Triton qdq1.1.1默认调度 | 7.550 | 23.098 | 30.691 |
| 128 | 16384 | CUDA229 | 7.533 | 25.657 | 33.187 |
| 128 | 16384 | CUDA230 | 7.533 | 25.646 | 33.178 |
| 192 | 16384 | 原装QKV QDQ+FA2 | 10.892 | 25.638 | 36.529 |
| 192 | 16384 | 旧Triton qdq1.1.1默认调度 | 65.985 | 72.577 | 138.544 |
| 192 | 16384 | CUDA229 | 12.866 | 56.718 | 69.593 |
| 192 | 16384 | CUDA230 | 12.914 | 53.406 | 66.317 |
| 256 | 16384 | 原装QKV QDQ+FA2 | 14.100 | 37.840 | 51.929 |
| 256 | 16384 | 旧Triton qdq1.1.1默认调度 | 20.183 | 73.721 | 93.872 |
| 256 | 16384 | CUDA229 | 20.165 | 66.879 | 87.034 |
| 256 | 16384 | CUDA230 | 20.168 | 66.883 | 87.043 |
| 192 | 32768 | 原装QKV QDQ+FA2 | 37.245 | 102.396 | 139.654 |
| 192 | 32768 | 旧Triton qdq1.1.1默认调度 | 268.098 | 293.519 | 561.732 |
| 192 | 32768 | CUDA229 | 48.315 | 225.049 | 273.358 |
| 192 | 32768 | CUDA230 | 48.247 | 211.893 | 260.137 |
| 192 | 65536 | 原装QKV QDQ+FA2 | 145.129 | 407.166 | 552.610 |
| 192 | 65536 | 旧Triton qdq1.1.1默认调度 | 1109.160 | 1178.157 | 2287.165 |
| 192 | 65536 | CUDA229 | 187.385 | 894.508 | 1081.888 |
| 192 | 65536 | CUDA230 | 187.142 | 842.239 | 1029.539 |

三环境各155全项目测试、28迁移对比、12大MAXQ/MAXK网格边界通过；59严格字节/FP32partial、80独立K/V对齐、44安全、9自身前向独立FP64STE、8真实H20归档及229的12个193/32K/64K原生参考回放通过。所测数值与229一致，不宣称精度改善或原生FA3 FP8 backward。
22主测速例590样本、14补充例206样本、36网格和36偏斜pack例各360样本，包含Graph、动态amax与混合pack。每个seed的实质退步独立审查，原样本均保留。
冷启动既有quantize cuKernelGetFunction API诊断仍存在；只读元数据预查询后memcheck及所选D192 dQ race/sync通过。API报告未关闭，生产未加预查询。
详见230_d192_dq_copy_plan/REPORT.md。三环境隔离包clean/<环境>/installed；生产包、wheel及nvfp4/main未覆盖。

## CUDA 分支后续优化：234

Exact D192、无extras的dKV扩展内部完整块快路：只有整个物理Rows×BM块都位于有效query、logical K与causal边界内时，跳过逐元素mask；边界与尾块保留原mask。三种D192 basic dKV核改变，其他74个AOT函数及另外五个扩展不变。
不改变Rows、搬运、P×256/E4M3、history、QKV量化、identity STE、矩阵顺序、FP32算术或host调度。MAXQ/MAXK/pack仍为运行时值。
full动态warp指令减少13.1268%，tail减少12.6448%，各自HMMA不变；动态local读写和LDL/STL为0。寄存器各增加4个，CTA上限各自仍为1/2。

A100 GPU6、BF16/B1/H16:4/causal，varlen K=Q+17，给定scale eager完整接口；独立两个新seed随机交错中位数，ms。

| D | Q | 版本 | F | B | F+B |
|---|---|---|---:|---:|---:|
| 128 | 16384 | 原装QKV QDQ+FA2 | 7.033 | 14.522 | 21.566 |
| 128 | 16384 | 旧Triton qdq1.1.1默认调度 | 7.534 | 23.136 | 30.726 |
| 128 | 16384 | CUDA230 | 7.539 | 25.687 | 33.235 |
| 128 | 16384 | CUDA234 | 7.525 | 25.621 | 33.211 |
| 192 | 16384 | 原装QKV QDQ+FA2 | 10.922 | 25.643 | 36.566 |
| 192 | 16384 | 旧Triton qdq1.1.1默认调度 | 66.002 | 72.536 | 138.502 |
| 192 | 16384 | CUDA230 | 12.866 | 53.411 | 66.279 |
| 192 | 16384 | CUDA234 | 12.891 | 50.722 | 63.609 |
| 256 | 16384 | 原装QKV QDQ+FA2 | 14.112 | 37.832 | 51.909 |
| 256 | 16384 | 旧Triton qdq1.1.1默认调度 | 20.130 | 73.720 | 93.822 |
| 256 | 16384 | CUDA230 | 20.088 | 66.888 | 86.972 |
| 256 | 16384 | CUDA234 | 20.076 | 66.898 | 86.974 |
| 192 | 32768 | 原装QKV QDQ+FA2 | 37.176 | 102.662 | 139.926 |
| 192 | 32768 | 旧Triton qdq1.1.1默认调度 | 268.150 | 293.359 | 561.462 |
| 192 | 32768 | CUDA230 | 48.308 | 211.743 | 260.054 |
| 192 | 32768 | CUDA234 | 48.225 | 200.720 | 248.913 |
| 192 | 65536 | 原装QKV QDQ+FA2 | 145.433 | 407.647 | 553.321 |
| 192 | 65536 | 旧Triton qdq1.1.1默认调度 | 1108.781 | 1177.692 | 2286.739 |
| 192 | 65536 | CUDA230 | 186.862 | 842.124 | 1029.171 |
| 192 | 65536 | CUDA234 | 186.590 | 799.523 | 986.428 |

三环境各155全项目测试、28迁移对比、12大MAXQ/MAXK边界通过；59公开字节/FP32partial、84对齐/边界（含4个实际split的Q/dO不对齐）、44安全、9独立FP64 STE、20真实H20归档回放通过。数值与230一致，不宣称精度改善或原生FA3 FP8 backward。
主测速26例690样本、14补充例206样本、36网格和36偏斜pack各360样本。Graph、动态amax、混合pack及逐seed退步审查完整保留。
冷启动既有quantize cuKernelGetFunction API诊断仍存在；只读元数据预查询后memcheck及D192 dKV race/sync通过。API报告未关闭，生产没有加入预查询。
详见234_d192_dkv_interior_mask/REPORT.md；三环境隔离包clean/<环境>/installed。生产安装、已有wheel及nvfp4/main未覆盖。

## CUDA 分支后续优化：236

Exact D256/basic dKV的dK/dV consumer保留3个LDSM共享地址基址。3个读取自身lane的unsigned shuffle在CTA初始化执行，固定机器码中的地址生命周期；共享读取/MMA顺序、P×256/E4M3/history、identity STE、搬运、同步及host运行时调度不变。
77个AOT函数只改变D256 basic dKV一核，其他76个及另5个扩展不变。动态warp指令336346656→317581088（减少5.5792%），HMMA/LDSM不变，动态local读写及LDL/STL为0；寄存器237→240，CTA资源上限仍1。235普通源码hoist无效且已淘汰。

A100 GPU6、BF16/B1/H16:4/causal、varlen K=Q+17，给定scale eager完整接口；两个独立新seed随机交错中位数，ms。

| D | Q | 版本 | F | B | F+B |
|---|---|---|---:|---:|---:|
| 128 | 16384 | 原装QKV QDQ+FA2 | 7.053 | 14.525 | 21.528 |
| 128 | 16384 | 旧Triton qdq1.1.1默认调度 | 7.570 | 23.138 | 30.688 |
| 128 | 16384 | CUDA234 | 7.569 | 25.570 | 33.141 |
| 128 | 16384 | CUDA236 | 7.559 | 25.631 | 33.214 |
| 192 | 16384 | 原装QKV QDQ+FA2 | 10.919 | 25.631 | 36.549 |
| 192 | 16384 | 旧Triton qdq1.1.1默认调度 | 66.020 | 72.421 | 138.437 |
| 192 | 16384 | CUDA234 | 12.823 | 50.709 | 63.527 |
| 192 | 16384 | CUDA236 | 12.907 | 50.697 | 63.598 |
| 256 | 16384 | 原装QKV QDQ+FA2 | 14.115 | 37.837 | 51.951 |
| 256 | 16384 | 旧Triton qdq1.1.1默认调度 | 20.210 | 73.668 | 93.881 |
| 256 | 16384 | CUDA234 | 20.176 | 66.894 | 87.077 |
| 256 | 16384 | CUDA236 | 20.177 | 65.948 | 86.129 |
| 256 | 32768 | 原装QKV QDQ+FA2 | 48.424 | 150.003 | 198.562 |
| 256 | 32768 | 旧Triton qdq1.1.1默认调度 | 77.532 | 294.612 | 372.092 |
| 256 | 32768 | CUDA234 | 77.496 | 264.827 | 342.334 |
| 256 | 32768 | CUDA236 | 77.519 | 260.794 | 338.306 |
| 256 | 65536 | 原装QKV QDQ+FA2 | 192.292 | 589.563 | 781.828 |
| 256 | 65536 | 旧Triton qdq1.1.1默认调度 | 305.613 | 1172.393 | 1478.169 |
| 256 | 65536 | CUDA234 | 305.341 | 1054.175 | 1359.429 |
| 256 | 65536 | CUDA236 | 305.588 | 1037.820 | 1343.313 |

三环境各155全项目测试、28迁移对比、12大MAXQ/MAXK网格边界通过；59公开字节/FP32partial、84对齐/LN（含4长序列Q/dO不对齐）、44安全、9独立FP64 STE、20真实H20归档回放通过。两版D256 FP32 dQ探针均重新构建，cast核验生产结果。数值与234一致，不宣称精度改善或原生FA3 FP8 backward。
主测速26例690样本、14补充例206样本、36网格与36偏斜pack各360样本，包含Graph、动态amax、混合pack和逐seed退步审查。
既有冷启动quantize cuKernelGetFunction API诊断单列保留；元数据预查询后的memcheck、D256 dKV race/sync通过。生产没有加入预查询。
详见236_d256_ldsm_lifetime/REPORT.md；隔离包clean/<环境>/installed。生产安装、wheel和nvfp4/main未覆盖。

## CUDA 分支后续优化：251 D256 前向

D256前向用4个共享地址基址和编译期偏移加载K分片，缩短地址存活范围。BM64/LN128/4warps、P×256 E4M3、softmax和MMA顺序不变。实际4K硬件计数器local读sector减少66.72%，HMMA/LDSM不变；16K至64K前向约减少28–30%，完整训练约减少6.6–6.8%。反向沿用236，250 dQ搬运实验没有收益，未合入。

三环境各161项全项目测试、83逐字节检查、28迁移对比和12大长度提示检查通过。20真实H20归档回放、9独立FP64 STE案例精度不退步；近常量梯度等既有误差未改善。cold memcheck、mem/init/race/sync检查通过。64K独立FP64仅12个输出行施加损失，不是全输出稠密损失参考。

修复旧D256原生网格的超大maxq越界：maxq>64*65535使用现有generic CUDA AOT，无长度JIT；新增4项禁止编译的回归测试。另2项测试强制执行native D256并比较独立FP64梯度。

详见251_d256_forward_qualification/REPORT.md、RECEIPT.json及249_d256_priority的NCU/SASS证据。隔离构建在clean/<环境>/installed。生产安装、nvfp4/main及旧wheel未覆盖。当前后续优先D256 dKV/dQ。

## 历史记录：1.1.1 三环境兼容验收

2026-10-10，三个表列环境分别从源码编译四个原生扩展，各自通过全部 132 项 pytest，
没有跳过 Attention。新增检查覆盖误装其他 Python/Torch/Triton/C++ ABI 的 wheel，
以及 D128 dQ 和 D256 dK/dV 优化编译路径的 CUDA Graph 反向。

三个环境分别用相同输入对照旧 A100 推荐版的 28 个案例，输出、LSE、dQ、dK、dV
共 140 个完整张量均逐位一致；覆盖 32K/64K、D256、高幅值和近常量输入。
这验证跨环境兼容性，不改变上文列出的相对 FA3/FP64 的已知误差。
此次 C++/CUDA 内核、Triton 内核和 autograd 算术源码保持不变。
