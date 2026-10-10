# qdq 1.1.0：A100 FlashAttention FP8 QDQ 接入验证

日期：2026-10-10。目标项目 `/mnt/nas/home/genggui/code/nvfp4`，分支
`feat/flash-attn-fp8-qdq`，从 `c46f10e` 接入。推荐内核基线 `4b7b06e`，
对照为独立正式版 v1.0.0（发行提交 `a1fdf81`）。

## 接入内容

- `qdq.flash_attn` 提供 dense/varlen 两个接口，同时从 `qdq` 顶层导出。
- 保留推荐版 QKV/P E4M3、P×256 和 STE backward，以及拆分 dQ/dKV。
- 内核文件仅更换导入路径，编译器仅更换默认缓存路径；AST 检查通过。
- 可选源码构建产生 4 个 SM80 CUDA 扩展；完整 wheel 附带固定 PTXAS 13.3.33。
- 默认 wheel 不包含原生扩展和 PTXAS，构建 metadata 不导入 torch/Triton；
  新接口延迟加载，不影响原有 QDQ 算子。
- 806 个依赖源码/头文件/许可证的哈希已固定，源码归档逐文件校验通过。

## 验证结果

全部 GPU 工作仅在 A100 物理卡6执行，UUID
`GPU-bf853058-3fc4-6484-e2e2-c5a4e53e12ab`，并使用已有 GPU6 实验锁。
环境为 Python 3.12、torch 2.9.1+cu128、Triton 3.5.1；native 从源码以 CUDA 12.8/GCC 11 构建。

- 完整 wheel 隔离安装：**127 项测试通过**，包含项目原有量化测试和新增 Attention 测试。
- 轻量 wheel、无 GPU：**76 项通过，51 项按 GPU/后端条件跳过**。
- **28 个案例的 output、LSE、dQ、dK、dV 均与独立推荐版逐元素一致**。
- 覆盖 dense/varlen、D64/96/128/192/256、GQA/MQA/MHA、空子序列、
  local/softcap、32K/64K，以及 D256 Q193/K271 amp64 和长序列压力输入。
- 独立单块 FP64+STE、dense/varlen 梯度一致性、CUDA Graph backward 测试通过。
- 独立虚拟环境中的可编辑安装通过：4 项导入检查、8 项 GPU/STE/Graph 测试。
- 源目录已有开发二进制时重新构建轻量 wheel，确认仍不包含扩展、PTXAS 或 build manifest。
- 完整与轻量 wheel 的 RECORD、许可证、工具哈希及可执行权限检查通过。

## 配对性能

同一张卡、给定 scale、两个固定种子；每实现每案例10个交错样本，预热后测完整公开接口。
下表为训练 F+B 的 CUDA Event 中位数（ms）。

| 案例 | 独立推荐版 F+B | qdq 接入版 F+B | 耗时变化 |
|---|---:|---:|---:|
| dense4096 | 2.717 | 2.716 | -0.038% |
| var4096 | 2.792 | 2.778 | -0.495% |
| dense32768 | 111.996 | 112.003 | +0.006% |
| var32768 | 112.261 | 112.369 | +0.096% |
| dense65536 | 445.688 | 445.699 | +0.002% |
| var65536 | 446.645 | 446.780 | +0.030% |
| d256_var32768 | 371.807 | 371.469 | -0.091% |
| d256_var65536 | 1481.410 | 1481.279 | -0.009% |
| var_mixed64k | 456.418 | 456.373 | -0.010% |

独立 no_grad 前向变化范围：-0.283% 至 +0.762%。

训练反向变化范围：-0.124% 至 +0.019%。

训练总耗时变化范围：-0.495% 至 +0.096%。

没有测到明显回退。此接入没有进行内核优化；独立前向 F 不应与训练 B 相加代替 F+B。
原始逐样本数据见 [timing JSON](flash_attn_fp8_qdq_timing.json)，
逐案例一致性结果见 [validation JSON](flash_attn_fp8_qdq_validation.json)。

## 精度含义

这里验证的是接入前后实现保持一致，不代表降低了相对原生 FA3 FP8 的误差。
独立版本已有的 amp64/近常量压力误差仍然存在；原生 FA3 FP8 backward 在此前
所测版本不可用，因此不能把本次 backward 一致性称为与原生 FA3 FP8 backward 的比较。
详细数值范围和训练接口约束见 [使用文档](../../docs/flash_attn.md)。

## 安装

完整 A100 wheel 位于仓库 `dist/qdq-1.1.0-cp312-cp312-linux_x86_64.whl`。
在匹配的 Python/PyTorch 环境中执行：

```bash
python -m pip install --no-deps dist/qdq-1.1.0-cp312-cp312-linux_x86_64.whl
CUDA_VISIBLE_DEVICES=6 python -m qdq.flash_attn --check-cuda
```

本次验证在隔离安装目录和独立虚拟环境中完成，不覆盖现有训练环境的 qdq。
源码构建、开发安装及接口示例见 [使用文档](../../docs/flash_attn.md)。
