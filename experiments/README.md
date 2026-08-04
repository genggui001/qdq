# 实验代码

这里的脚本用于验证 `nvfp4-qdq` 的数值精度，不属于 pip 包的公共 API。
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
