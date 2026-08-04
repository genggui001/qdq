# nvfp4_qdq

`nvfp4_qdq` 是一套使用普通 PyTorch 运算实现的 NVFP4 1×16
Quantize-Dequantize（QDQ）模拟。它可以在 A100 上运行，用于训练和精度实验，
但不会打包 FP4 数据，也不会带来原生 FP4 GEMM 加速。

包的主要公共接口只有：

```python
from nvfp4_qdq import fake_nvfp4_quantization_ste
```

## 安装

在已有 PyTorch/CUDA 环境中安装：

```bash
pip install -e .
```

构建 wheel：

```bash
pip wheel . --no-deps -w dist
```

## 使用

W 和 A 使用相同的 1×16 QDQ 数学；区别只是 global scale 的来源。

```python
from nvfp4_qdq import fake_nvfp4_quantization_ste

# W：不传 scale，基于整个 W 动态计算 global amax。
w_qdq = fake_nvfp4_quantization_ste(w)

# A：基于当前 activation 动态计算 global amax。
a_dynamic_qdq = fake_nvfp4_quantization_ste(a)

# A：使用校准/训练阶段保存的固定 input global scale。
a_fixed_qdq = fake_nvfp4_quantization_ste(
    a,
    input_global_scale=131.0,
)
```

也可以传入固定 amax，内部会转换为 `input_global_scale = 2688 / global_amax`：

```python
a_qdq = fake_nvfp4_quantization_ste(a, global_amax=20.519)
```

约束与行为：

- 最后一维必须能被 16 整除。
- 输入必须是非空浮点 Tensor；通常使用 BF16 或 FP16。
- forward 返回与输入相同 shape/dtype 的 QDQ Tensor。
- backward 使用 identity STE，直接传递上游梯度。
- `input_global_scale` 与 `global_amax` 不能同时提供。
- CUDA 上量化核心通过 `torch.compile` 融合；CPU 使用 eager 参考路径。

当前实现是 1×16 block scaling。如果以后 W 改为 Transformer Engine 默认的
16×16 weight scaling，需要为 W 增加独立实现。

## 实验与测试

实验代码、RTX 5090 原生 b12x 对比和已有结果统一放在
[`experiments/`](experiments/README.md)，不会包含在安装后的 wheel 中。

运行测试：

```bash
python -m pytest -q
```
