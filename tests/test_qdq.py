import inspect
import math

import pytest
import torch

import qdq
import qdq.fp8_e4m3
import qdq.int4
import qdq.mxfp4
import qdq.nvfp4
from experiments.compare_bf16_nvfp4_linear import (
    compare_linear,
    format_comparison_markdown,
)
from qdq.fp8_e4m3 import fake_fp8_e4m3_quantization_ste
from qdq import QDQResult
from qdq.fp8_e4m3._core import (
    FP8_E4M3_DTYPE as TORCH_FP8_E4M3_DTYPE,
    FP8_E4M3_MAX as TORCH_FP8_E4M3_MAX,
    _absmax_scale,
    _per_token_fp8_e4m3_quantize,
    _quantize_bfloat16_to_fp8_e4m3,
)
from qdq.int4 import fake_int4_quantization_ste
from qdq.mxfp4 import fake_mxfp4_quantization_ste
from qdq.mxfp4._core import (
    _dequant_mxfp4_reference,
    _mxfp4_quantize_reference,
    mxfp4_quantize,
)
from qdq.nvfp4 import fake_nvfp4_quantization_ste
from qdq.nvfp4._core import (
    FP8_E4M3_MIN_SUBNORMAL,
    _cast_to_fp4_e2m1,
    _nvfp4_dynamic_qdq_core,
    _nvfp4_qdq_core,
    _round_to_fp8_e4m3,
    calculate_input_global_scale,
    compiled_nvfp4_activation_qdq,
    compiled_nvfp4_weight_qdq,
    fake_nvfp4_activation_quantization_ste,
    nvfp4_activation_qdq,
    nvfp4_weight_qdq,
)


def test_public_api_exports_generic_ste():
    assert qdq.__all__ == [
        "fp8_e4m3",
        "int4",
        "mxfp4",
        "nvfp4",
        "QDQResult",
        "fake_fp8_e4m3_quantization_ste",
        "fake_int4_quantization_ste",
        "fake_mxfp4_quantization_ste",
        "fake_nvfp4_quantization_ste",
        "flash_attn",
        "flash_attn_func_fp8_qdq",
        "flash_attn_varlen_func_fp8_qdq",
    ]
    assert qdq.fp8_e4m3.__all__ == ["fake_fp8_e4m3_quantization_ste"]
    assert qdq.int4.__all__ == ["fake_int4_quantization_ste"]
    assert qdq.mxfp4.__all__ == ["fake_mxfp4_quantization_ste"]
    assert qdq.nvfp4.__all__ == ["fake_nvfp4_quantization_ste"]
    assert qdq.QDQResult is QDQResult
    assert (
        qdq.fake_fp8_e4m3_quantization_ste
        is fake_fp8_e4m3_quantization_ste
    )
    assert (
        qdq.fp8_e4m3.fake_fp8_e4m3_quantization_ste
        is fake_fp8_e4m3_quantization_ste
    )
    assert qdq.fake_int4_quantization_ste is fake_int4_quantization_ste
    assert qdq.int4.fake_int4_quantization_ste is fake_int4_quantization_ste
    assert qdq.fake_mxfp4_quantization_ste is fake_mxfp4_quantization_ste
    assert qdq.mxfp4.fake_mxfp4_quantization_ste is fake_mxfp4_quantization_ste
    assert qdq.fake_nvfp4_quantization_ste is fake_nvfp4_quantization_ste
    assert qdq.nvfp4.fake_nvfp4_quantization_ste is fake_nvfp4_quantization_ste


def test_return_qparams_is_opt_in_and_defaults_to_tensor_output():
    public_functions = (
        fake_fp8_e4m3_quantization_ste,
        fake_int4_quantization_ste,
        fake_mxfp4_quantization_ste,
        fake_nvfp4_quantization_ste,
    )
    for function in public_functions:
        parameter = inspect.signature(function).parameters["return_qparams"]
        assert parameter.default is False

    int4_output = fake_int4_quantization_ste(
        torch.randn(2, 16),
        group_size=16,
    )
    mxfp4_output = fake_mxfp4_quantization_ste(
        torch.randn(2, 32, dtype=torch.bfloat16),
    )
    nvfp4_output = fake_nvfp4_quantization_ste(
        torch.randn(2, 16, dtype=torch.bfloat16),
    )
    assert isinstance(int4_output, torch.Tensor)
    assert isinstance(mxfp4_output, torch.Tensor)
    assert isinstance(nvfp4_output, torch.Tensor)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp4_reference_exact_codebook_and_packing(dtype):
    positive = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=dtype,
    )
    negative = -positive
    x = torch.cat((positive, negative)).repeat(2).reshape(1, 32)

    packed, scale = _mxfp4_quantize_reference(x)
    expected_packed = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2,
        dtype=torch.uint8,
    ).reshape(1, 16)
    expected_scale = torch.tensor([[127]], dtype=torch.uint8)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale, expected_scale)

    dequantized = _dequant_mxfp4_reference(packed, scale, dtype)
    assert torch.equal(dequantized.view(torch.uint8), x.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp4_reference_padding_shape_dtype_and_zero(dtype):
    x = torch.zeros(2, 3, 34, dtype=dtype)
    packed, scale = _mxfp4_quantize_reference(x)
    assert packed.shape == (2, 3, 17)
    assert packed.dtype == torch.uint8
    assert scale.shape == (2, 3, 2)
    assert scale.dtype == torch.uint8
    assert torch.equal(scale, torch.zeros_like(scale))

    output = _dequant_mxfp4_reference(packed, scale, dtype)
    assert output.shape == x.shape
    assert output.dtype == dtype
    assert torch.equal(output.view(torch.uint8), x.view(torch.uint8))


def test_mxfp4_validates_dtype_and_packed_dimension():
    with pytest.raises(TypeError, match="bfloat16 or float16"):
        fake_mxfp4_quantization_ste(torch.randn(2, 32))
    with pytest.raises(ValueError, match="divisible by 2"):
        fake_mxfp4_quantization_ste(torch.randn(2, 33, dtype=torch.bfloat16))


def test_mxfp4_ste_has_identity_gradient_and_preserves_main_grad():
    x = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)
    main_grad = torch.randn_like(x)
    x.main_grad = main_grad
    output = fake_mxfp4_quantization_ste(x)
    assert output.main_grad is main_grad
    output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [32, 128])
def test_mxfp4_return_qparams_are_numerical_and_reconstruct_output(
    dtype,
    group_size,
):
    torch.manual_seed(91)
    x = torch.randn(7, 256, dtype=dtype)
    expected = fake_mxfp4_quantization_ste(x, group_size=group_size)
    result = fake_mxfp4_quantization_ste(
        x,
        group_size=group_size,
        return_qparams=True,
    )

    assert isinstance(result, QDQResult)
    assert result.q.shape == x.shape
    assert result.q.dtype == dtype
    assert result.scale.shape == (7, 256 // group_size)
    assert result.scale.dtype == torch.float32
    assert result.global_scale is None
    assert not result.q.requires_grad
    assert not result.scale.requires_grad
    assert torch.equal(result.output.view(torch.uint8), expected.view(torch.uint8))

    allowed = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,
         0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=dtype,
    )
    assert torch.isin(result.q, allowed).all()
    expanded_scale = torch.repeat_interleave(
        result.scale,
        group_size,
        dim=-1,
    )
    reconstructed = (result.q.float() * expanded_scale).to(dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("group_size", [32, 128])
def test_fused_mxfp4_return_qparams_matches_default_and_reconstructs(
    group_size,
):
    torch.manual_seed(910)
    x = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
    expected = fake_mxfp4_quantization_ste(x, group_size=group_size)
    result = fake_mxfp4_quantization_ste(
        x,
        group_size=group_size,
        return_qparams=True,
    )
    expanded_scale = torch.repeat_interleave(
        result.scale,
        group_size,
        dim=-1,
    )[..., : x.shape[-1]]
    reconstructed = (result.q.float() * expanded_scale).to(x.dtype)
    assert torch.equal(
        result.output.view(torch.uint8),
        expected.view(torch.uint8),
    )
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )


def test_mxfp4_nvfp4_compatible_arguments_preserve_numerics():
    torch.manual_seed(2026)
    x = torch.randn(6, 64, dtype=torch.bfloat16)
    baseline = fake_mxfp4_quantization_ste(x)
    global_amax = fake_mxfp4_quantization_ste(
        x,
        group_size=32,
        global_amax=20.0,
    )
    input_scale = fake_mxfp4_quantization_ste(
        x,
        input_global_scale=131.0,
    )
    per_expert = fake_mxfp4_quantization_ste(
        x,
        tokens_per_expert=[2, 0, 3, 1],
    )
    assert torch.equal(global_amax.view(torch.uint8), baseline.view(torch.uint8))
    assert torch.equal(input_scale.view(torch.uint8), baseline.view(torch.uint8))
    assert torch.equal(per_expert.view(torch.uint8), baseline.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [32, 128])
def test_mxfp4_tokens_per_expert_matches_explicit_split_cat(dtype, group_size):
    torch.manual_seed(2026)
    x = torch.randn(37, 256, dtype=dtype)
    counts = [0, 1, 7, 0, 19, 2, 0, 8]

    chunks = torch.split(x, counts, dim=0)
    expected = torch.cat(
        [
            fake_mxfp4_quantization_ste(chunk, group_size=group_size)
            if chunk.numel()
            else chunk
            for chunk in chunks
        ],
        dim=0,
    )
    actual_list = fake_mxfp4_quantization_ste(
        x,
        group_size=group_size,
        tokens_per_expert=counts,
    )
    actual_tensor = fake_mxfp4_quantization_ste(
        x,
        group_size=group_size,
        tokens_per_expert=torch.tensor(counts, dtype=torch.int64),
    )

    assert torch.equal(actual_list.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual_tensor.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("group_size", [32, 128])
def test_mxfp4_tokens_per_expert_ste_gradient_is_identity(group_size):
    x = torch.randn(13, 256, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)
    output = fake_mxfp4_quantization_ste(
        x,
        group_size=group_size,
        tokens_per_expert=[0, 1, 0, 5, 7],
    )
    output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))


def test_mxfp4_compatible_argument_validation():
    x = torch.randn(6, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive even integer"):
        fake_mxfp4_quantization_ste(x, group_size=15)
    with pytest.raises(ValueError, match="Specify only one"):
        fake_mxfp4_quantization_ste(
            x,
            global_amax=20.0,
            input_global_scale=131.0,
        )
    with pytest.raises(ValueError, match="input_global_scale"):
        fake_mxfp4_quantization_ste(x, input_global_scale=0.0)
    with pytest.raises(ValueError, match=r"sum\(tokens_per_expert\)"):
        fake_mxfp4_quantization_ste(x, tokens_per_expert=[2, 3])
    with pytest.raises(TypeError, match="must contain integers"):
        fake_mxfp4_quantization_ste(x, tokens_per_expert=[2.5, 3.5])
    with pytest.raises(ValueError, match="must be nonnegative"):
        fake_mxfp4_quantization_ste(x, tokens_per_expert=[2, -1, 5])
    with pytest.raises(ValueError, match="2D"):
        fake_mxfp4_quantization_ste(
            torch.randn(2, 3, 64, dtype=torch.bfloat16),
            tokens_per_expert=[2],
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [16, 32, 48, 128])
def test_mxfp4_configurable_group_size_matches_reference(dtype, group_size):
    torch.manual_seed(2026)
    x = torch.randn(5, 256, dtype=dtype)
    packed, scale = _mxfp4_quantize_reference(x, group_size)
    expected = _dequant_mxfp4_reference(packed, scale, dtype, group_size)
    actual = fake_mxfp4_quantization_ste(x, group_size=group_size)
    assert scale.shape == (5, (256 + group_size - 1) // group_size)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("last_dim", "group_size"),
    [(32, 32), (34, 32), (96, 32), (194, 48), (256, 128)],
)
def test_mxfp4_triton_matches_reference_raw_bits(dtype, last_dim, group_size):
    torch.manual_seed(2026)
    x = torch.randn(257, last_dim, device="cuda", dtype=dtype)
    expected_packed, expected_scale = _mxfp4_quantize_reference(x, group_size)
    packed, scale = mxfp4_quantize(x, group_size)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale, expected_scale)

    expected_qdq = _dequant_mxfp4_reference(
        expected_packed,
        expected_scale,
        dtype,
        group_size,
    )
    actual_qdq = fake_mxfp4_quantization_ste(x, group_size=group_size)
    assert torch.equal(
        actual_qdq.view(torch.uint8),
        expected_qdq.view(torch.uint8),
    )


def test_fp8_e4m3_qdq_requires_bfloat16_cuda_input():
    scale = torch.tensor(1.0, dtype=torch.float32)
    with pytest.raises(TypeError, match="Expected bfloat16 input"):
        fake_fp8_e4m3_quantization_ste(torch.randn(8), scale)
    with pytest.raises(ValueError, match="requires a CUDA input"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(8, dtype=torch.bfloat16),
            scale,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("scale_value", [0.01, 1.0])
@pytest.mark.parametrize("scale_shape", [(), (1,)])
def test_fp8_e4m3_qdq_matches_reference_conversion_bitwise(
    scale_value,
    scale_shape,
):
    device = torch.device("cuda")
    torch.manual_seed(1234)
    x = torch.randn(257, device=device, dtype=torch.bfloat16) * 16
    x[0] = 1000
    x[1] = -1000
    scale = torch.full(
        scale_shape,
        scale_value,
        device=device,
        dtype=torch.float32,
    )

    scaled = x.float() / scale
    expected_quantized = scaled.clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE)
    actual_quantized = _quantize_bfloat16_to_fp8_e4m3(x, scale)
    assert torch.equal(
        actual_quantized.view(torch.uint8),
        expected_quantized.view(torch.uint8),
    )

    expected_qdq = (expected_quantized.float() * scale).to(x.dtype)
    actual_qdq = fake_fp8_e4m3_quantization_ste(x, scale)
    assert torch.equal(actual_qdq.view(torch.uint8), expected_qdq.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fp8_e4m3_dynamic_scale_matches_reference_bitwise():
    device = torch.device("cuda")
    torch.manual_seed(4321)
    x = torch.randn(1025, device=device, dtype=torch.bfloat16) * 8

    expected_scale = x.float().abs().amax() / TORCH_FP8_E4M3_MAX
    expected_scale = expected_scale.clamp_min(torch.finfo(torch.float32).tiny)
    actual_scale = _absmax_scale(x)
    assert actual_scale.dtype == torch.float32
    assert torch.equal(actual_scale, expected_scale)

    expected_quantized = (x.float() / expected_scale).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE)
    expected_qdq = (expected_quantized.float() * expected_scale).to(x.dtype)

    omitted_scale = fake_fp8_e4m3_quantization_ste(x)
    explicit_none = fake_fp8_e4m3_quantization_ste(x, scale=None)
    assert torch.equal(
        omitted_scale.view(torch.uint8),
        expected_qdq.view(torch.uint8),
    )
    assert torch.equal(
        explicit_none.view(torch.uint8),
        expected_qdq.view(torch.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fp8_e4m3_dynamic_scale_handles_all_zero_input():
    x = torch.zeros(257, device="cuda", dtype=torch.bfloat16)
    scale = _absmax_scale(x)
    assert torch.equal(
        scale,
        torch.tensor(torch.finfo(torch.float32).tiny, device="cuda"),
    )
    output = fake_fp8_e4m3_quantization_ste(x)
    assert torch.equal(output.view(torch.uint8), x.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fp8_e4m3_ste_has_identity_gradient_and_preserves_main_grad():
    x = torch.randn(
        4,
        16,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    scale = torch.tensor(0.01, device="cuda", dtype=torch.float32)
    upstream = torch.randn_like(x)
    main_grad = torch.randn_like(x)
    x.main_grad = main_grad

    output = fake_fp8_e4m3_quantization_ste(x, scale)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.main_grad is main_grad
    output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("per_token", [False, True])
def test_fp8_e4m3_return_qparams_reconstructs_output_and_keeps_ste(per_token):
    shape = (7, 64) if per_token else (448,)
    x = torch.randn(
        shape,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    expected = fake_fp8_e4m3_quantization_ste(x, per_token=per_token)
    result = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=per_token,
        return_qparams=True,
    )
    assert isinstance(result, QDQResult)
    assert result.q.shape == x.shape
    assert result.q.dtype == TORCH_FP8_E4M3_DTYPE
    assert result.scale.dtype == torch.float32
    assert result.scale.shape == ((7, 1) if per_token else ())
    assert result.global_scale is None
    reconstructed = (result.q.float() * result.scale).to(x.dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )
    assert torch.equal(
        result.output.view(torch.uint8),
        expected.view(torch.uint8),
    )
    upstream = torch.randn_like(x)
    result.output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))
    assert not result.q.requires_grad
    assert not result.scale.requires_grad


def test_per_token_fp8_e4m3_validates_input_and_scale():
    with pytest.raises(ValueError, match=r"shape \(2, 1\)"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            torch.ones(2, dtype=torch.float32),
            per_token=True,
        )
    with pytest.raises(ValueError, match="dtype float32"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            torch.ones(2, 1, dtype=torch.bfloat16),
            per_token=True,
        )
    with pytest.raises(TypeError, match="bfloat16 or float16"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16),
            per_token=True,
        )
    with pytest.raises(ValueError, match="requires CUDA"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            per_token=True,
        )
    with pytest.raises(ValueError, match="token_group requires per_token=True"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            token_group=8,
        )
    with pytest.raises(ValueError, match="token_group must be positive"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            per_token=True,
            token_group=0,
        )
    with pytest.raises(ValueError, match="divisible by token_group=8"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 20, dtype=torch.bfloat16),
            per_token=True,
            token_group=8,
        )
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 16, dtype=torch.bfloat16),
            torch.ones(2, 1, dtype=torch.float32),
            per_token=True,
            token_group=8,
        )
    with pytest.raises(ValueError, match=r"\[..., hidden\]"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(16, dtype=torch.bfloat16),
            per_token=True,
        )
    with pytest.raises(ValueError, match=r"shape \(2, 3, 1\)"):
        fake_fp8_e4m3_quantization_ste(
            torch.randn(2, 3, 16, dtype=torch.bfloat16),
            torch.ones(2, 3, dtype=torch.float32),
            per_token=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_per_token_fp8_e4m3_quantize_and_qdq_match_reference(dtype):
    torch.manual_seed(2026)
    x = torch.randn(37, 128, device="cuda", dtype=dtype) * 8
    x[0].zero_()

    expected_scales = (
        x.abs().amax(dim=1, keepdim=True).float() / TORCH_FP8_E4M3_MAX
    ).clamp_min(torch.finfo(torch.float32).tiny)
    expected_quantized = (x.float() / expected_scales).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE)

    quantized, scales = _per_token_fp8_e4m3_quantize(x)
    assert quantized.shape == x.shape
    assert quantized.dtype == TORCH_FP8_E4M3_DTYPE
    assert scales.shape == (x.shape[0], 1)
    assert scales.dtype == torch.float32
    assert torch.equal(
        quantized.view(torch.uint8),
        expected_quantized.view(torch.uint8),
    )
    assert torch.equal(scales, expected_scales)

    expected_qdq = (expected_quantized.float() * expected_scales).to(dtype)
    actual_qdq = fake_fp8_e4m3_quantization_ste(x, per_token=True)
    assert actual_qdq.shape == x.shape
    assert actual_qdq.dtype == dtype
    assert torch.equal(
        actual_qdq.view(torch.uint8),
        expected_qdq.view(torch.uint8),
    )

    fixed_scales = torch.rand(
        x.shape[0],
        1,
        device=x.device,
        dtype=torch.float32,
    ).clamp_min(0.01)
    fixed_expected_quantized = (x.float() / fixed_scales).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE)
    fixed_quantized, returned_scales = _per_token_fp8_e4m3_quantize(
        x,
        fixed_scales,
    )
    assert returned_scales is fixed_scales
    assert torch.equal(
        fixed_quantized.view(torch.uint8),
        fixed_expected_quantized.view(torch.uint8),
    )
    fixed_expected_qdq = (
        fixed_expected_quantized.float() * fixed_scales
    ).to(dtype)
    fixed_actual_qdq = fake_fp8_e4m3_quantization_ste(
        x,
        fixed_scales,
        per_token=True,
    )
    assert torch.equal(
        fixed_actual_qdq.view(torch.uint8),
        fixed_expected_qdq.view(torch.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_per_token_fp8_e4m3_ste_has_identity_gradient():
    x = torch.randn(
        32,
        128,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    upstream = torch.randn_like(x)
    fake_fp8_e4m3_quantization_ste(x, per_token=True).backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_per_token_group_fp8_e4m3_quantize_and_qdq_match_reference(dtype):
    torch.manual_seed(2027)
    token_group = 128
    x = torch.randn(11, 512, device="cuda", dtype=dtype) * 8
    x[0, :token_group].zero_()
    num_groups = x.shape[1] // token_group
    grouped = x.unflatten(-1, (num_groups, token_group))

    expected_scales = (
        grouped.abs().amax(dim=-1).float() / TORCH_FP8_E4M3_MAX
    ).clamp_min(torch.finfo(torch.float32).tiny)
    expected_quantized = (grouped.float() / expected_scales.unsqueeze(-1)).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE).flatten(-2)

    quantized, scales = _per_token_fp8_e4m3_quantize(x, token_group=token_group)
    assert quantized.shape == x.shape
    assert quantized.dtype == TORCH_FP8_E4M3_DTYPE
    assert scales.shape == (x.shape[0], num_groups)
    assert scales.dtype == torch.float32
    assert torch.equal(
        quantized.view(torch.uint8),
        expected_quantized.view(torch.uint8),
    )
    assert torch.equal(scales, expected_scales)

    expected_qdq = (
        expected_quantized.unflatten(-1, (num_groups, token_group)).float()
        * expected_scales.unsqueeze(-1)
    ).flatten(-2).to(dtype)
    actual_qdq = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
    )
    assert actual_qdq.shape == x.shape
    assert actual_qdq.dtype == dtype
    assert torch.equal(
        actual_qdq.view(torch.uint8),
        expected_qdq.view(torch.uint8),
    )

    full_row = fake_fp8_e4m3_quantization_ste(x, per_token=True)
    grouped_as_row = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=x.shape[1],
    )
    assert torch.equal(
        grouped_as_row.view(torch.uint8),
        full_row.view(torch.uint8),
    )

    fixed_scales = torch.rand(
        x.shape[0],
        num_groups,
        device=x.device,
        dtype=torch.float32,
    ).clamp_min(0.01)
    fixed_expected_quantized = (
        grouped.float() / fixed_scales.unsqueeze(-1)
    ).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE).flatten(-2)
    fixed_quantized, returned_scales = _per_token_fp8_e4m3_quantize(
        x,
        fixed_scales,
        token_group,
    )
    assert returned_scales is fixed_scales
    assert torch.equal(
        fixed_quantized.view(torch.uint8),
        fixed_expected_quantized.view(torch.uint8),
    )
    fixed_expected_qdq = (
        fixed_expected_quantized.unflatten(-1, (num_groups, token_group)).float()
        * fixed_scales.unsqueeze(-1)
    ).flatten(-2).to(dtype)
    fixed_actual_qdq = fake_fp8_e4m3_quantization_ste(
        x,
        fixed_scales,
        per_token=True,
        token_group=token_group,
    )
    assert torch.equal(
        fixed_actual_qdq.view(torch.uint8),
        fixed_expected_qdq.view(torch.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_per_token_fp8_e4m3_supports_batch_token_hidden():
    torch.manual_seed(2028)
    x = torch.randn(3, 5, 256, device="cuda", dtype=torch.bfloat16) * 8
    x[1, 2].zero_()
    token_group = 128
    num_groups = x.shape[-1] // token_group

    expected_scales = (
        x.abs().amax(dim=-1, keepdim=True).float() / TORCH_FP8_E4M3_MAX
    ).clamp_min(torch.finfo(torch.float32).tiny)
    expected_qdq = (x.float() / expected_scales).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE).float() * expected_scales
    actual = fake_fp8_e4m3_quantization_ste(x, per_token=True)
    assert actual.shape == x.shape
    assert torch.equal(
        actual.view(torch.uint8),
        expected_qdq.to(x.dtype).view(torch.uint8),
    )

    flat = fake_fp8_e4m3_quantization_ste(x.flatten(0, 1), per_token=True)
    assert torch.equal(
        actual.view(torch.uint8),
        flat.view(*x.shape).view(torch.uint8),
    )

    grouped = x.unflatten(-1, (num_groups, token_group))
    grouped_scales = (
        grouped.abs().amax(dim=-1).float() / TORCH_FP8_E4M3_MAX
    ).clamp_min(torch.finfo(torch.float32).tiny)
    grouped_qdq = (
        grouped.float() / grouped_scales.unsqueeze(-1)
    ).clamp(
        min=-TORCH_FP8_E4M3_MAX,
        max=TORCH_FP8_E4M3_MAX,
    ).to(TORCH_FP8_E4M3_DTYPE).float() * grouped_scales.unsqueeze(-1)
    grouped_actual = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
    )
    assert grouped_actual.shape == x.shape
    assert torch.equal(
        grouped_actual.view(torch.uint8),
        grouped_qdq.flatten(-2).to(x.dtype).view(torch.uint8),
    )

    result = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
        return_qparams=True,
    )
    assert result.scale.shape == (3, 5, num_groups)
    reconstructed = (
        result.q.unflatten(-1, (num_groups, token_group)).float()
        * result.scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )

    x_grad = x.detach().requires_grad_(True)
    upstream = torch.randn_like(x_grad)
    fake_fp8_e4m3_quantization_ste(
        x_grad,
        per_token=True,
        token_group=token_group,
    ).backward(upstream)
    assert torch.equal(
        x_grad.grad.view(torch.uint8),
        upstream.view(torch.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_per_token_group_fp8_e4m3_return_qparams_and_ste():
    token_group = 128
    x = torch.randn(
        7,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    expected = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
    )
    result = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
        return_qparams=True,
    )
    assert isinstance(result, QDQResult)
    assert result.q.shape == x.shape
    assert result.q.dtype == TORCH_FP8_E4M3_DTYPE
    assert result.scale.dtype == torch.float32
    assert result.scale.shape == (7, 2)
    reconstructed = (
        result.q.unflatten(-1, (2, token_group)).float()
        * result.scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )
    assert torch.equal(
        result.output.view(torch.uint8),
        expected.view(torch.uint8),
    )
    upstream = torch.randn_like(x)
    result.output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))
    assert not result.q.requires_grad
    assert not result.scale.requires_grad


def _provided_int4_qdq_reference(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    m, n = x.shape
    block_size_m, block_size_n = 1, group_size

    assert n % block_size_n == 0, (
        "Input dimensions must be divisible by block sizes."
    )

    x_view = x.view(
        m // block_size_m,
        block_size_m,
        n // block_size_n,
        block_size_n,
    )

    x_max = x_view.abs().amax(dim=(1, 3), keepdim=True)

    q_min = -8
    q_max = 7
    scale_denom = (q_max - q_min) / 2.0

    x_scale = x_max / scale_denom
    x_scale = torch.where(
        x_scale == 0,
        torch.full_like(x_scale, torch.finfo(x_scale.dtype).eps),
        x_scale,
    )

    x_q = torch.round(x_view / x_scale)
    x_q = x_q.clamp(q_min, q_max)

    x_dequant_view = x_q * x_scale
    x_out = x_dequant_view.view_as(x).to(x.dtype)

    return x_out


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_int4_qdq_is_bitwise_equal_to_provided_algorithm(dtype):
    torch.manual_seed(1234)
    x = torch.randn(7, 32, dtype=dtype)
    expected = _provided_int4_qdq_reference(x, group_size=8)
    actual = fake_int4_quantization_ste(x, group_size=8)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_int4_qdq_zero_shape_and_dtype(dtype):
    x = torch.zeros(3, 32, dtype=dtype)
    output = fake_int4_quantization_ste(x, group_size=16)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert torch.equal(output.view(torch.uint8), x.view(torch.uint8))


def test_int4_ste_has_identity_gradient_and_preserves_main_grad():
    x = torch.randn(4, 16, requires_grad=True)
    upstream = torch.randn_like(x)
    main_grad = torch.randn_like(x)
    x.main_grad = main_grad

    output = fake_int4_quantization_ste(x, group_size=8)

    assert output.main_grad is main_grad
    output.backward(upstream)
    torch.testing.assert_close(x.grad, upstream, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_int4_return_qparams_reconstructs_output_and_keeps_ste(dtype):
    torch.manual_seed(92)
    x = torch.randn(5, 64, dtype=dtype, requires_grad=True)
    expected = fake_int4_quantization_ste(x, group_size=16)
    result = fake_int4_quantization_ste(
        x,
        group_size=16,
        return_qparams=True,
    )
    assert isinstance(result, QDQResult)
    assert result.q.shape == x.shape
    assert result.q.dtype == dtype
    assert result.scale.shape == (5, 4)
    assert result.scale.dtype == dtype
    assert result.global_scale is None
    assert int(result.q.min()) >= -8
    assert int(result.q.max()) <= 7
    reconstructed = (
        result.q.to(dtype).unflatten(-1, (4, 16))
        * result.scale.unsqueeze(-1)
    ).flatten(-2).to(dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )
    assert torch.equal(result.output.view(torch.uint8), expected.view(torch.uint8))
    upstream = torch.randn_like(x)
    result.output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))
    assert not result.q.requires_grad
    assert not result.scale.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("group_size", [16, 128])
def test_fused_int4_return_qparams_matches_default_and_reconstructs(
    group_size,
):
    torch.manual_seed(920)
    x = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
    expected = fake_int4_quantization_ste(x, group_size=group_size)
    result = fake_int4_quantization_ste(
        x,
        group_size=group_size,
        return_qparams=True,
    )
    reconstructed = (
        result.q.unflatten(-1, (x.shape[-1] // group_size, group_size))
        * result.scale.unsqueeze(-1)
    ).flatten(-2)
    assert torch.equal(
        result.output.view(torch.uint8),
        expected.view(torch.uint8),
    )
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )


def test_int4_qdq_requires_divisible_last_dimension():
    with pytest.raises(
        AssertionError,
        match="Input dimensions must be divisible by block sizes",
    ):
        fake_int4_quantization_ste(torch.randn(2, 17), group_size=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [16, 96, 128])
def test_fused_int4_qdq_matches_provided_algorithm_bitwise(dtype, group_size):
    torch.manual_seed(1234)
    x = torch.randn(256, 3072, device="cuda", dtype=dtype)
    expected = _provided_int4_qdq_reference(x, group_size)
    actual = fake_int4_quantization_ste(x, group_size)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_int4_qdq_preserves_special_value_raw_bits(dtype):
    finite_values = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            2.5,
            -2.5,
            3.5,
            -3.5,
            7.5,
            -7.5,
            1.0,
            -1.0,
        ],
        device="cuda",
        dtype=dtype,
    )
    nonfinite_values = torch.tensor(
        [
            float("inf"),
            float("-inf"),
            float("nan"),
            *([1.0] * 13),
        ],
        device="cuda",
        dtype=dtype,
    )
    values = torch.cat((finite_values, nonfinite_values))
    x = values.repeat(2048).reshape(32, 2048).contiguous()
    expected = _provided_int4_qdq_reference(x, group_size=16)
    actual = fake_int4_quantization_ste(x, group_size=16)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_fp4_e2m1_ties_to_even():
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.01])
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    torch.testing.assert_close(_cast_to_fp4_e2m1(x), expected)
    torch.testing.assert_close(_cast_to_fp4_e2m1(-x), -expected)


def test_fp8_e4m3_zero_subnormal_and_ties():
    x = torch.tensor(
        [
            0.0,
            0.5 * FP8_E4M3_MIN_SUBNORMAL,
            FP8_E4M3_MIN_SUBNORMAL,
            7.5 * FP8_E4M3_MIN_SUBNORMAL,
            1.0625,
        ]
    )
    # Halfway from 1.0 to 1.125 rounds to the even encoded mantissa (1.0).
    expected = torch.tensor(
        [0.0, 0.0, FP8_E4M3_MIN_SUBNORMAL, 8 * FP8_E4M3_MIN_SUBNORMAL, 1.0]
    )
    torch.testing.assert_close(_round_to_fp8_e4m3(x), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_activation_qdq_shape_dtype_and_zero(dtype):
    x = torch.zeros(2, 3, 32, dtype=dtype)
    y = nvfp4_activation_qdq(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    torch.testing.assert_close(y, x)


def test_activation_qdq_exact_codebook_block():
    codebook = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    x = torch.cat((codebook, -codebook)).reshape(1, 1, 16)
    # global_amax=2688 makes s_global=1; block_amax=6 makes s_block=1.
    y = nvfp4_activation_qdq(x, global_amax=448.0 * 6.0)
    torch.testing.assert_close(y, x)


def test_activation_fixed_input_global_scale_matches_equivalent_amax():
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    input_global_scale = 131.0
    equivalent_amax = 448.0 * 6.0 / input_global_scale

    fixed_scale = nvfp4_activation_qdq(
        x,
        input_global_scale=input_global_scale,
    )
    fixed_amax = nvfp4_activation_qdq(x, global_amax=equivalent_amax)
    torch.testing.assert_close(fixed_scale, fixed_amax, rtol=0, atol=0)

    resolved = calculate_input_global_scale(x, equivalent_amax)
    torch.testing.assert_close(
        resolved,
        torch.tensor([input_global_scale]),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_dynamic_graph_is_bitwise_equal_to_separate_scale(dtype):
    torch.manual_seed(1234)
    x = torch.randn(7, 32, dtype=dtype)
    scale = calculate_input_global_scale(x).reshape(())
    separate = _nvfp4_qdq_core(x, scale, 16)
    fused = _nvfp4_dynamic_qdq_core(x, 16)
    assert torch.equal(fused.view(torch.uint8), separate.view(torch.uint8))


def test_activation_rejects_both_scale_forms():
    with pytest.raises(ValueError, match="Specify only one"):
        nvfp4_activation_qdq(
            torch.randn(2, 16),
            global_amax=20.0,
            input_global_scale=131.0,
        )


def test_activation_uses_independent_last_dim_blocks():
    x = torch.cat((torch.linspace(-1, 1, 16), torch.linspace(-100, 100, 16)))
    y = nvfp4_activation_qdq(x.reshape(1, 1, 32))
    assert y.shape == (1, 1, 32)
    assert torch.isfinite(y).all()
    assert y[..., :16].abs().max() < y[..., 16:].abs().max()


def test_activation_ste_has_identity_gradient():
    x = torch.randn(2, 4, 16, requires_grad=True)
    upstream = torch.randn_like(x)
    y = fake_nvfp4_activation_quantization_ste(x)
    y.backward(upstream)
    torch.testing.assert_close(x.grad, upstream)


def test_generic_ste_supports_weight_and_fixed_or_dynamic_activation():
    weight = torch.randn(4, 32, requires_grad=True)
    activation_dynamic = torch.randn(2, 3, 32, requires_grad=True)
    activation_fixed = activation_dynamic.detach().clone().requires_grad_(True)

    weight_output = fake_nvfp4_quantization_ste(weight)
    dynamic_output = fake_nvfp4_quantization_ste(activation_dynamic)
    fixed_output = fake_nvfp4_quantization_ste(
        activation_fixed,
        input_global_scale=131.0,
    )

    torch.testing.assert_close(weight_output, nvfp4_weight_qdq(weight))
    torch.testing.assert_close(
        dynamic_output,
        nvfp4_activation_qdq(activation_dynamic),
    )
    torch.testing.assert_close(
        fixed_output,
        nvfp4_activation_qdq(
            activation_fixed,
            input_global_scale=131.0,
        ),
    )

    (weight_output.sum() + dynamic_output.sum() + fixed_output.sum()).backward()
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))
    torch.testing.assert_close(
        activation_dynamic.grad,
        torch.ones_like(activation_dynamic),
    )
    torch.testing.assert_close(
        activation_fixed.grad,
        torch.ones_like(activation_fixed),
    )


@pytest.mark.parametrize("fixed", [False, True])
def test_nvfp4_return_qparams_reconstructs_tensor_scale_output(fixed):
    torch.manual_seed(93)
    x = torch.randn(7, 32, dtype=torch.bfloat16, requires_grad=True)
    kwargs = {"input_global_scale": 131.0} if fixed else {}
    expected = fake_nvfp4_quantization_ste(x, **kwargs)
    result = fake_nvfp4_quantization_ste(
        x,
        return_qparams=True,
        **kwargs,
    )
    assert isinstance(result, QDQResult)
    assert result.q.shape == x.shape
    assert result.q.dtype == x.dtype
    assert result.scale.shape == (7, 2)
    assert result.scale.dtype == torch.float32
    assert result.global_scale is not None
    assert result.global_scale.shape == (1,)
    assert result.global_scale.dtype == torch.float32
    effective_scale = result.scale / result.global_scale.reshape(1, 1)
    reconstructed = (
        result.q.float().unflatten(-1, (2, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )
    assert torch.equal(result.output.view(torch.uint8), expected.view(torch.uint8))
    upstream = torch.randn_like(x)
    result.output.backward(upstream)
    assert torch.equal(x.grad.view(torch.uint8), upstream.view(torch.uint8))
    assert not result.q.requires_grad
    assert not result.scale.requires_grad
    assert not result.global_scale.requires_grad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_per_expert_qdq_matches_split_loop_and_cat_bitwise(dtype):
    torch.manual_seed(1234)
    counts = [2, 0, 3, 1]
    x = torch.randn(sum(counts), 32, dtype=dtype)
    expected = torch.cat(
        [
            nvfp4_activation_qdq(chunk) if chunk.numel() else chunk
            for chunk in torch.split(x, counts, dim=0)
        ],
        dim=0,
    )
    actual = fake_nvfp4_quantization_ste(
        x,
        tokens_per_expert=counts,
    )
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_per_expert_qdq_ste_has_identity_gradient():
    counts = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    x = torch.randn(6, 32, requires_grad=True)
    upstream = torch.randn_like(x)
    fake_nvfp4_quantization_ste(
        x,
        tokens_per_expert=counts,
    ).backward(upstream)
    torch.testing.assert_close(x.grad, upstream, rtol=0, atol=0)


def test_nvfp4_per_expert_return_qparams_reconstructs_output():
    torch.manual_seed(94)
    counts = [2, 0, 3, 1]
    x = torch.randn(sum(counts), 32, dtype=torch.bfloat16)
    expected = fake_nvfp4_quantization_ste(x, tokens_per_expert=counts)
    result = fake_nvfp4_quantization_ste(
        x,
        tokens_per_expert=counts,
        return_qparams=True,
    )
    assert result.global_scale is not None
    assert result.global_scale.shape == (len(counts),)
    row_global_scale = torch.repeat_interleave(
        result.global_scale,
        torch.tensor(counts),
    ).unsqueeze(-1)
    effective_scale = result.scale / row_global_scale
    reconstructed = (
        result.q.float().unflatten(-1, (2, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )
    assert torch.equal(result.output.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("scale_mode", ["fixed", "dynamic", "per_expert"])
def test_fused_nvfp4_return_qparams_matches_default_and_reconstructs(
    scale_mode,
):
    torch.manual_seed(940)
    if scale_mode == "dynamic":
        # Cross the dynamic Triton threshold so this covers the compiled
        # amax + multi-output path, not only the PyTorch fallback.
        x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
        kwargs = {}
    elif scale_mode == "per_expert":
        x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
        kwargs = {"tokens_per_expert": [16, 0, 24, 24]}
    else:
        x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
        kwargs = {"input_global_scale": 131.0}

    expected = fake_nvfp4_quantization_ste(x, **kwargs)
    result = fake_nvfp4_quantization_ste(
        x,
        return_qparams=True,
        **kwargs,
    )
    assert result.global_scale is not None
    if scale_mode == "per_expert":
        counts = torch.tensor([16, 0, 24, 24], device=x.device)
        row_global_scale = torch.repeat_interleave(
            result.global_scale,
            counts,
        ).unsqueeze(-1)
    else:
        row_global_scale = result.global_scale.reshape(1, 1)
    effective_scale = result.scale / row_global_scale
    reconstructed = (
        result.q.float().unflatten(-1, (x.shape[-1] // 16, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    assert torch.equal(
        result.output.view(torch.uint8),
        expected.view(torch.uint8),
    )
    assert torch.equal(
        reconstructed.view(torch.uint8),
        result.output.view(torch.uint8),
    )


def test_per_expert_qdq_validates_counts():
    x = torch.randn(6, 32)
    with pytest.raises(ValueError, match=r"sum\(tokens_per_expert\)"):
        fake_nvfp4_quantization_ste(x, tokens_per_expert=[2, 3])
    with pytest.raises(ValueError, match="2D"):
        fake_nvfp4_quantization_ste(
            torch.randn(2, 3, 32),
            tokens_per_expert=[2],
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_weight_qdq_shape_dtype_and_zero(dtype):
    weight = torch.zeros(3, 32, dtype=dtype)
    output = nvfp4_weight_qdq(weight)
    assert output.shape == weight.shape
    assert output.dtype == weight.dtype
    torch.testing.assert_close(output, weight)


def test_weight_qdq_exact_codebook_and_matches_rowwise_activation():
    codebook = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    weight = torch.cat((codebook, -codebook)).reshape(1, 16)
    weight_output = nvfp4_weight_qdq(weight)
    activation_output = nvfp4_activation_qdq(weight)
    torch.testing.assert_close(weight_output, weight)
    torch.testing.assert_close(weight_output, activation_output)


def test_weight_ste_has_identity_gradient_and_preserves_main_grad():
    weight = torch.randn(4, 16, requires_grad=True)
    upstream = torch.randn_like(weight)
    main_grad = torch.randn_like(weight)
    weight.main_grad = main_grad
    output = fake_nvfp4_quantization_ste(weight)
    assert output.main_grad is main_grad
    output.backward(upstream)
    torch.testing.assert_close(weight.grad, upstream)


def test_weight_qdq_requires_2d_tensor():
    with pytest.raises(ValueError, match="Expected 2D weight"):
        nvfp4_weight_qdq(torch.randn(2, 3, 16))


def test_invalid_last_dimension():
    with pytest.raises(ValueError, match="must be divisible"):
        nvfp4_activation_qdq(torch.randn(2, 17))


@pytest.mark.parametrize("loss_name", ["mse", "cross_entropy"])
def test_bf16_nvfp4_linear_forward_backward_comparison_smoke(loss_name):
    result = compare_linear(
        tokens=4,
        in_features=16,
        out_features=32,
        seed=7,
        device="cpu",
        loss_name=loss_name,
    )
    assert set(result["metrics"]) == {
        "activation_operand",
        "weight_operand",
        "forward_output",
        "per_sample_loss",
        "backward_output_grad",
        "backward_activation_grad",
        "backward_weight_grad",
    }
    assert set(result["comparison"]) == {
        "y_avg_abs",
        "y_max_abs",
        "loss_avg_abs",
        "loss_max_abs",
        "dw_avg_abs",
        "dw_max_abs",
        "da_avg_abs",
        "da_max_abs",
    }
    assert all(math.isfinite(value) for value in result["comparison"].values())
    assert result["configuration"]["loss"] == loss_name
    assert result["configuration"]["weight_initialization"] == "he_normal_fan_in"
    assert result["configuration"]["weight_initialization_std"] == pytest.approx(
        math.sqrt(2.0 / 16)
    )
    assert all(math.isfinite(value) for value in result["loss"].values())
    for metrics in result["metrics"].values():
        assert all(math.isfinite(value) for value in metrics.values())


def test_fixed_dynamic_markdown_comparison_format():
    fixed_result = compare_linear(
        tokens=4,
        in_features=16,
        out_features=32,
        seed=7,
        device="cpu",
        activation_global_amax=20.0,
    )
    dynamic_result = compare_linear(
        tokens=4,
        in_features=16,
        out_features=32,
        seed=7,
        device="cpu",
    )
    weight_only_result = compare_linear(
        tokens=4,
        in_features=16,
        out_features=32,
        seed=7,
        device="cpu",
        quantize_activation=False,
    )
    bf16_result = compare_linear(
        tokens=4,
        in_features=16,
        out_features=32,
        seed=7,
        device="cpu",
        quantize_activation=False,
        quantize_weight=False,
    )
    assert all(value == 0.0 for value in bf16_result["comparison"].values())
    markdown = format_comparison_markdown(
        fixed_result,
        dynamic_result,
        vllm_marlin_result=fixed_result,
        weight_only_result=weight_only_result,
        bf16_result=bf16_result,
    )
    assert "| 方法名称 | y_avg_abs |" in markdown
    assert "| BF16（A/W 均不量化） |" in markdown
    assert "| 仅 W QDQ（A16） |" in markdown
    assert "| 固定 input global scale |" in markdown
    assert "| 动态 activation amax |" in markdown
    assert "apply_fp4_marlin_linear" in markdown
    assert "inference-only kernel" in markdown


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_bf16_qdq_eager_compiled_and_ste():
    device = torch.device("cuda")

    torch.manual_seed(1234)
    activation = torch.randn(32, 128, device=device, dtype=torch.bfloat16)
    weight = torch.randn(64, 128, device=device, dtype=torch.bfloat16)

    activation_eager = nvfp4_activation_qdq(activation)
    weight_eager = nvfp4_weight_qdq(weight)
    activation_compiled = compiled_nvfp4_activation_qdq(activation)
    weight_compiled = compiled_nvfp4_weight_qdq(weight)

    assert activation_eager.dtype == torch.bfloat16
    assert weight_eager.dtype == torch.bfloat16
    assert torch.isfinite(activation_eager).all()
    assert torch.isfinite(weight_eager).all()
    torch.testing.assert_close(activation_compiled, activation_eager)
    torch.testing.assert_close(weight_compiled, weight_eager)

    activation_ste = activation.detach().clone().requires_grad_(True)
    weight_ste = weight.detach().clone().requires_grad_(True)
    activation_upstream = torch.randn_like(activation_ste)
    weight_upstream = torch.randn_like(weight_ste)
    fake_nvfp4_activation_quantization_ste(activation_ste).backward(
        activation_upstream
    )
    fake_nvfp4_quantization_ste(weight_ste).backward(weight_upstream)
    torch.testing.assert_close(activation_ste.grad, activation_upstream)
    torch.testing.assert_close(weight_ste.grad, weight_upstream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_bf16_nvfp4_linear_forward_backward_comparison():
    capability = torch.cuda.get_device_capability()
    result = compare_linear(
        tokens=32,
        in_features=128,
        out_features=64,
        seed=1234,
        device="cuda",
        require_a100=capability == (8, 0),
    )
    assert result["configuration"]["compute_capability"] == list(capability)
    assert result["configuration"]["loss"] == "cross_entropy"
    assert all(math.isfinite(value) for value in result["loss"].values())
    for metrics in result["metrics"].values():
        assert all(math.isfinite(value) for value in metrics.values())
