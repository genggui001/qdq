"""Exact opt-in qparams parity regressions (also runnable without pytest).

Run against the checkout, not an installed wheel:
    PYTHONPATH=src python -m unittest discover -s tests -p test_nvfp4_qparams_parity.py -v

Only synthetic tensors are used. Floating reconstruction in a different kernel
is deliberately not required to be bit-identical: this tests the public API's
return_qparams=False versus return_qparams=True contract.
"""

import unittest
from unittest.mock import patch

import torch

from qdq.nvfp4 import _core
from qdq import fake_nvfp4_quantization_ste as quantize


def boundary_input(shape, dtype, device):
    # Ordinary weight amplitude, with values on the 0.75/1.75 E2M1 boundaries.
    # amax=976/16384, input=61/16384, block_amax=488/16384.
    block = torch.tensor([488., 61., -91.5, -61., 91.5, 0., -0., 1.,
                          2., -2., 122., -122., 244., -244., 366., -366.],
                         device=device, dtype=dtype) / 16384
    value = block.repeat(shape[0], shape[1] // 16)
    value[0, 0] = 976 / 16384
    return value


class NVFP4QParamsParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            # Bound allocator use on shared GPUs; the CUDA context is extra.
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(.1, 2 * 1024**3 / total))

    def assert_bits_equal(self, left, right):
        self.assertEqual(left.shape, right.shape)
        self.assertEqual(left.dtype, right.dtype)
        lhs = left.contiguous().reshape(-1).view(torch.uint8)
        rhs = right.contiguous().reshape(-1).view(torch.uint8)
        mismatch = int((lhs != rhs).sum().item())
        self.assertEqual(mismatch, 0, f"{mismatch} bytes differ for {left.shape}/{left.dtype}")

    def check_parity(self, x, **kwargs):
        expected = quantize(x, **kwargs)
        result = quantize(x, return_qparams=True, **kwargs)
        self.assert_bits_equal(result.output, expected)
        self.assertEqual(result.q.shape, x.shape)
        self.assertEqual(result.q.dtype, x.dtype)
        self.assertEqual(result.scale.shape, (*x.shape[:-1], x.shape[-1] // 16))
        self.assertEqual(result.scale.dtype, torch.float32)
        self.assertEqual(result.global_scale.dtype, torch.float32)
        self.assertTrue((result.global_scale > 0).all().item())
        for value in (result.q, result.scale, result.global_scale):
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.isfinite(value).all().item())
        self.assert_bits_equal(result.scale, result.scale.to(torch.float8_e4m3fn).float())
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=x.device)
        self.assertTrue(torch.isin(result.q.abs().float(), levels).all().item())
        return result

    def test_cpu_modes(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for kwargs in ({}, {"input_global_scale": 131.}, {"tokens_per_expert": [0, 1, 3]}):
                with self.subTest(dtype=dtype, kwargs=kwargs):
                    self.check_parity(boundary_input((4, 32), dtype, "cpu"), **kwargs)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_reported_fc1_random_boundary(self):
        # The original 1,313/2,097,152 differing-output reproducer.
        generator = torch.Generator(device="cuda").manual_seed(2)
        x = torch.randn(1024, 2048, device="cuda", generator=generator) * .02
        x = (x * 1e4).bfloat16() * (2.**-14)
        # CUDA RNG launch geometry varies with the GPU. Check its unchanged
        # sample, then pin the original FC1 amax and E2M1 rounding boundaries.
        self.check_parity(x)
        x.clamp_(-.0595703125, .0595703125)
        x[:1, :32] = boundary_input((1, 32), x.dtype, x.device)
        self.assertEqual(x.abs().max().item(), .0595703125)
        self.check_parity(x)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_dynamic_dispatch_boundaries(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in ((255, 256), (256, 256), (257, 256),
                          (1024, 2048), (2048, 512), (4096, 2048)):
                with self.subTest(dtype=dtype, shape=shape):
                    self.check_parity(boundary_input(shape, dtype, "cuda"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_fixed_and_per_expert(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in ((32, 256), (256, 256)):
                x = boundary_input(shape, dtype, "cuda")
                counts = [0, 1, shape[0] // 2, shape[0] - 1 - shape[0] // 2]
                x[1:shape[0] // 2 + 1] *= .125
                for kwargs in ({"input_global_scale": 131.}, {"tokens_per_expert": counts}):
                    with self.subTest(dtype=dtype, shape=shape, kwargs=kwargs):
                        result = self.check_parity(x, **kwargs)
                        if "tokens_per_expert" in kwargs:
                            self.assertEqual(result.global_scale.shape, (len(counts),))
                            self.assertEqual(result.global_scale[0].item(), 1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_noncontiguous_nd_and_zero(self):
        x = boundary_input((256, 256), torch.bfloat16, "cuda")
        for value in (x.t(), x.reshape(2, 128, 256), torch.zeros_like(x)):
            with self.subTest(shape=value.shape, stride=value.stride()):
                self.check_parity(value)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_gradient_and_main_grad(self):
        for returned in (False, True):
            x = boundary_input((256, 256), torch.bfloat16, "cuda").requires_grad_()
            x.main_grad = torch.zeros_like(x, dtype=torch.float32)
            upstream = torch.linspace(-1., 1., x.numel(), device=x.device).reshape_as(x).to(x.dtype)
            result = quantize(x, return_qparams=returned)
            output = result.output if returned else result
            self.assertIs(output.main_grad, x.main_grad)
            output.backward(upstream)
            self.assert_bits_equal(x.grad, upstream)
            if returned:
                self.assertFalse(result.q.requires_grad)
                self.assertFalse(result.scale.requires_grad)
                self.assertFalse(result.global_scale.requires_grad)

    def test_default_does_not_call_qparams_path(self):
        # A parity fix must not materialize Q/scale for every training forward.
        x = boundary_input((4, 32), torch.bfloat16, "cpu")
        with patch.object(_core, "_run_dynamic_nvfp4_qdq_with_params", side_effect=AssertionError("unused")):
            self.assertIsInstance(quantize(x), torch.Tensor)


if __name__ == "__main__":
    unittest.main(verbosity=2)
