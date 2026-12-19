"""SM80/SM90 FlashAttention with internal QKV/P FP8 QDQ and STE backward."""
from ._core import flash_attn_func_fp8_qdq, flash_attn_varlen_func_fp8_qdq

__all__ = ["flash_attn_func_fp8_qdq", "flash_attn_varlen_func_fp8_qdq"]
