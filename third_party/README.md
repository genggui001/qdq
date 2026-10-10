# Attention build dependencies

The headers here are the complete subset shipped by the qualified standalone
A100 FP8 QDQ release 1.0.0 (release commit
`a1fdf8134690f10e69248f2c2e8cfae13d1d98e3`).

- `cutlass/include`: CUTLASS commit `dc4817921edda44a549197ff3a9dcf5df0636e7b`.
- `flash_attn/src`: required FlashAttention headers from baseline
  `4b7b06e0be16fc336511b8037bd6f7ae39e18c75`.
- Native operator sources live in `csrc/flash_attn_fp8_qdq/`.

Original licenses are retained in each header tree and copied to
`src/qdq/flash_attn/licenses/` for binary distributions. The pinned NVIDIA PTXAS
is an explicit build input, not a tracked repository binary; its original
license is included in that same package directory. Per-file source hashes
and upstream revisions are in `src/qdq/flash_attn/release_manifest.json`.
